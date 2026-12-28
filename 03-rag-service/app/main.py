"""RAG service: upload documents, ask questions, get answers with cited sources.

uvicorn app.main:app --port 8001
"""

import os
import re
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from app import answer as answer_mod
from app.auth import Principal, authenticate, load_keys
from app.documents import DocumentTooLarge, InvalidDocument, UnsupportedDocument
from app.embeddings import Embedder
from app.ingest import ingest
from app.llm_backend import make_client
from app.metrics import (
    HTTP_LATENCY,
    HTTP_REQUESTS,
    INGEST_FAILURES,
    RAG_RETRIEVED_CHUNKS,
    RAG_STAGE_SECONDS,
)
from app.retrieval import RetrievalConfig, Retriever
from app.store import ChunkStore, VersionConflict, WriteIncomplete

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB: the biggest corpus PDF is far below this
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
DOC_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
REGION = re.compile(r"^[a-z]{2,5}(-[a-z]{2,5})?$")  # "uk", "nz", "au-nsw"


class PrivateRoute(APIRoute):
    """Authorize before FastAPI reads JSON or spools multipart data."""

    def get_route_handler(self):
        handler = super().get_route_handler()
        upload = self.path == "/documents" and "POST" in self.methods

        async def private(request: Request):
            state = request.app.state
            principal = authenticate(request.headers.getlist("authorization"), state.keys)
            if principal is None:
                raise HTTPException(
                    401, "invalid credentials", headers={"WWW-Authenticate": "Bearer"}
                )
            request.state.principal = principal
            limit = MAX_REQUEST_BYTES if upload else 16 * 1024
            length = request.headers.get("content-length")
            if length and (
                not length.isascii()
                or not length.isdecimal()
                or len(length) > 12
                or int(length) > limit
            ):
                raise HTTPException(413, "request too large")
            remaining = limit

            async def receive():
                nonlocal remaining
                message = await request.receive()
                remaining -= len(message.get("body", b""))
                if remaining < 0:
                    raise HTTPException(413, "request too large")
                return message

            limited = Request(request.scope, receive=receive)
            if not upload:
                return await handler(limited)
            if not state.upload_slot.acquire(blocking=False):
                raise HTTPException(429, "upload in progress", headers={"Retry-After": "5"})
            try:
                # FastAPI reuses the parsed form and validates File/Form parameters.
                async with limited.form(max_files=1, max_fields=4, max_part_size=1024):
                    return await handler(limited)
            finally:
                state.upload_slot.release()

        return private


def config_from_env() -> RetrievalConfig:
    """RETRIEVAL=hybrid+region+rerank style string. Default: best speed/quality trade-off
    in the eval (see README)."""
    parts = os.environ.get("RETRIEVAL", "hybrid+region").split("+")
    return RetrievalConfig(parts[0], region_filter="region" in parts, rerank="rerank" in parts)


def private_collection() -> str:
    name = os.getenv("RAG_COLLECTION", "rag_private_v1")
    if not re.fullmatch(r"rag_private_v1|recovery_[a-f0-9]{32}", name):
        raise ValueError("Expected a private or recovered collection")
    return name


def default_qdrant() -> QdrantClient:
    if url := os.environ.get("QDRANT_URL"):
        return QdrantClient(url=url)  # Qdrant server (Docker / Kubernetes)
    # Local mode on disk: survives restarts, no Docker; one process at a time.
    return QdrantClient(path=os.environ.get("QDRANT_PATH", "qdrant_data"))


def precondition(request: Request) -> str | None:
    match = request.headers.getlist("if-match")
    absent = request.headers.getlist("if-none-match")
    if not match and not absent:
        return None
    if not match and absent == ["*"] and request.method == "POST":
        return ""
    if not absent and len(match) == 1 and re.fullmatch('"[a-f0-9]{32}"', match[0]):
        return match[0][1:-1]
    raise HTTPException(400, "invalid version precondition")


def doc_id_from(filename: str) -> str:
    """'The Renters' Rights Act.pdf' -> 'the_renters_rights_act'."""
    stem = Path(filename).stem.lower()
    return re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:80] or "document"


def create_app(
    embedder=None,
    store: ChunkStore | None = None,
    chat_client: httpx.Client | None = None,
    retrieval: RetrievalConfig | None = None,
    reranker=None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.keys = load_keys()
        app.state.upload_slot = BoundedSemaphore(1)
        app.state.embedder = embedder or Embedder()
        app.state.store = store or ChunkStore(default_qdrant(), collection=private_collection())
        config = retrieval or config_from_env()
        if config.rerank and reranker is None:
            from app.rerank import Reranker  # downloads ~80 MB on first start

            app.state.reranker = Reranker()
        else:
            app.state.reranker = reranker

        @lru_cache(maxsize=2)
        def retriever(principal: Principal) -> Retriever:
            return Retriever(
                app.state.embedder, app.state.store.scoped(principal), config, app.state.reranker
            )

        app.state.retriever = retriever
        app.state.chat = chat_client or make_client(180)
        try:
            yield
        finally:
            retriever.cache_clear()
            app.state.chat.close()
            if embedder is None:
                app.state.embedder.client.close()
            if store is None:
                app.state.store.client.close()

    app = FastAPI(title="RAG service", lifespan=lifespan)

    @app.middleware("http")
    async def http_metrics(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        # route template ("/documents/{doc_id}"), not the raw path: bounded label values
        route = getattr(request.scope.get("route"), "path", "unmatched")
        method = (
            request.method
            if request.method in {"GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS"}
            else "OTHER"
        )
        HTTP_REQUESTS.labels(method, route, str(response.status_code)).inc()
        if route == "/documents" and method == "POST" and response.status_code >= 400:
            reason = "backend" if response.status_code >= 500 else "rejected"
            INGEST_FAILURES.labels(reason).inc()
        HTTP_LATENCY.labels(route).observe(time.perf_counter() - start)
        return response

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> PlainTextResponse:
        # Prometheus scrape endpoint; cluster-internal (no auth, like /health)
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.exception_handler(httpx.HTTPError)
    async def backend_error(request: Request, exc: httpx.HTTPError) -> JSONResponse:
        # Same mapping as 01-ollama-api: who is at fault decides the status code.
        if isinstance(exc, httpx.TimeoutException):
            status, msg = 504, "model backend timed out"
        elif isinstance(exc, httpx.HTTPStatusError):
            status, msg = 502, f"model backend returned {exc.response.status_code}"
        else:
            status, msg = 503, "model backend unavailable"
        return JSONResponse(status_code=status, content={"detail": msg})

    @app.exception_handler(VersionConflict)
    async def conflict(request: Request, exc: VersionConflict):
        return JSONResponse(status_code=412, content={"detail": "document version changed"})

    @app.exception_handler(WriteIncomplete)
    @app.exception_handler(ApiException)
    async def store_error(request: Request, exc: ApiException | WriteIncomplete) -> JSONResponse:
        # Qdrant server down or failing: a dependency problem (503), not a bug (500).
        return JSONResponse(status_code=503, content={"detail": "vector store unavailable"})

    @app.get("/live")
    def live() -> dict:
        # Liveness: no Qdrant call, so a store outage marks the pod not-ready (/health)
        # instead of restarting it.
        return {"status": "ok"}

    @app.get("/health")
    def health(request: Request) -> dict:
        # Readiness: answers only if Qdrant answers (the store error handler gives 503),
        # so Docker/Kubernetes health checks see a broken dependency.
        request.app.state.store.client.collection_exists(request.app.state.store.collection)
        return {"status": "ok"}

    # Publish the Bearer security scheme for Swagger and generated clients. PrivateRoute
    # validates the binding before FastAPI parses request bodies or resolves dependencies.
    private = APIRouter(route_class=PrivateRoute, dependencies=[Depends(HTTPBearer())])

    def current(request: Request) -> Retriever:
        return request.app.state.retriever(request.state.principal)

    # Plain `def` (not async): embedding and LLM calls use a blocking httpx client, and
    # FastAPI runs sync endpoints in a thread pool, so they don't block the event loop.
    @private.post("/documents", status_code=201)
    def upload_document(
        request: Request,
        file: Annotated[UploadFile, File()],
        doc_id: Annotated[str | None, Form()] = None,
        region: Annotated[str | None, Form()] = None,
    ) -> dict:
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        doc_id = doc_id or doc_id_from(file.filename or "")
        if not DOC_ID.fullmatch(doc_id):
            raise HTTPException(422, "doc_id: lowercase letters, digits, _ and -, max 80")
        if region is not None and not REGION.fullmatch(region):
            raise HTTPException(422, "region: like 'uk', 'nz' or 'au-nsw'")
        try:
            result = ingest(
                doc_id,
                file.filename or "",
                data,
                request.app.state.embedder,
                current(request).store,
                region=region,
                expected=precondition(request),
            )
        except UnsupportedDocument as e:
            raise HTTPException(415, str(e)) from e
        except InvalidDocument as e:
            raise HTTPException(422, str(e)) from e
        except DocumentTooLarge as e:
            raise HTTPException(413, str(e)) from e
        return {**result.__dict__, "region": region}

    @private.get("/documents")
    def list_documents(request: Request, versions: bool = False) -> list[dict] | dict:
        retriever = current(request)
        if versions:
            entries = sorted(retriever.store.manifests(), key=lambda m: m["doc_id"])
            return {
                "retrieval": retriever.config.name,
                "documents": [
                    {"doc_id": m["doc_id"], "chunks": m["chunks"], "version": m["active"]}
                    for m in entries
                ],
            }
        docs = retriever.store.list_documents()
        return [{"doc_id": d, "chunks": n} for d, n in docs.items()]

    @private.delete("/documents/{doc_id}", status_code=204)
    def delete_document(request: Request, doc_id: str) -> None:
        if not current(request).store.delete_document(doc_id, precondition(request)):
            raise HTTPException(404, f"document not found: {doc_id}")

    @private.get("/evidence/{ref}")
    def evidence(request: Request, ref: UUID) -> dict:
        data = current(request).store.evidence(str(ref))
        if data is None:
            raise HTTPException(404, "evidence unavailable")
        return data

    class AskRequest(BaseModel):
        question: str = Field(min_length=3, max_length=1000)
        k: int = Field(4, ge=1, le=10)  # more chunks = more context but slower prefill
        doc_id: str | None = Field(default=None, pattern=DOC_ID.pattern)

    @private.post("/ask")
    def ask(request: Request, body: AskRequest) -> dict:
        retriever = current(request)
        if body.doc_id is not None and not retriever.store.count(body.doc_id):
            raise HTTPException(404, "document not found")
        if body.doc_id is None and not retriever.store.count():
            raise HTTPException(409, "no documents uploaded yet")
        with RAG_STAGE_SECONDS.labels("retrieval").time():
            hits = retriever.search(body.question, k=body.k, doc_id=body.doc_id)
        RAG_RETRIEVED_CHUNKS.observe(len(hits))
        with RAG_STAGE_SECONDS.labels("generation").time():
            result = answer_mod.answer(body.question, hits, client=request.app.state.chat)
        for source, hit in zip(result["sources"], hits, strict=True):
            source.update(evidence_id=retriever.store.evidence_id(hit), version=hit["version"])
        return result

    app.include_router(private)
    return app


app = create_app()
