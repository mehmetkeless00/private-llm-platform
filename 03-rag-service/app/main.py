"""RAG service: upload documents, ask questions, get answers with cited sources.

uvicorn app.main:app --port 8001
"""

import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException

from app import answer as answer_mod
from app.documents import UnsupportedDocument
from app.embeddings import Embedder
from app.ingest import ingest
from app.metrics import HTTP_LATENCY, HTTP_REQUESTS, RAG_RETRIEVED_CHUNKS, RAG_STAGE_SECONDS
from app.retrieval import RetrievalConfig, Retriever
from app.store import ChunkStore

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB: the biggest corpus PDF is far below this
DOC_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,79}$")
REGION = re.compile(r"^[a-z]{2,5}(-[a-z]{2,5})?$")  # "uk", "nz", "au-nsw"


def config_from_env() -> RetrievalConfig:
    """RETRIEVAL=hybrid+region+rerank style string. Default: best speed/quality trade-off
    in the eval (see README)."""
    parts = os.environ.get("RETRIEVAL", "hybrid+region").split("+")
    return RetrievalConfig(parts[0], region_filter="region" in parts, rerank="rerank" in parts)


def default_qdrant() -> QdrantClient:
    if url := os.environ.get("QDRANT_URL"):
        return QdrantClient(url=url)  # Qdrant server (Docker / Kubernetes)
    # Local mode on disk: survives restarts, no Docker; one process at a time.
    return QdrantClient(path=os.environ.get("QDRANT_PATH", "qdrant_data"))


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
        app.state.embedder = embedder or Embedder()
        app.state.store = store or ChunkStore(default_qdrant())
        config = retrieval or config_from_env()
        if config.rerank and reranker is None:
            from app.rerank import Reranker  # downloads ~80 MB on first start

            app.state.reranker = Reranker()
        else:
            app.state.reranker = reranker
        app.state.retriever = Retriever(
            app.state.embedder, app.state.store, config, app.state.reranker
        )
        app.state.chat = chat_client or httpx.Client(
            base_url=answer_mod.OLLAMA_URL,
            timeout=httpx.Timeout(180, connect=2),
            transport=httpx.HTTPTransport(retries=2),
        )
        yield
        app.state.chat.close()

    app = FastAPI(title="RAG service", lifespan=lifespan)

    @app.middleware("http")
    async def http_metrics(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        # route template ("/documents/{doc_id}"), not the raw path: bounded label values
        route = getattr(request.scope.get("route"), "path", "unmatched")
        HTTP_REQUESTS.labels(request.method, route, str(response.status_code)).inc()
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

    @app.exception_handler(ApiException)
    async def store_error(request: Request, exc: ApiException) -> JSONResponse:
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
        return {"status": "ok", "chunks": request.app.state.store.count()}

    # Plain `def` (not async): embedding and LLM calls use a blocking httpx client, and
    # FastAPI runs sync endpoints in a thread pool, so they don't block the event loop.
    @app.post("/documents", status_code=201)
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
        if not DOC_ID.match(doc_id):
            raise HTTPException(422, "doc_id: lowercase letters, digits, _ and -, max 80")
        if region is not None and not REGION.match(region):
            raise HTTPException(422, "region: like 'uk', 'nz' or 'au-nsw'")
        try:
            result = ingest(
                doc_id,
                file.filename or "",
                data,
                request.app.state.embedder,
                request.app.state.store,
                region=region,
            )
        except UnsupportedDocument as e:
            raise HTTPException(415, str(e)) from e
        request.app.state.retriever.invalidate()  # BM25 index must see the new chunks
        return {**result.__dict__, "region": region}

    @app.get("/documents")
    def list_documents(request: Request) -> list[dict]:
        docs = request.app.state.store.list_documents()
        return [{"doc_id": d, "chunks": n} for d, n in docs.items()]

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(request: Request, doc_id: str) -> None:
        store: ChunkStore = request.app.state.store
        if store.count(doc_id) == 0:
            raise HTTPException(404, f"document not found: {doc_id}")
        store.delete_document(doc_id)
        request.app.state.retriever.invalidate()

    class AskRequest(BaseModel):
        question: str = Field(min_length=3, max_length=1000)
        k: int = Field(4, ge=1, le=10)  # more chunks = more context but slower prefill
        doc_id: str | None = None  # restrict the search to one document

    @app.post("/ask")
    def ask(request: Request, body: AskRequest) -> dict:
        store: ChunkStore = request.app.state.store
        if store.count() == 0:
            raise HTTPException(409, "no documents uploaded yet")
        with RAG_STAGE_SECONDS.labels("retrieval").time():
            hits = request.app.state.retriever.search(body.question, k=body.k, doc_id=body.doc_id)
        RAG_RETRIEVED_CHUNKS.observe(len(hits))
        with RAG_STAGE_SECONDS.labels("generation").time():
            return answer_mod.answer(body.question, hits, client=request.app.state.chat)

    return app


app = create_app()
