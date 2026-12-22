"""Single-process same-origin console. Service keys live only in server bindings."""

import asyncio
import math
import os
import re
import secrets
import time
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from . import accounts
from .contracts import ID, Answer, Evidence, Library, project
from .reports import reports

ROOT = Path(__file__).resolve().parent
MAX = 20 * 1024**2
TTL = 1800


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=4, ge=1, le=10)
    doc_id: str | None = Field(default=None, pattern=ID)


def url(key, default, public=False):
    value = os.getenv(key, default).rstrip("/")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or parsed.path
        or (
            public
            and parsed.scheme == "http"
            and parsed.hostname not in ("127.0.0.1", "localhost", "::1")
        )
    ):
        raise ValueError("Invalid " + key)
    return value


def aggregates(text):
    values = {}
    for line in text.splitlines():
        if line.startswith("#") or not line:
            continue
        fields = line.split()
        if len(fields) != 2:
            continue
        name, val = fields
        try:
            number = float(val)
        except ValueError:
            continue
        if math.isfinite(number):
            values[name] = number
    count = values.get('rag_stage_duration_seconds_count{stage="retrieval"}')
    total = values.get('rag_stage_duration_seconds_sum{stage="retrieval"}')
    return {
        "retrieval_ms": total * 1000 / count if count and total is not None else None,
        "invalid": values.get("rag_invalid_citations_total"),
        "unsupported": values.get("rag_unsupported_claims_total"),
        "rss": values.get("process_resident_memory_bytes"),
    }


def condition(request, create=False):
    match = request.headers.getlist("if-match")
    if not match and create:
        return {"If-None-Match": "*"}
    if len(match) != 1 or not re.fullmatch('"[a-f0-9]{32}"', match[0]):
        raise HTTPException(400)
    return {"If-Match": match[0]}


def create_app(bindings=None, *, transport=None, replay=False):
    users = accounts.load() if bindings is None else bindings
    origin = url("CONSOLE_ORIGIN", "http://127.0.0.1:8088", True)
    secure = origin.startswith("https://")
    cookie = "__Host-session" if secure else "session"
    rag = url("RAG_URL", "http://127.0.0.1:8001")
    chat = url("CHAT_URL", "http://127.0.0.1:8000")
    grafana = url("GRAFANA_URL", "http://localhost:13000", True)
    argo = url("ARGO_URL", "http://localhost:8080", True)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    pages = Jinja2Templates(directory=ROOT / "templates")
    app.mount("/static", StaticFiles(directory=ROOT / "static"))
    sessions = {}
    attempts = deque()
    login_slot = asyncio.Lock()
    upload_slot = asyncio.Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Invalid request"}, 422)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        path = request.url.path
        sid = request.cookies.get(cookie)
        now = time.monotonic()
        for key, stored in list(sessions.items()):
            if stored["until"] <= now:
                sessions.pop(key, None)
        session = sessions.get(sid)
        request.state.session = session
        status = None
        if request.headers.getlist("host") != [
            urlsplit(origin).netloc
        ] and path not in ("/live", "/health"):
            status = 400
        elif request.method not in ("GET", "HEAD") and request.headers.getlist(
            "origin"
        ) != [origin]:
            status = 403
        elif path.startswith("/api/"):
            if not session:
                status = 401
            elif request.headers.getlist("x-csrf-token") != [session["token"]]:
                status = 403
        if not status and request.method == "POST":
            limit = MAX + 65536 if path == "/api/documents" else 16384
            size = request.headers.get("content-length", "")
            if (
                not re.fullmatch("[0-9]{1,9}", size)
                or "transfer-encoding" in request.headers
            ):
                status = 411
            elif int(size) > limit:
                status = 413
        if status:
            response = Response(status_code=status)
        else:
            response = await call_next(request)
        if (
            response.status_code == 401
            or path == "/api/logout"
            and response.status_code == 204
        ):
            sessions.pop(sid, None)
            response.delete_cookie(
                cookie, secure=secure, httponly=True, samesite="strict"
            )
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "same-origin",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
            }
        )
        return response

    @app.get("/health")
    @app.get("/live")
    async def live():
        return {"status": "ok"}

    def form(request, error=None, status=200):
        return pages.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": error, "replay": replay},
            status_code=status,
        )

    @app.get("/login")
    async def login_form(request: Request):
        return form(request)

    @app.post("/login")
    async def login(request: Request):
        if (
            request.headers.get("content-type", "").split(";")[0]
            != "application/x-www-form-urlencoded"
        ):
            raise HTTPException(415)
        while attempts and attempts[0] < time.monotonic() - 60:
            attempts.popleft()
        if len(attempts) >= 15:
            return form(request, "Too many attempts. Try again in a minute.", 429)
        attempts.append(time.monotonic())
        async with request.form() as data:
            name = data.get("name", "")
            user = users.get(name)
            record = user or next(iter(users.values()))
            async with login_slot:
                computed = await run_in_threadpool(
                    accounts.digest, data.get("password", ""), record["salt"]
                )
        if not secrets.compare_digest(record["digest"], computed) or not user:
            return form(request, "Sign-in failed. Check your credentials.", 401)
        try:
            await listing(user)
        except HTTPException as exc:
            return form(
                request,
                "Cannot verify the RAG binding. Check the API and account configuration.",
                503 if exc.status_code != 401 else 401,
            )
        sessions.pop(request.cookies.get(cookie), None)
        if len(sessions) >= 128:
            raise HTTPException(503)
        sid = secrets.token_urlsafe(32)
        sessions[sid] = {
            "name": name,
            "user": user,
            "until": time.monotonic() + TTL,
            "token": secrets.token_urlsafe(32),
        }
        response = RedirectResponse("/", 303)
        response.set_cookie(
            cookie, sid, httponly=True, secure=secure, samesite="strict", max_age=TTL
        )
        return response

    @app.post("/api/logout", status_code=204)
    async def logout():
        return Response(status_code=204)

    @app.get("/")
    async def home(request: Request):
        session = request.state.session
        if not session:
            return RedirectResponse("/login", 303)
        return pages.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "name": session["name"],
                "token": session["token"],
                "operator": session["user"]["operator"] is True,
                "replay": replay,
                "grafana": grafana,
                "argo": argo,
            },
        )

    async def call(
        method, path, *, base=rag, key=None, timeout=6, headers=None, **kwargs
    ):
        headers = dict(headers or {})
        if key:
            headers["Authorization"] = "Bearer " + key
        try:
            async with (
                asyncio.timeout(timeout),
                httpx.AsyncClient(
                    transport=transport, trust_env=False, timeout=timeout
                ) as client,
            ):
                r = await client.request(method, base + path, headers=headers, **kwargs)
        except (httpx.TimeoutException, TimeoutError):
            raise HTTPException(504) from None
        except httpx.HTTPError:
            raise HTTPException(502) from None
        if not r.is_success:
            retry = r.headers.get("retry-after", "")
            raise HTTPException(
                r.status_code
                if r.status_code
                in (400, 401, 403, 404, 409, 412, 413, 415, 422, 429, 503, 504)
                else 502,
                headers={"Retry-After": retry} if retry.isdecimal() else {},
            )
        if r.status_code == 204 or path in ("/health", "/live"):
            return True
        if path == "/metrics":
            return aggregates(r.text)
        try:
            return r.json()
        except ValueError:
            raise HTTPException(502) from None

    async def listing(user):
        result = await call("GET", "/documents?versions=true", key=user["rag"])
        return project(Library, result)

    @app.get("/api/documents")
    async def documents(request: Request):
        return await listing(request.state.session["user"])

    @app.post("/api/documents", status_code=201)
    async def upload(request: Request):
        if upload_slot.locked():
            raise HTTPException(429, headers={"Retry-After": "5"})
        user = request.state.session["user"]
        headers = condition(request, True)
        async with upload_slot:
            await listing(user)
            async with request.form(
                max_files=1, max_fields=2, max_part_size=1024
            ) as data:
                file = data.get("file")
                doc = data.get("doc_id")
                region = data.get("region")
                if (
                    not isinstance(file, UploadFile)
                    or not isinstance(doc, str)
                    or not re.fullmatch(ID, doc)
                    or (
                        region
                        and (
                            not isinstance(region, str)
                            or not re.fullmatch("[a-z]{2,5}(-[a-z]{2,5})?", region)
                        )
                    )
                ):
                    raise HTTPException(422)
                if file.size is None or file.size > MAX:
                    raise HTTPException(413)
                if (
                    not (file.filename or "").lower().endswith(".pdf")
                    or await file.read(5) != b"%PDF-"
                ):
                    raise HTTPException(415)
                await file.seek(0)
                fields = {"doc_id": doc}
                if region:
                    fields["region"] = region
                await call(
                    "POST",
                    "/documents",
                    key=user["rag"],
                    headers=headers,
                    data=fields,
                    files={"file": (doc + ".pdf", file.file, "application/pdf")},
                    timeout=240,
                )
                return {"doc_id": doc}

    @app.delete("/api/documents/{doc_id}", status_code=204)
    async def delete(request: Request, doc_id: str):
        headers = condition(request)
        if not re.fullmatch(ID, doc_id):
            raise HTTPException(422)
        user = request.state.session["user"]
        await listing(user)
        await call("DELETE", "/documents/" + doc_id, key=user["rag"], headers=headers)
        return Response(status_code=204)

    @app.post("/api/ask")
    async def ask(request: Request, body: Question):
        return project(
            Answer,
            await call(
                "POST",
                "/ask",
                key=request.state.session["user"]["rag"],
                json=body.model_dump(exclude_none=True),
                timeout=200,
            ),
        )

    @app.get("/api/evidence/{ref}")
    async def evidence(request: Request, ref: UUID):
        return project(
            Evidence,
            await call(
                "GET", "/evidence/" + str(ref), key=request.state.session["user"]["rag"]
            ),
        )

    @app.get("/api/reports")
    def experiments(request: Request):
        if request.state.session["user"]["operator"] is not True:
            raise HTTPException(403)
        try:
            return reports()
        except (OSError, ValueError):
            raise HTTPException(503) from None

    @app.get("/api/overview")
    async def overview(request: Request):
        user = request.state.session["user"]

        async def probe(base, path, key=None):
            try:
                return await call("GET", path, base=base, key=key, timeout=3)
            except HTTPException as exc:
                if exc.status_code == 401 and key:
                    raise
                return None

        async def service(base):
            live, ready = await asyncio.gather(
                probe(base, "/live"), probe(base, "/health")
            )
            return {"live": bool(live), "ready": bool(ready)}

        async def optional(enabled, *args):
            if enabled:
                return await probe(*args)

        first, second, models, metrics = await asyncio.gather(
            service(rag),
            service(chat),
            optional(user["chat"], chat, "/v1/models", user["chat"]),
            optional(user["operator"] is True, rag, "/metrics"),
        )
        try:
            ids = [m["id"] for m in models["data"]]
        except (TypeError, KeyError):
            ids = None
        return {
            "rag": first,
            "chat": second,
            "models": ids,
            "bound": bool(user["chat"]),
            "metrics": metrics,
        }

    return app
