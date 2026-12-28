import json
import logging
import time
from collections.abc import AsyncIterator

import httpx
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app import openai_api
from app.auth import AuthError, require_api_key
from app.log import log_event
from app.metrics import HTTP_LATENCY, HTTP_REQUESTS, LLM_UPSTREAM_ERRORS, observe_generation
from app.ollama import MODEL, OLLAMA_URL, OllamaStream, chat_payload, complete

app = FastAPI(title="Ollama API")
app.include_router(openai_api.router)

__all__ = ["app", "OLLAMA_URL"]


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One log line and HTTP metrics per request. For streaming, duration = until headers."""
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    # Route template ("/v1/chat/completions"), not the raw URL: random 404 paths must not
    # create new time series (label cardinality explosion).
    route = getattr(request.scope.get("route"), "path", "unmatched")
    method = (
        request.method
        if request.method in {"GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS"}
        else "OTHER"
    )
    HTTP_REQUESTS.labels(method, route, str(response.status_code)).inc()
    HTTP_LATENCY.labels(route).observe(duration)
    log_event(
        "request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=round(duration * 1000, 1),
    )
    return response


@app.exception_handler(AuthError)
async def auth_error(request: Request, exc: AuthError) -> JSONResponse:
    log_event("auth_failed", level=logging.WARNING, path=request.url.path)
    return JSONResponse(
        status_code=401,
        headers={"WWW-Authenticate": "Bearer"},
        content={
            "error": {
                "message": "missing or invalid API key (use 'Authorization: Bearer <key>')",
                "type": "invalid_request_error",
                "code": "invalid_api_key",
            }
        },
    )


@app.exception_handler(httpx.HTTPError)
async def upstream_error(request: Request, exc: httpx.HTTPError) -> JSONResponse:
    """Map Ollama failures to gateway status codes instead of a generic 500."""
    if isinstance(exc, httpx.TimeoutException):
        status, message = 504, "model backend timed out"
    elif isinstance(exc, httpx.HTTPStatusError):
        status, message = 502, f"model backend returned HTTP {exc.response.status_code}"
    else:  # connection refused, DNS failure, ...
        status, message = 503, "model backend unavailable"
    LLM_UPSTREAM_ERRORS.labels(type(exc).__name__).inc()
    log_event(
        "upstream_error",
        level=logging.WARNING,
        path=request.url.path,
        status=status,
        error_type=type(exc).__name__,
    )
    # OpenAI-style error body, so OpenAI SDKs can read error.message.
    return JSONResponse(
        status_code=status, content={"error": {"message": message, "type": "upstream_error"}}
    )


def sse(data: dict, event: str | None = None) -> str:
    """Format one Server-Sent Event. JSON-encoding keeps newlines inside tokens safe."""
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data)}\n\n"


@app.get("/live")
async def live() -> dict:
    """Liveness: the process answers. No dependency check, so an Ollama outage makes the
    pod not-ready (/health) instead of getting it restarted in a loop."""
    return {"status": "ok"}


@app.get("/health")
async def health(response: Response) -> dict:
    """Readiness check: are we able to reach Ollama?"""
    try:
        async with httpx.AsyncClient(timeout=2) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            r.raise_for_status()
    except httpx.HTTPError as exc:
        response.status_code = 503
        return {"status": "unavailable", "ollama": "unreachable", "error": str(exc)}
    return {"status": "ok", "ollama": "reachable"}


@app.get("/metrics", include_in_schema=False)
async def metrics() -> PlainTextResponse:
    """Prometheus scrape endpoint. Public like /health; keep it on the internal network."""
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# --- Simple API: one message in, one answer out ------------------------------------------


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int


def user_message(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


@app.post("/chat", dependencies=[Depends(require_api_key)])
async def chat(request: ChatRequest) -> ChatResponse:
    data = await complete(chat_payload(user_message(request.message), stream=False))
    observe_generation("/chat", data)
    # Log sizes, never the prompt or answer text: user data must not leak into logs.
    log_event(
        "chat_completed",
        endpoint="/chat",
        model=data["model"],
        prompt_tokens=data["prompt_eval_count"],
        completion_tokens=data["eval_count"],
    )
    return ChatResponse(
        answer=data["message"]["content"],
        model=data["model"],
        prompt_tokens=data["prompt_eval_count"],
        completion_tokens=data["eval_count"],
    )


@app.post("/chat/stream", dependencies=[Depends(require_api_key)])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    start = time.perf_counter()
    # Connect BEFORE returning the response: errors here still become 503/504/502.
    stream = await OllamaStream.open(chat_payload(user_message(request.message), stream=True))

    async def events() -> AsyncIterator[str]:
        ttft = None
        try:
            async for chunk in stream.chunks():
                if ttft is None and chunk.get("message", {}).get("content"):
                    ttft = time.perf_counter() - start
                if chunk.get("done"):
                    observe_generation("/chat/stream", chunk, ttft)
                    log_event(
                        "stream_completed",
                        endpoint="/chat/stream",
                        model=MODEL,
                        prompt_tokens=chunk["prompt_eval_count"],
                        completion_tokens=chunk["eval_count"],
                        ttft_ms=round(ttft * 1000, 1) if ttft is not None else None,
                        total_ms=round((time.perf_counter() - start) * 1000, 1),
                        done_reason=chunk.get("done_reason"),
                    )
                    yield sse(
                        {
                            "prompt_tokens": chunk["prompt_eval_count"],
                            "completion_tokens": chunk["eval_count"],
                            "done_reason": chunk.get("done_reason"),
                        },
                        event="done",
                    )
                    break
                yield sse({"token": chunk["message"]["content"]})
        except httpx.HTTPError as exc:
            # Failure mid-stream: headers are already sent, so report it as an SSE event.
            log_event("stream_failed", level=logging.WARNING, error_type=type(exc).__name__)
            yield sse({"error": "model backend failed during streaming"}, event="error")
        finally:
            await stream.aclose()

    return StreamingResponse(events(), media_type="text/event-stream")
