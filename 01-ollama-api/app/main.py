import json
import logging
import os
import time
from collections.abc import AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.log import log_event

# Where Ollama runs. Overridable so the same code works on the host, in Docker and in k3d.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.getenv("MODEL", "llama3.2:3b")

# Limits are set by the service, never by the client (protects the 8 GB machine).
NUM_CTX = 2048
MAX_OUTPUT_TOKENS = 512

# Generation can take long, but connecting must be fast.
TIMEOUT = httpx.Timeout(120, connect=2)
# Retry only failed connections (the request never reached Ollama). Never retry timeouts
# or HTTP errors: the model may already be generating, so a retry would double the load.
CONNECT_RETRIES = 2

app = FastAPI(title="Ollama API")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One log line per request. For streaming, duration is until headers are sent."""
    start = time.perf_counter()
    response = await call_next(request)
    log_event(
        "request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=round((time.perf_counter() - start) * 1000, 1),
    )
    return response


def ollama_client() -> httpx.AsyncClient:
    transport = httpx.AsyncHTTPTransport(retries=CONNECT_RETRIES)
    return httpx.AsyncClient(transport=transport, timeout=TIMEOUT)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int


def build_payload(message: str, stream: bool) -> dict:
    """Ollama /api/chat request body. Options are fixed by the service."""
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": message}],
        "stream": stream,
        "options": {"num_ctx": NUM_CTX, "num_predict": MAX_OUTPUT_TOKENS},
    }


@app.exception_handler(httpx.HTTPError)
async def upstream_error(request: Request, exc: httpx.HTTPError) -> JSONResponse:
    """Map Ollama failures to gateway status codes instead of a generic 500."""
    if isinstance(exc, httpx.TimeoutException):
        status, message = 504, "model backend timed out"
    elif isinstance(exc, httpx.HTTPStatusError):
        status, message = 502, f"model backend returned HTTP {exc.response.status_code}"
    else:  # connection refused, DNS failure, ...
        status, message = 503, "model backend unavailable"
    log_event(
        "upstream_error",
        level=logging.WARNING,
        path=request.url.path,
        status=status,
        error_type=type(exc).__name__,
    )
    return JSONResponse(status_code=status, content={"error": message})


def sse(data: dict, event: str | None = None) -> str:
    """Format one Server-Sent Event. JSON-encoding keeps newlines inside tokens safe."""
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data)}\n\n"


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


@app.post("/chat")
async def chat(request: ChatRequest) -> ChatResponse:
    async with ollama_client() as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=build_payload(request.message, False))
        r.raise_for_status()
    data = r.json()
    # Log sizes, never the prompt or answer text: user data must not leak into logs.
    log_event(
        "chat_completed",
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


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    payload = build_payload(request.message, True)
    start = time.perf_counter()

    # Connect to Ollama BEFORE returning the response: once the 200 headers are sent,
    # the status code can no longer change. Errors here go to upstream_error (503/504/502).
    client = ollama_client()
    try:
        upstream = await client.send(
            client.build_request("POST", f"{OLLAMA_URL}/api/chat", json=payload), stream=True
        )
        upstream.raise_for_status()
    except httpx.HTTPError:
        await client.aclose()
        raise

    async def events() -> AsyncIterator[str]:
        ttft = None
        try:
            async for line in upstream.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if ttft is None and chunk.get("message", {}).get("content"):
                    ttft = time.perf_counter() - start
                if chunk.get("done"):
                    log_event(
                        "stream_completed",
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
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(events(), media_type="text/event-stream")
