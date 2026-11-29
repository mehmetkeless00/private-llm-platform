import json
import os
from collections.abc import AsyncIterator

import httpx
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Where Ollama runs. Overridable so the same code works on the host, in Docker and in k3d.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.getenv("MODEL", "llama3.2:3b")

# Limits are set by the service, never by the client (protects the 8 GB machine).
NUM_CTX = 2048
MAX_OUTPUT_TOKENS = 512

app = FastAPI(title="Ollama API")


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
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(f"{OLLAMA_URL}/api/chat", json=build_payload(request.message, False))
        r.raise_for_status()
    data = r.json()
    return ChatResponse(
        answer=data["message"]["content"],
        model=data["model"],
        prompt_tokens=data["prompt_eval_count"],
        completion_tokens=data["eval_count"],
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    payload = build_payload(request.message, True)

    async def events() -> AsyncIterator[str]:
        # The HTTP client lives inside the generator: it must stay open until the last token.
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as r:
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("done"):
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

    return StreamingResponse(events(), media_type="text/event-stream")
