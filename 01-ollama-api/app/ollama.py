"""Everything that talks to Ollama: config, HTTP client, request body, streaming."""

import json
import os
from collections.abc import AsyncIterator

import httpx

from app.metrics import LLM_IN_FLIGHT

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


def ollama_client() -> httpx.AsyncClient:
    transport = httpx.AsyncHTTPTransport(retries=CONNECT_RETRIES)
    return httpx.AsyncClient(transport=transport, timeout=TIMEOUT)


def chat_payload(
    messages: list[dict],
    stream: bool,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> dict:
    """Ollama /api/chat request body. Context size and the output cap come from the service."""
    options: dict = {
        "num_ctx": NUM_CTX,
        "num_predict": min(max_tokens or MAX_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS),
    }
    if temperature is not None:
        options["temperature"] = temperature
    return {"model": MODEL, "messages": messages, "stream": stream, "options": options}


async def complete(payload: dict) -> dict:
    """Non-streaming call. httpx errors propagate to the app's upstream_error handler."""
    with LLM_IN_FLIGHT.track_inprogress():
        async with ollama_client() as client:
            r = await client.post(f"{OLLAMA_URL}/api/chat", json=payload)
            r.raise_for_status()
    return r.json()


class OllamaStream:
    """Streaming call, split in two steps.

    1. `await OllamaStream.open(payload)` connects BEFORE the HTTP response starts, so
       connection errors can still become a 503/504/502 status code.
    2. `async for chunk in stream.chunks()` yields Ollama's JSON chunks.
    3. `await stream.aclose()` in the caller's `finally`: also runs when the client
       disconnects mid-stream, so the Ollama connection and the in-flight gauge never leak.
    """

    def __init__(self, client: httpx.AsyncClient, upstream: httpx.Response):
        self._client = client
        self._upstream = upstream
        self._closed = False

    @classmethod
    async def open(cls, payload: dict) -> "OllamaStream":
        client = ollama_client()
        LLM_IN_FLIGHT.inc()  # decremented when the stream is closed (or fails to open)
        try:
            upstream = await client.send(
                client.build_request("POST", f"{OLLAMA_URL}/api/chat", json=payload),
                stream=True,
            )
            upstream.raise_for_status()
        except httpx.HTTPError:
            LLM_IN_FLIGHT.dec()
            await client.aclose()
            raise
        return cls(client, upstream)

    async def chunks(self) -> AsyncIterator[dict]:
        async for line in self._upstream.aiter_lines():
            if line:
                yield json.loads(line)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        LLM_IN_FLIGHT.dec()
        await self._upstream.aclose()
        await self._client.aclose()
