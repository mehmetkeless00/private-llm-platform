"""OpenAI-compatible Chat Completions API, so any OpenAI client can use this service.

Reference shape: https://platform.openai.com/docs/api-reference/chat
"""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Literal

import httpx
from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.auth import require_api_key
from app.log import log_event
from app.metrics import observe_generation
from app.ollama import MAX_OUTPUT_TOKENS, MODEL, OllamaStream, chat_payload, complete

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=8000)


class ChatCompletionRequest(BaseModel):
    model: str = MODEL
    messages: list[Message] = Field(min_length=1, max_length=50)
    max_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_TOKENS)
    temperature: float | None = Field(default=None, ge=0, le=2)
    stream: bool = False


def finish_reason(ollama_done_reason: str | None) -> str:
    # Ollama says "length" when it hit num_predict, "stop" when the model ended its turn.
    return "length" if ollama_done_reason == "length" else "stop"


def model_not_found(model: str) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={
            "error": {
                "message": f"model '{model}' not found; available: '{MODEL}'",
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
        },
    )


@router.get("/models")
async def list_models() -> dict:
    """OpenAI clients call this to discover models."""
    return {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "local"}]}


@router.post("/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    if request.model != MODEL:
        return model_not_found(request.model)

    payload = chat_payload(
        [m.model_dump() for m in request.messages],
        stream=request.stream,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    if request.stream:
        return await _stream(payload, completion_id, created)

    data = await complete(payload)
    usage = {
        "prompt_tokens": data["prompt_eval_count"],
        "completion_tokens": data["eval_count"],
        "total_tokens": data["prompt_eval_count"] + data["eval_count"],
    }
    observe_generation("/v1/chat/completions", data)
    log_event("chat_completed", endpoint="/v1/chat/completions", model=MODEL, **usage)
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": data["message"]["content"]},
                "finish_reason": finish_reason(data.get("done_reason")),
            }
        ],
        "usage": usage,
    }


async def _stream(payload: dict, completion_id: str, created: int) -> StreamingResponse:
    start = time.perf_counter()
    stream = await OllamaStream.open(payload)  # errors here still become 503/504/502

    def chunk(delta: dict, reason: str | None = None) -> str:
        body = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL,
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }
        return f"data: {json.dumps(body)}\n\n"

    async def events() -> AsyncIterator[str]:
        ttft = None
        yield chunk({"role": "assistant"})  # OpenAI sends the role in the first chunk
        try:
            async for c in stream.chunks():
                if c.get("done"):
                    observe_generation("/v1/chat/completions", c, ttft)
                    log_event(
                        "stream_completed",
                        endpoint="/v1/chat/completions",
                        model=MODEL,
                        prompt_tokens=c["prompt_eval_count"],
                        completion_tokens=c["eval_count"],
                        ttft_ms=round(ttft * 1000, 1) if ttft is not None else None,
                        total_ms=round((time.perf_counter() - start) * 1000, 1),
                        done_reason=c.get("done_reason"),
                    )
                    yield chunk({}, finish_reason(c.get("done_reason")))
                    break
                content = c["message"]["content"]
                if content:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    yield chunk({"content": content})
        except httpx.HTTPError as exc:
            log_event("stream_failed", level=logging.WARNING, error_type=type(exc).__name__)
            body = {"error": {"message": "model backend failed during streaming"}}
            yield f"data: {json.dumps(body)}\n\n"
        finally:
            await stream.aclose()
        yield "data: [DONE]\n\n"  # OpenAI's end-of-stream marker

    return StreamingResponse(events(), media_type="text/event-stream")
