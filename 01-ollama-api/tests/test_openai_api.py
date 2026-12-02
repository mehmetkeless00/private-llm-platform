"""Tests for the OpenAI-compatible endpoints, with a mocked Ollama."""

import json

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.main import OLLAMA_URL, app
from tests.conftest import AUTH

client = TestClient(app, headers=AUTH)


@pytest.fixture
def ollama():
    with respx.mock(base_url=OLLAMA_URL, assert_all_called=False) as mock:
        yield mock


def test_models_lists_the_served_model():
    r = client.get("/v1/models")
    assert r.status_code == 200
    assert r.json()["data"][0]["id"] == "llama3.2:3b"


def test_chat_completion_shape(ollama):
    ollama.post("/api/chat").respond(
        200,
        json={
            "model": "llama3.2:3b",
            "message": {"role": "assistant", "content": "Bedroom."},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 29,
            "eval_count": 3,
        },
    )
    r = client.post(
        "/v1/chat/completions",
        json={"model": "llama3.2:3b", "messages": [{"role": "user", "content": "One room?"}]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Bedroom."}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"] == {"prompt_tokens": 29, "completion_tokens": 3, "total_tokens": 32}


def test_messages_and_options_are_forwarded(ollama):
    route = ollama.post("/api/chat").respond(
        200,
        json={"model": "m", "message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1},
    )
    messages = [
        {"role": "system", "content": "You are a real-estate assistant."},
        {"role": "user", "content": "Hi"},
    ]
    client.post(
        "/v1/chat/completions",
        json={"messages": messages, "max_tokens": 50, "temperature": 0},
    )
    sent = json.loads(route.calls.last.request.content)
    assert sent["messages"] == messages
    assert sent["options"] == {"num_ctx": 2048, "num_predict": 50, "temperature": 0}


@pytest.mark.parametrize(
    "body",
    [
        {"messages": []},  # no messages
        {"messages": [{"role": "hacker", "content": "x"}]},  # unknown role
        {"messages": [{"role": "user", "content": "x"}], "max_tokens": 100_000},  # over the cap
        {"messages": [{"role": "user", "content": "x"}], "temperature": 5},
    ],
)
def test_invalid_requests_are_rejected(ollama, body):
    route = ollama.post("/api/chat")
    assert client.post("/v1/chat/completions", json=body).status_code == 422
    assert not route.called


def test_unknown_model_is_404(ollama):
    r = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "x"}]},
    )
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_stream_chunks_and_done_marker(ollama):
    ndjson = (
        '{"message": {"content": "Bed"}, "done": false}\n'
        '{"message": {"content": "room"}, "done": false}\n'
        '{"message": {"content": ""}, "done": true, "done_reason": "length",'
        ' "prompt_eval_count": 29, "eval_count": 2}\n'
    )
    ollama.post("/api/chat").respond(200, text=ndjson)
    r = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "x"}], "stream": True},
    )
    assert r.status_code == 200
    events = [line.removeprefix("data: ") for line in r.text.split("\n\n") if line]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "Bedroom"
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"


def test_upstream_down_returns_openai_style_error(ollama):
    ollama.post("/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 503
    assert r.json()["error"]["message"] == "model backend unavailable"
