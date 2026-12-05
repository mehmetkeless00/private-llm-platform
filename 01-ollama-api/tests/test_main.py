"""API tests with a mocked Ollama: no model, no network, runs in milliseconds."""

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.main import OLLAMA_URL, app
from tests.conftest import AUTH

client = TestClient(app, headers=AUTH)

OLLAMA_CHAT_REPLY = {
    "model": "llama3.2:3b",
    "message": {"role": "assistant", "content": "A cosy flat."},
    "done": True,
    "prompt_eval_count": 30,
    "eval_count": 4,
}


@pytest.fixture
def ollama():
    """Every request to Ollama inside a test hits this fake instead of the real server."""
    # assert_all_called=False: some tests check that a route is NOT called.
    with respx.mock(base_url=OLLAMA_URL, assert_all_called=False) as mock:
        yield mock


# --- /health -------------------------------------------------------------------------


def test_health_ok(ollama):
    ollama.get("/api/tags").respond(200, json={"models": []})
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["ollama"] == "reachable"


def test_health_503_when_ollama_down(ollama):
    ollama.get("/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    assert client.get("/health").status_code == 503


def test_live_does_not_call_ollama(ollama):
    ollama.get("/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    r = client.get("/live")
    assert r.status_code == 200
    assert not ollama.calls  # liveness must not depend on the model backend


# --- /chat ---------------------------------------------------------------------------


def test_chat_returns_answer(ollama):
    ollama.post("/api/chat").respond(200, json=OLLAMA_CHAT_REPLY)
    r = client.post("/chat", json={"message": "Describe a flat."})
    assert r.status_code == 200
    assert r.json() == {
        "answer": "A cosy flat.",
        "model": "llama3.2:3b",
        "prompt_tokens": 30,
        "completion_tokens": 4,
    }


def test_chat_sends_service_limits_not_client_values(ollama):
    route = ollama.post("/api/chat").respond(200, json=OLLAMA_CHAT_REPLY)
    client.post("/chat", json={"message": "hi", "num_ctx": 131072})
    sent = route.calls.last.request
    assert b'"num_ctx": 2048' in sent.content or b'"num_ctx":2048' in sent.content


@pytest.mark.parametrize("body", [{"message": ""}, {"message": "x" * 4001}, {}])
def test_chat_rejects_invalid_input(ollama, body):
    route = ollama.post("/api/chat")
    assert client.post("/chat", json=body).status_code == 422
    assert not route.called  # invalid requests never reach the model


@pytest.mark.parametrize(
    ("upstream", "expected_status"),
    [
        (httpx.ConnectError("refused"), 503),
        (httpx.ReadTimeout("slow"), 504),
        (httpx.Response(404, json={"error": "model not found"}), 502),
    ],
)
def test_chat_maps_upstream_errors(ollama, upstream, expected_status):
    route = ollama.post("/api/chat")
    if isinstance(upstream, httpx.Response):
        route.mock(return_value=upstream)
    else:
        route.mock(side_effect=upstream)
    r = client.post("/chat", json={"message": "hi"})
    assert r.status_code == expected_status
    assert "error" in r.json()


# --- /chat/stream --------------------------------------------------------------------


def test_stream_sends_tokens_then_done(ollama):
    ndjson = (
        '{"message": {"content": "Hel"}, "done": false}\n'
        '{"message": {"content": "lo\\n\\n"}, "done": false}\n'
        '{"message": {"content": ""}, "done": true, "done_reason": "stop",'
        ' "prompt_eval_count": 30, "eval_count": 2}\n'
    )
    ollama.post("/api/chat").respond(200, text=ndjson)
    r = client.post("/chat/stream", json={"message": "hi"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text == (
        'data: {"token": "Hel"}\n\n'
        'data: {"token": "lo\\n\\n"}\n\n'  # newline inside a token stays escaped
        "event: done\n"
        'data: {"prompt_tokens": 30, "completion_tokens": 2, "done_reason": "stop"}\n\n'
    )


def test_stream_503_when_ollama_down(ollama):
    ollama.post("/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    assert client.post("/chat/stream", json={"message": "hi"}).status_code == 503
