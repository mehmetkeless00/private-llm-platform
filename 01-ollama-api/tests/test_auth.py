"""API-key auth: protected endpoints need `Authorization: Bearer <key>`, /health does not."""

import pytest
import respx
from fastapi.testclient import TestClient

from app.main import OLLAMA_URL, app

anonymous = TestClient(app)  # no Authorization header

PROTECTED = [
    ("POST", "/chat", {"message": "hi"}),
    ("POST", "/chat/stream", {"message": "hi"}),
    ("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("GET", "/v1/models", None),
]


@pytest.mark.parametrize(("method", "path", "body"), PROTECTED)
@pytest.mark.parametrize(
    "headers",
    [
        {},  # no header
        {"Authorization": "Bearer wrong-key"},
        {"Authorization": "test-key"},  # missing "Bearer"
        {"Authorization": "Bearer "},  # empty key
    ],
)
def test_protected_endpoints_reject_bad_keys(method, path, body, headers):
    with respx.mock(base_url=OLLAMA_URL, assert_all_called=False) as ollama:
        route = ollama.post("/api/chat")
        r = anonymous.request(method, path, json=body, headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"
    assert not route.called  # rejected before any model work


def test_every_configured_key_works():
    for key in ["test-key", "second-key"]:
        r = anonymous.get("/v1/models", headers={"Authorization": f"Bearer {key}"})
        assert r.status_code == 200


def test_health_is_public_for_kubernetes_probes():
    with respx.mock(base_url=OLLAMA_URL) as ollama:
        ollama.get("/api/tags").respond(200, json={"models": []})
        assert anonymous.get("/health").status_code == 200


def test_no_keys_configured_rejects_everything(monkeypatch):
    monkeypatch.setattr("app.auth.API_KEYS", [])
    r = anonymous.get("/v1/models", headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 401


def test_duplicate_credentials_are_rejected():
    headers = [("Authorization", "Bearer test-key"), ("Authorization", "Bearer second-key")]
    assert anonymous.get("/v1/models", headers=headers).status_code == 401


def test_non_ascii_credentials_are_rejected():
    client = TestClient(app, raise_server_exceptions=False)
    assert (
        client.get("/v1/models", headers=[(b"authorization", b"Bearer invalid-\xff")]).status_code
        == 401
    )
