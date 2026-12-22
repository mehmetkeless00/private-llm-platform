import re

import httpx
import pytest
from fastapi.testclient import TestClient

from console.accounts import account
from console.main import create_app

ORIGIN = "http://127.0.0.1:8088"
VERSION = "f" * 32
REF = "7b4786b4-b62f-5cda-9ffc-a6d3568b2241"
PASS = "ephemeral test passphrase"


@pytest.fixture()
def workspace():
    requests = []
    accounts = {
        name: account(PASS, name + "-private", "gateway-only", name == "north")
        for name in ["north", "south"]
    }

    def backend(request):
        requests.append(request)
        path = request.url.path
        if path == "/v1/models":
            assert request.headers["authorization"] == "Bearer gateway-only"
            return httpx.Response(
                200, json={"data": [{"id": "test-model"}], "secret": "hidden"}
            )
        if path in ("/health", "/live"):
            return httpx.Response(200)
        if path == "/metrics":
            return httpx.Response(
                200, text='rag_invalid_citations_total 2.0\nsecret{tenant="hidden"} 3\n'
            )
        key = request.headers["authorization"]
        name = key.split()[1].split("-")[0]
        if path == "/documents" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "retrieval": "hybrid",
                    "documents": [{"doc_id": name, "version": VERSION, "chunks": 1}],
                },
            )
        if path == "/evidence/" + REF and name == "north":
            return httpx.Response(
                200,
                json={
                    "version": VERSION,
                    "doc_id": name,
                    "text": "north only",
                    "page": 1,
                    "region": "uk",
                },
            )
        if path == "/documents" and request.method == "POST":
            return httpx.Response(201, json={"doc_id": name})
        if path == "/documents/" + name and request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(404, text="hidden")

    app = create_app(accounts, transport=httpx.MockTransport(backend))
    with TestClient(app, base_url=ORIGIN) as client:
        yield client, requests


def login(c, name="north"):
    r = c.post(
        "/login", headers={"Origin": ORIGIN}, data={"name": name, "password": PASS}
    )
    assert r.status_code == 200
    assert "private" not in r.text and PASS not in r.text
    token = re.search(r'name="csrf" content="([^"]+)"', r.text)[1]
    return {"Origin": ORIGIN, "X-CSRF-Token": token}


def test_csrf_expiry_and_boundaries(workspace):
    c, requests = workspace
    assert c.get("/api/documents").status_code == 401
    assert c.post("/login", data={"name": "north", "password": PASS}).status_code == 403
    h = login(c)
    assert c.post("/api/logout", headers={"Origin": ORIGIN}).status_code == 403
    assert (
        c.post(
            "/api/logout", headers={**h, "Origin": "https://evil.invalid"}
        ).status_code
        == 403
    )
    assert (
        c.post(
            "/api/ask", headers=h, json={"question": "abc", "tenant_id": "north"}
        ).status_code
        == 422
    )
    assert (
        c.get("/api/documents", headers=h).json()["documents"][0]["doc_id"] == "north"
    )
    assert c.get("/api/evidence/" + REF, headers=h).json()["text"] == "north only"
    old = c.cookies.get("session")
    south = login(c, "south")
    assert c.get("/api/documents", headers=h).status_code == 403
    r = c.get(
        "/api/documents?owner=north",
        headers={**south, "Authorization": "Bearer north-private"},
    )
    assert r.json()["documents"][0]["doc_id"] == "south"
    assert c.get("/api/evidence/" + REF, headers=south).status_code == 404
    assert (
        c.delete(
            "/api/documents/north", headers={**south, "If-Match": '"' + VERSION + '"'}
        ).status_code
        == 404
    )
    assert c.get("/api/reports", headers=south).status_code == 403
    assert c.get("/api/overview", headers=south).json()["metrics"] is None
    assert not any(r.url.path == "/metrics" for r in requests)
    assert c.post("/api/logout", headers=south).status_code == 204
    assert (
        c.get("/api/documents", headers={**h, "Cookie": "session=" + old}).status_code
        == 401
    )


def test_operator_and_artifacts(workspace):
    c, _ = workspace
    h = login(c)
    r = c.get("/api/overview", headers=h)
    assert "hidden" not in r.text and "gateway-only" not in r.text
    assert r.json()["models"] == ["test-model"]
    assert r.json()["metrics"]["invalid"] == 2
    assert "no-store" in r.headers["cache-control"]
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    data = c.get("/api/reports", headers=h).json()
    assert len(data["benchmark"]) == 12 and data["grounding"]["fp"] == 5
    assert "manual_correct" not in str(data)


def test_conditions_and_limits(workspace):
    c, requests = workspace
    h = login(c)
    assert c.delete("/api/documents/north", headers=h).status_code == 400
    assert (
        c.delete(
            "/api/documents/north", headers={**h, "If-Match": '"' + VERSION + '"'}
        ).status_code
        == 204
    )
    assert requests[-1].headers["If-Match"] == '"' + VERSION + '"'
    params = {
        "files": {"file": ("report.pdf", b"%PDF-test")},
        "data": {"doc_id": "report"},
    }
    assert c.post("/api/documents", headers=h, **params).status_code == 201
    assert requests[-1].headers["If-None-Match"] == "*"
    assert (
        c.post(
            "/api/documents", headers={**h, "content-length": "22000000"}, **params
        ).status_code
        == 413
    )


def test_revoke_on_auth_failure_and_scrub_upstream_errors():
    responses = iter([200, 429, 401])

    def backend(request):
        status = next(responses)
        return httpx.Response(
            status,
            headers={"Retry-After": "7"},
            json={"documents": [], "retrieval": "hybrid", "detail": "backend-private"},
        )

    app = create_app(
        {"north": account(PASS, "north-private")},
        transport=httpx.MockTransport(backend),
    )
    with TestClient(app, base_url=ORIGIN) as c:
        h = login(c)
        r = c.get("/api/documents", headers=h)
        assert r.status_code == 429 and r.headers["retry-after"] == "7"
        assert "backend-private" not in r.text
        assert c.get("/api/documents", headers=h).status_code == 401
        assert "session" not in c.cookies
        assert c.get("/api/documents", headers=h).status_code == 401


def test_wrong_passphrase_host_and_expiry(workspace, monkeypatch):
    c, requests = workspace
    assert c.get("/", headers={"host": "untrusted.test"}).status_code == 400
    assert (
        c.post(
            "/login",
            headers={"Origin": ORIGIN},
            data={"name": "north", "password": "wrong"},
        ).status_code
        == 401
    )
    assert not requests
    monkeypatch.setattr("console.main.TTL", -1)
    r = c.post(
        "/login",
        headers={"Origin": ORIGIN},
        data={"name": "north", "password": PASS},
        follow_redirects=False,
    )
    assert (
        "HttpOnly" in r.headers["set-cookie"]
        and "SameSite=strict" in r.headers["set-cookie"]
    )
    assert (
        c.get(
            "/api/documents", headers={"cookie": r.headers["set-cookie"].split(";")[0]}
        ).status_code
        == 401
    )


def test_reject_legacy_server_and_unsafe_origins(monkeypatch):
    users = {"north": account(PASS, "north-private")}
    app = create_app(
        users,
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[])),
    )
    with TestClient(app, base_url=ORIGIN) as c:
        r = c.post(
            "/login",
            headers={"Origin": ORIGIN},
            data={"name": "north", "password": PASS},
        )
        assert r.status_code == 503 and not c.cookies
    monkeypatch.setenv("CONSOLE_ORIGIN", "http://public.invalid")
    with pytest.raises(ValueError):
        create_app(users)


def test_artifacts_fail_closed(workspace, monkeypatch, tmp_path):
    c, _ = workspace
    h = login(c)
    monkeypatch.setattr("console.reports.ROOT", tmp_path)
    assert c.get("/api/reports", headers=h).status_code == 503
    assert c.get("/api/reports/unknown", headers=h).status_code == 404


def test_filter_unexpected_upstream_fields_and_schema():
    responses = iter(
        [{"documents": [], "retrieval": "dense"}] * 2
        + [
            {
                "documents": [
                    {"doc_id": "d", "chunks": 1, "version": VERSION, "owner": "hidden"}
                ],
                "retrieval": "dense",
                "internal": "hidden",
            },
            {"sources": []},
        ]
    )

    def backend(request):
        return httpx.Response(200, json=next(responses))

    app = create_app(
        {"north": account(PASS, "north-private")},
        transport=httpx.MockTransport(backend),
    )
    with TestClient(app, base_url=ORIGIN) as c:
        h = login(c)
        c.get("/api/documents", headers=h)
        r = c.get("/api/documents", headers=h)
        assert r.status_code == 200 and "hidden" not in r.text
        assert (
            c.post(
                "/api/ask", headers=h, json={"question": "What is supported?"}
            ).status_code
            == 502
        )
