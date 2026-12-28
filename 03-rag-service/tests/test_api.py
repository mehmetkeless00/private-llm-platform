import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app.main import config_from_env, create_app, doc_id_from
from app.retrieval import RetrievalConfig

CHAT_URL = "http://ollama/api/chat"


@pytest.fixture
def chat():
    # Mock only inference so HTTP to the disposable Qdrant remains real.
    router = respx.Router()
    yield router
    router.assert_all_called()


@pytest.fixture
def client(embedder, store, monkeypatch, chat):
    monkeypatch.setenv("RAG_API_KEYS", "tests:user:test-key")
    app = create_app(
        embedder,
        store,
        chat_client=httpx.Client(
            base_url="http://ollama", transport=httpx.MockTransport(chat.handler)
        ),
        retrieval=RetrievalConfig("hybrid", region_filter=True),
    )
    with TestClient(app, headers={"Authorization": "Bearer test-key"}) as c:
        yield c


def upload(client, name="rules.txt", body=b"Rent can rise once per year. Pets need consent."):
    return client.post("/documents", files={"file": (name, body, "text/plain")})


def test_doc_id_from_filename():
    assert doc_id_from("The Renters' Rights Act 2026.PDF") == "the_renters_rights_act_2026"


def test_upload_list_delete(client):
    r = upload(client)
    assert r.status_code == 201
    assert r.json() == {
        "doc_id": "rules",
        "pages": 1,
        "empty_pages": 0,
        "chunks": 1,
        "region": None,
    }
    assert client.get("/documents").json() == [{"doc_id": "rules", "chunks": 1}]
    assert client.delete("/documents/rules").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete("/documents/rules").status_code == 404


def test_upload_rejects_bad_type_and_bad_id(client):
    assert upload(client, name="photo.jpg").status_code == 415
    r = client.post(
        "/documents", files={"file": ("a.txt", b"x", "text/plain")}, data={"doc_id": "../etc"}
    )
    assert r.status_code == 422


def test_ask_before_upload_is_409(client):
    assert client.post("/ask", json={"question": "How often?"}).status_code == 409


def test_ask_returns_answer_and_sources(client, chat):
    upload(client)
    route = chat.post(CHAT_URL).mock(
        return_value=httpx.Response(200, json={"message": {"content": "Once per year [1]."}})
    )
    r = client.post("/ask", json={"question": "How often can rent rise?", "k": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Once per year [1]."
    assert body["sources"][0]["doc_id"] == "rules" and body["sources"][0]["cited"] is True
    assert "Rent can rise once per year." in route.calls.last.request.read().decode()


@pytest.mark.parametrize(
    "side_effect,status",
    [
        (httpx.ConnectError("refused"), 503),
        (httpx.ReadTimeout("slow"), 504),
        (httpx.Response(500), 502),
    ],
)
def test_llm_errors_map_to_gateway_codes(client, chat, side_effect, status):
    upload(client)
    chat.post(CHAT_URL).mock(side_effect=[side_effect])
    assert client.post("/ask", json={"question": "How often?"}).status_code == status


def test_question_validation(client):
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    assert client.post("/ask", json={"question": "How often?", "k": 50}).status_code == 422


def test_ask_uses_region_of_question(client, chat):
    for name, region, body in [
        ("nsw.txt", "au-nsw", b"Rent increase needs 60 days notice."),
        ("vic.txt", "au-vic", b"Rent increase needs 90 days notice."),
    ]:
        r = client.post(
            "/documents", files={"file": (name, body, "text/plain")}, data={"region": region}
        )
        assert r.status_code == 201 and r.json()["region"] == region
    chat.post(CHAT_URL).mock(
        return_value=httpx.Response(200, json={"message": {"content": "90 days [1]."}})
    )
    r = client.post("/ask", json={"question": "In Victoria, rent increase notice?"})
    assert [s["doc_id"] for s in r.json()["sources"]] == ["vic"]


def test_upload_rejects_bad_region(client):
    r = client.post(
        "/documents", files={"file": ("a.txt", b"x", "text/plain")}, data={"region": "Mars!"}
    )
    assert r.status_code == 422


def test_store_down_is_503(client, store, monkeypatch):
    # Qdrant server unreachable: qdrant-client wraps the connection error like this.
    def down(*args, **kwargs):
        raise ResponseHandlingException(httpx.ConnectError("refused"))

    monkeypatch.setattr(store.client, "collection_exists", down)
    assert client.get("/health").status_code == 503
    r = client.post("/ask", json={"question": "How often?"})
    assert r.status_code == 503 and r.json() == {"detail": "vector store unavailable"}


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, RetrievalConfig("hybrid", region_filter=True)),  # default
        ("dense", RetrievalConfig("dense")),
        ("bm25+rerank", RetrievalConfig("bm25", rerank=True)),
    ],
)
def test_config_from_env(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("RETRIEVAL", raising=False)
    else:
        monkeypatch.setenv("RETRIEVAL", value)
    assert config_from_env() == expected


def test_config_from_env_rejects_unknown_mode(monkeypatch):
    monkeypatch.setenv("RETRIEVAL", "magic+region")
    with pytest.raises(ValueError):
        config_from_env()  # fail at startup, not on the first question


def test_live_answers_without_store(client):
    assert client.get("/live").json() == {"status": "ok"}


def test_metrics_time_both_ask_stages(client, chat):
    upload(client)
    chat.post(CHAT_URL).mock(
        return_value=httpx.Response(200, json={"message": {"content": "Once per year [1]."}})
    )
    client.post("/ask", json={"question": "How often can rent rise?", "k": 2})
    text = client.get("/metrics").text
    assert 'rag_stage_duration_seconds_count{stage="retrieval"}' in text
    assert 'rag_stage_duration_seconds_count{stage="generation"}' in text
    # route template, not the raw path, as label value
    assert 'http_requests_total{method="POST",route="/ask",status="200"}' in text


def test_grounding_metrics_are_bounded_and_private(client, chat):
    from prometheus_client import REGISTRY

    def samples():
        return [
            REGISTRY.get_sample_value(name, labels) or 0
            for name, labels in [
                ("rag_grounding_checks_total", {"status": "needs_review"}),
                ("rag_invalid_citations_total", {}),
                ("rag_unsupported_claims_total", {}),
                ("rag_conflicting_claims_total", {}),
                ("rag_grounding_duration_seconds_count", {}),
                ("rag_ingestion_failures_total", {"reason": "rejected"}),
                ("rag_stage_duration_seconds_count", {"stage": "retrieval"}),
            ]
        ]

    before = samples()
    client.request("PRIVATEALIAS", "/live")
    assert upload(client, "hidden_file.pdf", b"invalid").status_code == 422
    assert upload(client, "other_private.txt", b"Rent is 500. ConfidentialText.").status_code == 201
    chat.post(CHAT_URL).respond(200, json={"message": {"content": "Rent is 900 [1][8]."}})
    assert client.post("/ask", json={"question": "ConfidentialQuestion rent?"}).status_code == 200
    assert samples() == [v + 1 for v in before]
    text = client.get("/metrics").text
    for marker in ("PRIVATEALIAS", "other_private", "Confidential", "test-key", "hidden_file"):
        assert marker not in text


def test_custom_method_is_not_a_metric_label(client):
    client.request("PRIVATEALIAS", "/live")
    assert "PRIVATEALIAS" not in client.get("/metrics").text
