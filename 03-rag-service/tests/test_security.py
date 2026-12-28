"""Exercise the real ASGI routes with deterministic embeddings and a mock chat backend."""

import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from app import documents, ingest, main
from app.main import create_app
from app.retrieval import RetrievalConfig

KEYS = "north:alice:alice-test,north:bob:bob-test,south:alice:south-test"


@pytest.fixture
def api(monkeypatch, embedder, store):
    monkeypatch.setenv("RAG_API_KEYS", KEYS)
    prompts = []

    def chat(request):
        prompts.append(request.content.decode())
        return httpx.Response(200, json={"message": {"content": "Rent [1]."}})

    def make(mode="hybrid"):
        client = httpx.Client(base_url="http://model", transport=httpx.MockTransport(chat))
        app = create_app(embedder, store, client, RetrievalConfig(mode, region_filter=True))
        return TestClient(app, raise_server_exceptions=False)

    make.prompts = prompts
    return make


def auth(key="alice-test"):
    return {"Authorization": f"Bearer {key}"}


def upload(c, data=b"rent alpha", name="rules.txt", key="alice-test", **fields):
    return c.post("/documents", headers=auth(key), files={"file": (name, data)}, data=fields)


def ask(c, key="alice-test", **opts):
    return c.post("/ask", headers=auth(key), json={"question": "rent rules?", **opts})


@pytest.mark.parametrize("header", [None, "Basic alice-test", "Bearer wrong", "Bearer "])
def test_deny_before_body_parsing(api, header):
    with api() as c:
        headers = {"Authorization": header} if header else {}
        for method, url in [
            ("GET", "/documents"),
            ("POST", "/documents"),
            ("DELETE", "/documents/x"),
            ("POST", "/ask"),
        ]:
            r = c.request(method, url, headers=headers)
            assert r.status_code == 401
            assert r.headers["www-authenticate"] == "Bearer"
        assert not api.prompts


def test_no_config_fails_closed(api, monkeypatch):
    monkeypatch.delenv("RAG_API_KEYS")
    with api() as c:
        assert upload(c).status_code == 401
        assert c.get("/live").status_code == 200


def test_duplicate_credentials_rejected(api, monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", KEYS + ",south:bob:alice-test")
    with pytest.raises(ValueError, match="RAG_API_KEYS"):
        with api():
            pass


@pytest.mark.parametrize("other", ["bob-test", "south-test"])
@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_private_namespace_including_prompt_cache_and_citations(api, other, mode):
    with api(mode) as c:
        assert upload(c).status_code == 201
        assert "alpha" in ask(c).text
        assert c.get("/health").json() == {"status": "ok"}
        assert c.get("/documents", headers=auth(other)).json() == []
        assert c.delete("/documents/rules", headers=auth(other)).status_code == 404
        assert ask(c, other).status_code == 409
        assert ask(c, other, doc_id="rules").status_code == 404
        assert len(api.prompts) == 1
        assert (
            upload(c, b"rent beta", key=other, tenant_id="north", owner_id="alice").status_code
            == 201
        )
        r = ask(c, other, doc_id="rules", tenant_id="north", owner_id="alice")
        assert r.status_code == 200
        assert "alpha" not in r.text and "alpha" not in api.prompts[-1]
        assert r.json()["sources"][0]["snippet"] == "rent beta"
        assert "alpha" in ask(c).text
        assert c.delete("/documents/rules", headers=auth(other)).status_code == 204
        assert ask(c, other).status_code == 409
        assert "alpha" in ask(c).text


@pytest.mark.parametrize("data,name", [(b"", "rules.txt"), (b"bad pdf", "rules.pdf")])
def test_invalid_replacement_keeps_document(api, data, name):
    with api() as c:
        assert upload(c).status_code == 201
        assert upload(c, data, name).status_code == 422
        assert "alpha" in ask(c).text


def test_partial_vector_write_never_replaces_active_version(api, store, monkeypatch):
    with api() as c:
        assert upload(c).status_code == 201
        real = store.client.upsert

        def partial(collection_name, points, **kwargs):
            real(collection_name, points=points[:1], **kwargs)
            raise ResponseHandlingException(httpx.ConnectError("failed"))

        with monkeypatch.context() as m:
            m.setattr(store.client, "upsert", partial)
            assert upload(c, b"rent beta " * 210).status_code == 503
    with api() as restarted:
        r = ask(restarted)
        assert "alpha" in r.text and "beta" not in r.text
        assert upload(restarted, b"rent gamma").status_code == 201
        assert "gamma" in ask(restarted).text


def test_publication_failure_leaves_previous_version(api, store, monkeypatch):
    with api() as c:
        assert upload(c).status_code == 201
        real = store.client.upsert
        calls = 0

        def fail_publish(*args, **kw):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ResponseHandlingException(httpx.ConnectError("failed"))
            return real(*args, **kw)

        monkeypatch.setattr(store.client, "upsert", fail_publish)
        assert upload(c, b"rent beta").status_code == 503
        assert "alpha" in ask(c).text


@pytest.mark.parametrize(
    "module,attr,data,name",
    [
        (documents, "MAX_PAGES", b"<h2>A</h2><h2>B</h2>", "rules.html"),
        (documents, "MAX_TEXT_CHARS", b"abc", "rules.txt"),
        (ingest, "MAX_CHUNKS", b"word " * 300, "rules.txt"),
        (ingest, "MAX_CHUNK_CHARS", b"longword", "rules.txt"),
    ],
)
def test_resource_limits_before_embedding(api, embedder, monkeypatch, module, attr, data, name):
    monkeypatch.setattr(module, attr, 1, raising=False)
    monkeypatch.setattr(embedder, "embed", lambda _: pytest.fail("should reject before embedding"))
    with api() as c:
        assert upload(c, data, name).status_code == 413


def test_request_budget_counts_chunked_body(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_REQUEST_BYTES", 100, raising=False)
    with api() as c:
        assert upload(c).status_code == 413
        r = c.post(
            "/documents",
            content=iter([b"x" * 80, b"x" * 80]),
            headers={**auth(), "Content-Type": "multipart/form-data; boundary=foo"},
        )
        assert r.status_code == 413


def test_other_owner_cannot_delete_or_list(api):
    with api() as c:
        upload(c)
        forged = {**auth("bob-test"), "X-User-ID": "alice", "X-Tenant-ID": "north"}
        assert c.delete("/documents/rules", headers=forged).status_code == 404
        assert c.get("/documents", headers=forged).json() == []


def test_distinct_tenants_can_use_same_id(api):
    with api() as c:
        upload(c)
        upload(c, b"rent beta", key="south-test")
        assert "alpha" in ask(c).text
        assert "beta" in ask(c, "south-test").text


def test_list_and_search_private(api):
    with api() as c:
        upload(c)
        assert c.get("/documents", headers=auth("south-test")).json() == []
        assert ask(c, "south-test").status_code == 409


def test_file_limit_including_multipart_overhead(api, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    with api() as c:
        assert upload(c, b"x" * 10).status_code == 201
        assert upload(c, b"x" * 11).status_code == 413


def test_multiple_files_rejected(api):
    with api() as c:
        r = c.post(
            "/documents",
            headers=auth(),
            files=[("file", ("a.txt", b"a")), ("file", ("b.txt", b"b"))],
        )
        assert r.status_code == 400


def test_owner_budget_before_embedding_excludes_replacement(api, monkeypatch):
    monkeypatch.setattr(ingest, "MAX_OWNER_CHUNKS", 1, raising=False)
    with api() as c:
        assert upload(c).status_code == 201
        assert upload(c, b"rent beta").status_code == 201
        assert upload(c, name="other.txt").status_code == 413
        assert upload(c, name="other.txt", key="bob-test").status_code == 201
        assert c.delete("/documents/rules", headers=auth()).status_code == 204
        assert upload(c, name="other.txt").status_code == 201


def test_upload_busy_and_file_slot_recovery(api):
    with api() as c:
        with c.app.state.upload_slot:
            assert upload(c).status_code == 429
        assert upload(c).status_code == 201


def test_auth_openapi(api):
    with api() as c:
        spec = c.get("/openapi.json").json()
        assert spec["paths"]["/documents"]["post"]["security"]
        assert spec["paths"]["/ask"]["post"]["security"]


def test_duplicate_header_rejected(api):
    with api() as c:
        r = c.get(
            "/documents",
            headers=[("Authorization", "Bearer bob-test"), ("Authorization", "Bearer alice-test")],
        )
        assert r.status_code == 401


def test_ack_lost_after_publication(api, store, monkeypatch):
    real = store.client.upsert

    def no_ack(collection, points, **kw):
        result = real(collection, points=points, **kw)
        if points[0].payload["kind"] == "manifest":
            raise ResponseHandlingException(httpx.ReadTimeout("lost ack"))
        return result

    with api() as c:
        upload(c)
        assert "alpha" in ask(c).text
        monkeypatch.setattr(store.client, "upsert", no_ack)
        assert upload(c, b"rent beta").status_code == 503
        r = ask(c)
        assert "beta" in r.text and "alpha" not in r.text


def test_cleanup_failure_cannot_resurrect_document(api, store, monkeypatch):
    def fail(*args, **kwargs):
        raise ResponseHandlingException(httpx.ConnectError("cleanup failed"))

    with api() as c:
        upload(c)
        with monkeypatch.context() as m:
            m.setattr(store.client, "delete", fail)
            assert upload(c, b"rent beta").status_code == 201
        assert "alpha" not in ask(c).text
        assert c.delete("/documents/rules", headers=auth()).status_code == 204
        assert ask(c).status_code == 409


def test_ingest_embedding_failure_keeps_previous(api, embedder, monkeypatch):
    with api() as c:
        upload(c)

        def fail(_):
            raise httpx.ReadTimeout("model unavailable")

        monkeypatch.setattr(embedder, "embed", fail)
        assert upload(c, b"rent beta").status_code == 504
        assert "alpha" in ask(c).text


def test_silent_partial_write_rejected(api, store, monkeypatch):
    real = store.client.upsert

    def short(collection, points, **kw):
        return real(collection, points=points[:1], **kw)

    with api() as c:
        upload(c)
        monkeypatch.setattr(store.client, "upsert", short)
        assert upload(c, b"rent beta " * 210).status_code == 503
        assert "alpha" in ask(c).text


def test_unowned_old_points_hidden(api, store):
    from qdrant_client.models import Distance, PointStruct, VectorParams

    store.client.create_collection(
        store.collection, vectors_config=VectorParams(size=8, distance=Distance.COSINE)
    )
    store.client.upsert(
        store.collection,
        points=[
            PointStruct(
                id=42,
                vector=[1.0] * 8,
                payload={"doc_id": "rules", "page": 1, "text": "rent legacy", "chunk_id": "legacy"},
            )
        ],
    )
    with api() as c:
        assert c.get("/documents", headers=auth()).json() == []
        assert upload(c).status_code == 201
        assert "legacy" not in ask(c).text
        assert store.client.retrieve(store.collection, ids=[42])


def test_active_document_survives_disk_restart(tmp_path, embedder, monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", KEYS)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path))
    with TestClient(create_app(embedder)) as c:
        assert upload(c).status_code == 201
    with TestClient(create_app(embedder)) as c:
        assert c.get("/documents", headers=auth()).json() == [{"doc_id": "rules", "chunks": 1}]
        assert c.get("/documents", headers=auth("south-test")).json() == []


def test_late_cleanup_cannot_delete_future_upload(api, store, monkeypatch):
    # The client can time out while Qdrant still has a filtered deletion queued.
    delayed = []
    real = store.client.delete

    def timeout(*args, **kwargs):
        delayed.append((args, kwargs))
        raise ResponseHandlingException(httpx.ReadTimeout("delayed cleanup"))

    with api() as c:
        upload(c)
        with monkeypatch.context() as m:
            m.setattr(store.client, "delete", timeout)
            assert upload(c, b"rent beta").status_code == 201
        assert delayed
        assert upload(c, b"rent gamma").status_code == 201
        for args, kwargs in delayed:
            real(*args, **kwargs)
        assert "gamma" in ask(c).text


def test_private_rerank_and_untargeted_search(api, store, embedder):
    from app.auth import Principal
    from app.retrieval import Retriever

    seen = []

    class Reranker:
        def rerank(self, question, hits):
            seen.extend(h["text"] for h in hits)
            return hits

    with api() as c:
        upload(c, name="alpha.txt")
        upload(c, b"rent beta", "beta.txt", key="south-test")
        assert "beta" not in ask(c).text
        assert "beta" not in api.prompts[-1]
        limited = store.scoped(Principal("north", "alice"))
        r = Retriever(embedder, limited, RetrievalConfig("hybrid", rerank=True), Reranker())
        assert len(r.search("rent", k=4)) == 1
        assert seen == ["rent alpha"]
        assert not r.search("rent", k=4, doc_id="beta")


def test_full_batch_recovery(api, store, monkeypatch):
    with api() as c:
        upload(c)
        real = store.client.upsert
        batches = []

        def fail_second(collection, points, **kwargs):
            batches.append(len(points))
            if len(batches) == 2:
                raise ResponseHandlingException(httpx.ConnectError("failed batch"))
            return real(collection, points=points, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(store.client, "upsert", fail_second)
            assert upload(c, b"rent beta " * 3000).status_code == 503
        assert batches[0] == 32
        assert store.client.count(store.collection).count == 2
        assert "alpha" in ask(c).text


def test_text_input_budget(api, monkeypatch):
    monkeypatch.setattr(documents, "MAX_TEXT_INPUT_BYTES", 32, raising=False)
    with api() as c:
        assert upload(c, b"x" * 33).status_code == 413
        assert upload(c, b"<main>" + b"x" * 33 + b"</main>", name="test.html").status_code == 413


def test_late_delete_cannot_unpublish_new_document(api, store, monkeypatch):
    delayed = []
    with api() as c:
        upload(c)

        def timeout(*args, **kwargs):
            delayed.append((args, kwargs))
            raise ResponseHandlingException(httpx.ReadTimeout("delayed delete"))

        with monkeypatch.context() as m:
            m.setattr(store.client, "delete", timeout)
            assert c.delete("/documents/rules", headers=auth()).status_code == 503
        assert upload(c, b"rent gamma").status_code == 201
        for args, kwargs in delayed:
            store.client.delete(*args, **kwargs)
        assert "gamma" in ask(c).text


@pytest.mark.parametrize("existing", [True, False])
def test_delayed_publish_cannot_overwrite_new_version(api, store, monkeypatch, existing):
    delayed = []
    real = store.client.upsert

    def timeout(collection, points, **kw):
        if points[0].payload["kind"] == "manifest":
            delayed.append((collection, points, kw))
            raise ResponseHandlingException(httpx.ReadTimeout("late publish"))
        return real(collection, points=points, **kw)

    with api() as c:
        if existing:
            upload(c)
        with monkeypatch.context() as m:
            m.setattr(store.client, "upsert", timeout)
            assert upload(c, b"rent beta").status_code == 503
        assert upload(c, b"rent gamma").status_code == 201
        for collection, points, kw in delayed:
            real(collection, points=points, **kw)
        assert "gamma" in ask(c).text


def test_query_during_embedding_sees_complete_old_version(api, embedder, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    ready = threading.Event()
    resume = threading.Event()
    real = embedder.embed

    def pause(texts):
        ready.set()
        assert resume.wait(timeout=5)
        return real(texts)

    with api() as c, ThreadPoolExecutor(max_workers=1) as pool:
        assert upload(c).status_code == 201
        monkeypatch.setattr(embedder, "embed", pause)
        pending = pool.submit(upload, c, b"rent beta")
        try:
            assert ready.wait(timeout=5)
            assert "alpha" in ask(c).text
            assert upload(c, b"rent gamma").status_code == 429
        finally:
            resume.set()
        assert pending.result(timeout=5).status_code == 201
        r = ask(c)
        assert "beta" in r.text and "alpha" not in r.text


def test_large_json_and_declared_length_do_not_bypass_limit(api):
    with api() as c:
        r = c.post("/ask", headers=auth(), json={"question": "rent?", "extra": "x" * 20000})
        assert r.status_code == 413
        r = c.post(
            "/ask",
            headers={**auth(), "content-length": "5"},
            json={"question": "rent?", "extra": "x" * 20000},
        )
        assert r.status_code == 413


def test_rotating_credentials_preserves_ownership(api, monkeypatch):
    with api() as c:
        upload(c)
    monkeypatch.setenv("RAG_API_KEYS", "north:alice:rotation-test")
    with api() as c:
        assert ask(c).status_code == 401
        assert "alpha" in ask(c, "rotation-test").text


def test_timed_out_publish_landing_during_delete(api, store, monkeypatch):
    """A delayed CAS can win between reading and deleting the previous manifest."""
    delayed = []
    publish = store.client.upsert
    remove = store.client.delete

    def delay(collection, points, **kwargs):
        if points[0].payload["kind"] == "manifest":
            delayed.append((collection, points, kwargs))
            raise ResponseHandlingException(httpx.ReadTimeout("in flight"))
        return publish(collection, points=points, **kwargs)

    def race(*args, **kwargs):
        if delayed:
            collection, points, options = delayed.pop()
            publish(collection, points=points, **options)
        return remove(*args, **kwargs)

    with api() as c:
        assert upload(c).status_code == 201
        with monkeypatch.context() as m:
            m.setattr(store.client, "upsert", delay)
            assert upload(c, b"rent beta").status_code == 503
        monkeypatch.setattr(store.client, "delete", race)
        response = c.delete("/documents/rules", headers=auth())
        assert "beta" in ask(c).text
        assert response.status_code == 503
        assert c.delete("/documents/rules", headers=auth()).status_code == 204
        assert c.get("/documents", headers=auth()).json() == []


@pytest.mark.parametrize("other", ["bob-test", "south-test"])
@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_citation_evidence_is_owner_scoped(api, monkeypatch, other, mode):
    monkeypatch.setattr(main.answer_mod, "generate", lambda *args: "Rent is 500 [1].")
    with api(mode) as c:
        assert upload(c, b"Rent is 500.").status_code == 201
        assert upload(c, b"Rent is 300.", key=other).status_code == 201
        own = ask(c).json()["grounding"]
        assert own["status"] == "supported"
        assert not own["claims"][0]["conflicting_sources"]
        foreign = ask(c, other, question="Is rent 500?", owner_id="alice", tenant_id="north").json()
        assert foreign["grounding"]["status"] == "needs_review"
        assert foreign["unverified_numbers"] == ["500"]
        assert foreign["grounding"]["claims"][0]["supported_by"] == []


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_evidence_is_private_and_version_bound(api, mode):
    with api(mode) as c:
        for key, data in [
            ("alice-test", b"rent alpha"),
            ("bob-test", b"rent beta"),
            ("south-test", b"rent gamma"),
        ]:
            assert upload(c, data, key=key).status_code == 201
        source = ask(c).json()["sources"][0]
        path = "/evidence/" + source["evidence_id"]
        assert c.get(path).status_code == 401
        for other in ("bob-test", "south-test"):
            assert c.get(path, headers=auth(other)).status_code == 404
        own = c.get(path, headers=auth()).json()
        assert own["text"] == "rent alpha" and own["version"] == source["version"]
        assert "tenant_id" not in own and "owner_id" not in own
        assert upload(c, b"rent new").status_code == 201
        assert c.get(path, headers=auth()).status_code == 404
        path = "/evidence/" + ask(c).json()["sources"][0]["evidence_id"]
        assert c.delete("/documents/rules", headers=auth()).status_code == 204
        assert c.get(path, headers=auth()).status_code == 404


def test_conditional_upload_and_delete(api):
    with api() as c:

        def write(h):
            return c.post(
                "/documents", headers={**auth(), **h}, files={"file": ("rules.txt", b"rent alpha")}
            )

        assert write({"If-None-Match": "*"}).status_code == 201
        assert write({"If-None-Match": "*"}).status_code == 412
        info = c.get("/documents?versions=true", headers=auth()).json()
        assert info["retrieval"].startswith("hybrid")
        old = {"If-Match": '"' + info["documents"][0]["version"] + '"'}
        assert write(old).status_code == 201
        assert write(old).status_code == 412
        assert c.delete("/documents/rules", headers={**auth(), **old}).status_code == 412
        assert c.get("/documents", headers=auth()).json() == [{"doc_id": "rules", "chunks": 1}]
