"""Opt-in tests. Only the session's disposable Docker container can be stopped."""

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from test_security import api as api
from test_security import ask, auth, upload

from app.auth import Principal
from app.retrieval import RetrievalConfig, Retriever
from scripts.download_corpus import OUT, parse_corpus
from scripts.eval_retrieval import region_of_doc

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def docker_only(sandbox):
    if not sandbox:
        pytest.skip("requires --qdrant-docker LOCAL_CONTEXT")


def reconnect(sandbox, store):
    sandbox.wait()
    store.client.close()
    store.client = QdrantClient(
        url=sandbox.url, timeout=2, check_compatibility=False, trust_env=False
    )


def test_restart_preserves_ownership_and_delete(sandbox, api, store):
    with api() as c:
        assert upload(c).status_code == 201
        assert upload(c, b"rent beta", key="south-test").status_code == 201
        assert upload(c, name="removed.txt").status_code == 201
        assert c.delete("/documents/removed", headers=auth()).status_code == 204
    sandbox.docker("restart", sandbox.cid)
    reconnect(sandbox, store)
    with api() as c:
        assert "alpha" in ask(c).text
        assert "beta" in ask(c, "south-test").text
        assert ask(c, "bob-test").status_code == 409
        assert ask(c, doc_id="removed").status_code == 404


@pytest.mark.parametrize("failure", ["kill", "pause"])
def test_interrupted_batch(sandbox, api, store, monkeypatch, failure):
    reconnect(sandbox, store)
    with api() as c:
        assert upload(c).status_code == 201
        original = store.client.upsert
        interrupted = False

        def interrupt(*a, **kw):
            nonlocal interrupted
            result = original(*a, **kw)
            if not interrupted:
                assert len(kw["points"]) == 32
                sandbox.docker(failure, sandbox.cid)
                interrupted = True
            return result

        try:
            with monkeypatch.context() as m:
                m.setattr(store.client, "upsert", interrupt)
                start = time.perf_counter()
                status = upload(c, b"rent partial " * 3000).status_code
                elapsed = time.perf_counter() - start
                print(f"{failure}: HTTP {status} elapsed={elapsed:.3f}s")
                assert interrupted and status == 503
                if failure == "pause":
                    assert elapsed >= 2
        finally:
            if interrupted:
                sandbox.docker("start" if failure == "kill" else "unpause", sandbox.cid)
    reconnect(sandbox, store)
    with api() as c:
        r = ask(c)
        assert "alpha" in r.text and "partial" not in r.text
        assert upload(c, b"rent recovered").status_code == 201
        assert "recovered" in ask(c).text
        assert store.client.count(store.collection, exact=True).count == 2


def rss_mib():
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024


def sample(sandbox, stage):
    mem = sandbox.docker("stats", "--no-stream", "--format", "{{.MemUsage}}", sandbox.cid)
    print(f"{stage}: pytest_rss={rss_mib():.1f}MiB qdrant={mem}")


def test_public_corpus_replay_and_retrieval(sandbox, api, store, embedder, request):
    if not request.config.getoption("--replay-corpus"):
        pytest.skip("requires local public corpus and --replay-corpus")
    # Strict allowlist. Read only the public sources named in the repository, never a live DB.
    manifest = {r["file"]: r for r in json.loads((OUT / "manifest.json").read_text())}
    docs = [d for d in parse_corpus() if manifest.get(d["file"], {}).get("sha256")]
    assert len(docs) == 27
    for d in docs:
        path = OUT / d["file"]
        assert path.resolve().parent == OUT.resolve() and not path.is_symlink()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.name]["sha256"]

    sample(sandbox, "before")
    start = time.perf_counter()
    with api() as c:
        assert c.get("/documents", headers=auth()).json() == []
        for d in docs:
            content = (OUT / d["file"]).read_bytes()
            assert hashlib.sha256(content).hexdigest() == manifest[d["file"]]["sha256"]
            r = upload(
                c,
                content,
                d["file"],
                doc_id=d["doc_id"],
                region=region_of_doc(d["doc_id"]),
            )
            assert r.status_code == 201, (d["doc_id"], r.status_code)
        listed = c.get("/documents", headers=auth()).json()
        assert len(listed) == len(docs) and sum(d["chunks"] for d in listed) == 1290
        assert c.get("/documents", headers=auth("south-test")).json() == []
    print(
        f"migration: documents={len(listed)} chunks=1290 seconds={time.perf_counter() - start:.2f}"
    )
    sample(sandbox, "ingested")

    def snapshot():
        chunks = store.scoped(Principal("north", "alice")).all_chunks()
        return {
            c["chunk_id"]: (c["version"], c["region"], hashlib.sha256(c["text"].encode()).digest())
            for c in chunks
        }

    before = snapshot()
    assert len(before) == 1290
    sandbox.docker("restart", sandbox.cid)
    reconnect(sandbox, store)
    owner = store.scoped(Principal("north", "alice"))
    assert owner.list_documents() == {d["doc_id"]: d["chunks"] for d in listed}
    assert snapshot() == before
    assert not store.scoped(Principal("south", "alice")).all_chunks()
    questions = [
        q["question"]
        for q in map(json.loads, (ROOT / "data/eval/questions.jsonl").read_text().splitlines())
        if q["answerable"]
    ]
    for mode in ["dense", "bm25", "hybrid"]:
        r = Retriever(embedder, owner, RetrievalConfig(mode, region_filter=True))
        times = []
        for q in [questions[0], *questions]:
            start = time.perf_counter()
            results = r.search(q, k=4)
            times.append((time.perf_counter() - start) * 1000)
            assert all(h["tenant_id"] == "north" and h["owner_id"] == "alice" for h in results)
        cold = times.pop(0)
        times.sort()
        n = len(times)
        print(
            f"{mode} k=4 n={n} first={cold:.2f}ms p50={times[math.ceil(n * 0.5) - 1]:.2f}ms "
            f"p95={times[math.ceil(n * 0.95) - 1]:.2f}ms"
        )
        sample(sandbox, mode)
    # A resumed migration may replay an already published document. Other owners
    # and documents must be unaffected and no duplicate points should remain.
    d = docs[0]
    with api() as c:
        content = (OUT / d["file"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == manifest[d["file"]]["sha256"]
        assert (
            upload(
                c, content, d["file"], doc_id=d["doc_id"], region=region_of_doc(d["doc_id"])
            ).status_code
            == 201
        )
        assert c.get("/documents", headers=auth()).json() == listed
        assert ask(c, "south-test", doc_id=d["doc_id"]).status_code == 404
    after = snapshot()
    assert {k: v[1:] for k, v in before.items()} == {k: v[1:] for k, v in after.items()}
    assert store.client.count(store.collection, exact=True).count == 1290 + 27
