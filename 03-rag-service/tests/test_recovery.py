import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from qdrant_client.models import PointStruct

from app.auth import Principal
from app.ingest import ingest
from scripts import recovery as ops


def test_changed_archive_and_retention(tmp_path):
    for n in range(4):
        d = tmp_path / f"run{n}"
        d.mkdir()
        (d / "data").write_bytes(bytes([n]))
        ops.seal(d, "postgres", {"sha256": "a" * 64}, "14", created=n + 1)
    assert len(ops.expired(tmp_path, keep=2, days=1)) == 2
    (d / "data").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        ops.checked(d)
    assert len(ops.expired(tmp_path, keep=2, days=1)) == 1
    assert len(list(tmp_path.glob("*/data"))) == 4


def test_recovery_defaults_and_validation(tmp_path):
    with pytest.raises(ValueError):
        ops.qclient("http://example.org:6333")
    with pytest.raises(ValueError):
        ops.expired(tmp_path, keep=0, days=1)
    ops.main(["backup", "postgres", str(tmp_path / "new")])
    assert not (tmp_path / "new").exists()


def test_qdrant_restore(sandbox, store, embedder, tmp_path):
    if not sandbox:
        pytest.skip("needs disposable Qdrant")
    a, b = Principal("north", "alice"), Principal("south", "alice")
    for owner, data in [(a, b"rent alpha"), (b, b"rent beta")]:
        ingest("rules", "rules.txt", data, embedder, store.scoped(owner))
    pts, _ = store.client.scroll(store.collection, with_vectors=True)
    chunk = next(p for p in pts if p.payload["kind"] == "chunk")
    payload = {**chunk.payload, "version": "b" * 32}
    from app.store import point_id

    mid = point_id(f"manifest:{payload['tenant_id']}:alice:rules")
    orphan = PointStruct(
        id=point_id(f"{mid}:{payload['version']}:{payload['chunk_id']}"),
        vector=chunk.vector,
        payload=payload,
    )
    store.client.upsert(store.collection, [orphan])
    dest = tmp_path / "archive"
    common = ["qdrant", str(dest), "--url", sandbox.url]
    ops.main(["backup", *common, "--collection", store.collection, "--apply"])
    assert ops.checked(dest)["integrity"]["orphans"] == 1
    with pytest.raises(FileExistsError):
        ops.main(["backup", *common, "--collection", store.collection, "--apply"])
    initial = store.client.get_collections()
    ops.main(["restore", *common, "--compact"])
    assert initial == store.client.get_collections()
    target = ops.main(["restore", *common, "--compact", "--apply"])
    from app.store import ChunkStore

    restored = ChunkStore(store.client, target)
    assert restored.scoped(a).all_chunks()[0]["text"] == "rent alpha"
    assert restored.scoped(b).all_chunks()[0]["text"] == "rent beta"
    assert store.client.count(store.collection).count == 5
    assert store.client.count(target).count == 4
    assert store.client.get_collection(target).config.params.vectors.size == 8
    print("Qdrant verified", ops.checked(dest)["bytes"], "bytes")


@pytest.mark.skipif(os.getenv("TEST_LOCAL_POSTGRES") != "1", reason="opt-in isolated initdb")
def test_pg_restore(monkeypatch):
    assert all(shutil.which(s) for s in ("initdb", "pg_ctl", "pg_dump", "pg_restore", "psql"))
    for key in list(os.environ):
        if key.startswith("PG"):
            monkeypatch.delenv(key)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        root = Path(tmp)
        data = str(root / "db")
        monkeypatch.setenv("PGHOST", tmp)
        monkeypatch.setenv("PGUSER", "test_admin")
        subprocess.run(
            [
                "initdb",
                "-D",
                data,
                "-U",
                "test_admin",
                "--auth=trust",
                "--encoding=UTF8",
                "--locale=C",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        ctl = ["pg_ctl", "-D", data, "-w"]
        subprocess.run(
            [
                *ctl,
                "-l",
                str(root / "pg.log"),
                "-o",
                f"-k {tmp} -c listen_addresses='' -c shared_buffers=16MB",
                "start",
            ],
            check=True,
        )
        try:
            ops.sql("postgres", "CREATE DATABASE litellm")
            ops.sql("litellm", "CREATE TABLE sample (id serial primary key, note text)")
            ops.sql("litellm", "INSERT INTO sample(note) VALUES ('demo'),('two')")
            args = ["postgres", str(root / "backup"), "--apply"]
            ops.main(["backup", *args])
            ops.sql("litellm", "INSERT INTO sample(note) VALUES ('later')")
            target = ops.main(["restore", *args])
            assert ops.sql(target, "SELECT count(*) FROM sample") == "2"
            assert ops.sql("litellm", "SELECT count(*) FROM sample") == "3"
            assert ops.sql(target, "SELECT nextval('sample_id_seq')") == "3"
            print("Postgres verified", ops.checked(root / "backup")["bytes"], "bytes")
        finally:
            subprocess.run([*ctl, "stop", "-m", "fast"], check=True)


def test_collection_selection_is_fail_closed(monkeypatch):
    from app.main import private_collection

    monkeypatch.delenv("RAG_COLLECTION", raising=False)
    assert private_collection() == "rag_private_v1"
    for name in ("chunks", "", "recovery_123"):
        monkeypatch.setenv("RAG_COLLECTION", name)
        with pytest.raises(ValueError):
            private_collection()
    monkeypatch.setenv("RAG_COLLECTION", "recovery_" + "d" * 32)
    assert private_collection().startswith("recovery_")


def test_recovery_failure_metrics_only_on_apply(tmp_path):
    d = tmp_path / "private_document"
    metrics = tmp_path / "collector"
    metrics.mkdir()
    args = ["restore", "qdrant", str(d), "--metrics-dir", str(metrics)]
    with pytest.raises(ValueError):
        ops.main(args)
    assert not list(metrics.iterdir())
    with pytest.raises(ValueError):
        ops.main([*args, "--apply"])
    text = next(metrics.glob("*.prom")).read_text()
    assert (
        'platform_recovery_last_failure_timestamp_seconds{backend="qdrant",operation="restore"}'
        in text
    )
    assert "private_document" not in text and str(tmp_path) not in text
