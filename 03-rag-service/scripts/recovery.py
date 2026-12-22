"""Offline single-node backups. Every restore targets a new, randomly named resource."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx
from prometheus_client import CollectorRegistry, Gauge, write_to_textfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.store import point_id  # noqa:E402


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal(directory, kind, integrity, version, created=None):
    data = directory / "data"
    meta = dict(
        format=1,
        kind=kind,
        created=created or int(time.time()),
        version=version,
        bytes=data.stat().st_size,
        sha256=checksum(data),
        integrity=integrity,
    )
    with (directory / "manifest.json").open("x") as stream:
        json.dump(meta, stream, sort_keys=True)
    return meta


def checked(directory):
    data = directory / "data"
    manifest = directory / "manifest.json"
    if any(p.is_symlink() for p in (directory, data, manifest)) or not data.is_file():
        raise ValueError("unsafe or incomplete archive")
    meta = json.loads(manifest.read_text())
    if (
        meta["format"] != 1
        or meta["kind"] not in ("postgres", "qdrant")
        or not isinstance(meta["created"], int)
        or not meta["bytes"]
        or data.stat().st_size != meta["bytes"]
        or checksum(data) != meta["sha256"]
    ):
        raise ValueError("archive integrity failure")
    return meta


def expired(root, keep, days):
    """Report only. Protect the newest verified copies of each kind and all recent copies."""
    if keep < 1 or days < 1:
        raise ValueError("positive retention limits required")
    good = []
    for folder in root.iterdir():
        try:
            meta = checked(folder)
            good.append((meta["created"], folder, meta["kind"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    counts = Counter()
    candidates = []
    for created, folder, kind in sorted(good, reverse=True):
        counts[kind] += 1
        if counts[kind] > keep and created < time.time() - 86400 * days:
            candidates.append(folder)
    return candidates


def qclient(url):
    if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):[0-9]{1,5}", url):
        raise ValueError("explicit loopback URL required")
    key = os.getenv("QDRANT_API_KEY")
    return httpx.Client(
        base_url=url, headers={"api-key": key} if key else {}, trust_env=False, timeout=180
    )


def result(response):
    return response.raise_for_status().json()["result"]


def points(client, name):
    offset = None
    while True:
        page = result(
            client.post(
                f"/collections/{name}/points/scroll",
                json={"with_payload": True, "with_vector": True, "limit": 32, "offset": offset},
            )
        )
        yield from page["points"]
        offset = page["next_page_offset"]
        if offset is None:
            break


def audit(client, name):
    """Bound vector memory to one page. Only known, unreachable chunk IDs can be pruned."""
    config = result(client.get(f"/collections/{name}"))["config"]["params"]["vectors"]
    if config["distance"] != "Cosine" or not config["size"]:
        raise ValueError("unexpected vector configuration")
    manifests = {}
    chunks = []
    live = hashlib.sha256()
    digest = hashlib.sha256()
    for point in points(client, name):
        p = point["payload"]
        key = (p["tenant_id"], p["owner_id"], p["doc_id"])
        mid = point_id("manifest:" + ":".join(key))
        pid = point["id"]
        if len(point["vector"]) != config["size"] or not all(key):
            raise ValueError("incomplete point")
        if p["kind"] == "manifest" and pid == mid and p["chunks"] > 0:
            manifests[key] = (p["active"], p["chunks"])
        elif (
            p["kind"] == "chunk"
            and p["text"]
            and p["page"] > 0
            and re.fullmatch("[a-f0-9]{32}", p["version"])
            and pid == point_id(f"{mid}:{p['version']}:{p['chunk_id']}")
        ):
            fingerprint = hashlib.sha256(json.dumps(point, sort_keys=True).encode()).digest()
            chunks.append((key, p["version"], pid, fingerprint))
        else:
            raise ValueError("unknown or pending point, quiesce writers first")
        digest.update(json.dumps(point, sort_keys=True, allow_nan=False).encode())
    counts = Counter()
    orphans = []
    for key, version, pid, fingerprint in chunks:
        if key in manifests and manifests[key][0] == version:
            counts[key] += 1
            live.update(fingerprint)
        else:
            orphans.append(pid)
    if any(counts[k] != v[1] for k, v in manifests.items()) or (chunks and not manifests):
        raise ValueError("missing active data")
    return dict(
        sha256=digest.hexdigest(),
        live_sha256=live.hexdigest(),
        documents=len(manifests),
        chunks=len(chunks),
        orphans=len(orphans),
        size=config["size"],
    ), orphans


def snapshot(client, name, path):
    base = f"/collections/{name}/snapshots"
    before, _ = audit(client, name)
    info = result(client.post(base))
    with client.stream("GET", base + "/" + info["name"]) as response:
        response.raise_for_status()
        with path.open("xb") as f:
            for block in response.iter_bytes():
                f.write(block)
    if info["size"] != path.stat().st_size or before != audit(client, name)[0]:
        raise ValueError("incomplete snapshot or concurrent change")
    return before


def restore_snapshot(client, target, path, expected, compact):
    if client.get(f"/collections/{target}").status_code != 404:
        raise ValueError("target must be new")
    with path.open("rb") as stream:
        ok = result(
            client.post(
                f"/collections/{target}/snapshots/upload",
                params={"priority": "snapshot", "wait": "true"},
                files={"snapshot": ("data.snapshot", stream)},
            )
        )
    actual, ids = audit(client, target)
    if not ok or actual != expected:
        raise ValueError("restored data mismatch")
    if not compact or not ids:
        return
    # This collection was created here. Never send a delete to the source collection.
    for start in range(0, len(ids), 128):
        status = result(
            client.post(
                f"/collections/{target}/points/delete",
                params={"wait": "true"},
                json={"points": ids[start : start + 128]},
            )
        )
        if status["status"] != "completed":
            raise ValueError("incomplete cleanup")
    after, left = audit(client, target)
    if (
        left
        or after["live_sha256"] != expected["live_sha256"]
        or after["documents"] != expected["documents"]
        or after["chunks"] != expected["chunks"] - len(ids)
    ):
        raise ValueError("compaction verification failed")


def pg(command, *args, input_text=None):
    return subprocess.run(
        [command, "-w", *args],
        check=True,
        timeout=600,
        capture_output=True,
        text=True,
        input=input_text,
    ).stdout.strip()


def sql(db, statement):
    return pg("psql", "-XAtq", "-v", "ON_ERROR_STOP=1", "-d", db, input_text=statement + "\n")


def pg_integrity(db):
    # Hash deterministic row sets in SQL, returning only per-table counts and digests.
    # Intended for small gateway databases with writes stopped.
    records = sql(
        db,
        r"""
SET TIME ZONE 'UTC';
SELECT format('SELECT %L,count(*),sha256(string_agg(h,empty_bytes ORDER BY h)) FROM
 (SELECT sha256(convert_to(row_to_json(t)::text,''UTF8'')) h, ''''::bytea empty_bytes
 FROM %I.%I t) s',
 schemaname||'.'||tablename,schemaname,tablename)
 FROM pg_tables WHERE schemaname NOT IN ('pg_catalog','information_schema')
 AND schemaname NOT LIKE 'pg_%' ORDER BY schemaname,tablename
\gexec
SELECT schemaname,sequencename,last_value FROM pg_sequences
 WHERE schemaname NOT LIKE 'pg_%' ORDER BY 1,2;
""",
    )
    if not records:
        raise ValueError("no application tables")
    return {"sha256": hashlib.sha256(records.encode()).hexdigest()}


def postgres(action, path, target, meta):
    if not os.getenv("PGHOST"):
        raise ValueError("set explicit PGHOST")
    db = "litellm"
    version = sql("postgres", "SHOW server_version_num")
    if action == "backup":
        before = pg_integrity(db)
        pg("pg_dump", "-Fc", "--no-acl", "--no-owner", "-f", str(path), "-d", db)
        pg("pg_restore", "-l", str(path))
        if pg_integrity(db) != before:
            raise ValueError("database changed")
        return seal(path.parent, "postgres", before, version)
    if int(version) // 10000 != int(meta["version"]) // 10000:
        raise ValueError("use matching server major")
    sql("postgres", f"CREATE DATABASE {target} TEMPLATE template0")
    pg("pg_restore", "--single-transaction", "--no-acl", "--no-owner", "-d", target, str(path))
    if pg_integrity(target) != meta["integrity"]:
        raise ValueError("restored data mismatch")


def execute(args):
    directory = args.path
    if args.action == "retention":
        if args.apply:
            raise ValueError("retention is report only")
        for path in expired(directory, args.keep, args.days):
            print("expired candidate", path)
        return
    meta = checked(directory) if args.action != "backup" else None
    if meta and meta["kind"] != args.kind:
        raise ValueError("wrong archive type")
    if args.compact and (args.kind != "qdrant" or args.action != "restore"):
        raise ValueError("compaction only during Qdrant restore")
    if args.action == "verify" or not args.apply:
        print("read only", args.action, args.kind, meta and meta["integrity"].get("orphans"))
        return
    if not meta:
        directory.mkdir(mode=0o700)
    path = directory / "data"
    target = "recovery_" + uuid.uuid4().hex
    if args.kind == "postgres":
        postgres(args.action, path, target, meta)
    else:
        with qclient(args.url) as client:
            version = client.get("/").raise_for_status().json()["version"]
            if meta:
                if meta["version"] != version:
                    raise ValueError("use matching Qdrant version")
                restore_snapshot(client, target, path, meta["integrity"], args.compact)
            else:
                if not re.fullmatch("[a-zA-Z0-9_-]+", args.collection):
                    raise ValueError("invalid name")
                integrity = snapshot(client, args.collection, path)
                seal(directory, args.kind, integrity, version)
    if meta:
        print("verified new target", target)
        return target
    print("archive created", checked(directory)["bytes"], "bytes")


def record_result(args, success):
    if not args.metrics_dir or not args.apply or args.action not in ("backup", "restore"):
        return
    event = "success" if success else "failure"
    metric = f"platform_recovery_last_{event}_timestamp_seconds"
    filename = f"platform-{args.kind}-{args.action}-{event}.prom"
    path = args.metrics_dir / filename
    registry = CollectorRegistry()
    Gauge(
        metric, "Last recovery operation by outcome.", ["backend", "operation"], registry=registry
    ).labels(args.kind, args.action).set_to_current_time()
    try:
        if path.is_symlink() or (
            path.exists() and not path.read_bytes().startswith(f"# HELP {metric} ".encode())
        ):
            raise ValueError("unmanaged metrics path")
        write_to_textfile(str(path), registry)
    except (OSError, ValueError):
        print("Could not publish recovery metric", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["backup", "restore", "verify", "retention"])
    parser.add_argument("kind", choices=["qdrant", "postgres", "all"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--url", default="")
    parser.add_argument("--collection", default="rag_private_v1")
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument(
        "--metrics-dir", type=Path, help="optional node exporter textfile directory"
    )
    parser.add_argument("--compact", action="store_true")
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--apply", action="store_true")
    opt.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (args.action == "retention") != (args.kind == "all"):
        parser.error("use retention all, or specify a backend for other actions")
    try:
        outcome = execute(args)
    except Exception:
        record_result(args, False)
        raise
    record_result(args, True)
    return outcome


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Exception as exc:
        sys.exit(f"Recovery stopped ({type(exc).__name__}). Inspect isolated target before retry.")
