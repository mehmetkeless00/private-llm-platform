# Recovery runbook

Run from `03-rag-service` with the existing environment activated. This is an operator
tool for a single Qdrant server and the LiteLLM PostgreSQL **database**. In-process
Qdrant storage, model weights, cluster secrets and raw PDFs are outside its scope.
Keep raw inputs and identity bindings separately protected. A collection contains all
tenants. The dump includes gateway keys and logs. Keep archives outside Git, on an
encrypted, access-controlled volume. A checksum detects corruption, not malicious
replacement. Restore only trusted archives from custody you can verify.

## Before starting

1. Record versions, active collection and DB, model/embedding identifiers and
   the last successful restore drill. Stop writers and drain delayed operations for
   the whole backup window. There is no distributed transaction across backends.
2. Use dedicated, authenticated local tunnels bound to loopback. Never expose the
   data services publicly. Explicitly set QDRANT_API_KEY if needed. Set PGHOST,
   PGPORT, PGUSER and a private PGPASSFILE for the intended server. Check the
   endpoint and role before each operation. Use PostgreSQL tools matching the
   server major (17 on the chart) and the exact Qdrant version on restore.
3. Check space for a server snapshot, archive and second full copy including WAL,
   indexes and temporary files. On a low-disk laptop use disposable fixtures only.
   Specify a private existing parent in VAULT and a new unique RUN name.
   Use separate vaults per environment and backup series.

## Backup and verification

The default is a read-only plan. Only `--apply` creates archives or new targets.
The source here is the private collection and the database named litellm.
For a previously recovered collection pass its exact name via `--collection`.

```bash
umask 077
python scripts/recovery.py backup qdrant "$VAULT/$RUN-q" --url "$Q_SOURCE" --dry-run
python scripts/recovery.py backup qdrant "$VAULT/$RUN-q" --url "$Q_SOURCE" --apply
python scripts/recovery.py backup postgres "$VAULT/$RUN-p" --apply
python scripts/recovery.py verify qdrant "$VAULT/$RUN-q"
python scripts/recovery.py verify postgres "$VAULT/$RUN-p"
python scripts/recovery.py retention all "$VAULT" --keep 3 --days 14
```

Archive creation requires a fresh directory. An interrupted backup may leave a
partial directory. Never reuse it. Verify checks the manifest, size and SHA-256.
Run a restore drill before trusting a backup. Keep at least three verified copies
per backend and all copies from the last 14 days. Retention only **lists** older
candidates. It excludes corrupt copies from the count. It never removes files.
Record approval and a tested off-host copy before considering manual retirement.
Server snapshots also consume space and remain under separate operator control.
Suggested schedule is daily and before migration, with a weekly isolated drill.
No automated schedule, RPO or RTO guarantee is installed.

## Restore, compact and cut over

Switch PG settings to a separate isolated test server first. Verify permissions to
create databases. The target Qdrant must have no writers and enough free capacity.
No existing name is accepted as a restore destination.

```bash
python scripts/recovery.py restore qdrant "$VAULT/$RUN-q" --url "$Q_TARGET" --compact --dry-run
python scripts/recovery.py restore qdrant "$VAULT/$RUN-q" --url "$Q_TARGET" --compact --apply
python scripts/recovery.py restore postgres "$VAULT/$RUN-p" --apply
```

- Record the generated recovery names. Qdrant verifies ordered IDs, payloads,
  vectors, dimension, cosine distance, ownership and active chunk counts. Optional
  GC checks the complete copy before removing only unreachable chunk IDs in that
  **new copy**, then rechecks active data digests. A pending publication or unknown
  schema stops the operation. Never use a broad deletion filter. No space is
  reclaimed on the source. Keep it for rollback.
- PostgreSQL uses a custom dump and a single restore transaction. It compares
  counts and sorted row digests for application tables plus sequence values.
  Sorting hashes has a memory cost on large tables. Test schema migrations,
  grants, extension availability and gateway authentication separately. Owners,
  ACLs, cluster roles and continuous WAL recovery are outside this tool.
- With model calls stubbed or a test backend, verify listing, search, citations
  and cross-owner denial on the recovered collection. Confirm the application
  credentials map to the same owners. Check a disposable gateway against the
  recovered DB without sending real prompts or using production keys.
- Only after approval, coordinate a maintenance window and point RAG at the
  restored server via QDRANT_URL and RAG_COLLECTION (Helm apps.rag-service.env).
  Configure the gateway DB connection through its secret. Repeat readiness and
  ownership checks before allowing writes. This CLI never changes routing.
  If verification fails, leave traffic on the original. For rollback after cutover
  pause writes, reconcile changes since the backup, revert endpoints and verify.
  A failed restore can leave a partial new target. Quarantine it for inspection.

## Isolated automated drill

Use an existing Qdrant image and local PostgreSQL utilities as a non-root user.

```bash
TEST_LOCAL_POSTGRES=1 python -m pytest -q tests/test_recovery.py --qdrant-docker colima
```

The test owns an ephemeral Docker network, container and new anonymous volume.
PostgreSQL runs in a unique temporary directory with TCP disabled and its own
Unix socket. Only test-owned resources are disposed of on exit.

## Metrics

For opted-in runs add `--metrics-dir /path/to/textfile-collector` to an applied
backup or restore. Use an existing, dedicated node exporter textfile directory
on the same host. Configure its collector to read that directory and ensure the
exporter can read the private files (for example via the same service account).
Each backend, operation and outcome has a fixed collector file updated atomically.
No archive paths, credentials or document labels are exported. Verify the exporter
target is scraped and check `platform_recovery_last_success_timestamp_seconds`
and `platform_recovery_last_failure_timestamp_seconds`. A recent failure remains
visible even after a successful retry. Dry runs and validation-only commands do
not emit events. A crash before recording or an unavailable exporter can leave
stale or missing data. The chart does not mount a laptop directory into the
cluster. Without this optional collector the recovery panels have no data.
