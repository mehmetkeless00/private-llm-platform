# Local validation record

Source tested through `161ba44` on the Apple Silicon laptop, with 8 GB of RAM
and 2.1 GiB of disk available at both checks (rounded). The tests used no GPU,
model downloads, paid inference or running cluster. Results here describe one
local drill. They do not establish production recovery times or model accuracy.

| Suite | Passed | Scope |
|---|---:|---|
| Ollama API | 48 | HTTP, streaming, auth, metrics |
| Benchmark | 5 | Offline historical result parsing, synthetic regression injections, manifest and driver guards |
| RAG | 265 | Includes six opt-in tests. The in-memory run separately passed 259 and skipped six |
| Fine-tuning | 30 | Lightweight checks, no training |
| Total | 348 | Each test counted once |

## Storage evidence

- Qdrant 1.20.3 used a new local Docker container on loopback, one CPU and
  512 MiB. The small snapshot fixture produced an 84,480-byte archive. It
  contained two owners in different tenants with the same document ID, two
  active chunks, two manifests and one orphan. Verification compared the full
  restored point digest before compaction. The source retained five points and
  the new copy retained four. The active digest and each owner's text matched.
- PostgreSQL 14.12 used a private Unix socket, temporary data directory and
  16 MiB shared buffers. The 2,614-byte custom dump restored two fixture rows
  and the next sequence value was three. The source retained a third row inserted
  after the dump. This does not validate a full production LiteLLM schema or the
  chart's PostgreSQL 17 server.
- In separate failure cases Qdrant kill and pause led to 503 in 0.674 s and
  4.118 s respectively. The integration suite took 41.70 s including corpus replay.
  The recovery fixture sizes above do not represent the 27-document corpus.

## Retrieval evidence

Replaying 27 public documents into the disposable instance produced 1,290
chunks in 12.50 s. The tests use deterministic eight-dimensional embeddings,
mock inference and k=4. The cold request is excluded from 48 timed queries per mode.

| Mode | First (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|
| Dense | 16.28 | 15.05 | 18.18 |
| BM25 | 215.51 | 7.50 | 9.55 |
| Hybrid | 272.09 | 25.87 | 30.27 |

After ingestion the test process RSS was 151.4 MiB. After hybrid retrieval
Qdrant reported 93.32 MiB and the test process RSS was 65.6 MiB. These are
samples, not peaks. No new vLLM model or training results were produced.

## Reproduction and limits

With the existing environments, corpus, local PostgreSQL binaries, cached
Qdrant image and Helm dependency present, run from the repository root.

```bash
(cd 01-ollama-api && .venv/bin/pytest -q)
(cd 02-vllm-benchmark && .venv/bin/python -m unittest -v test_experiment)
(cd 03-rag-service && TEST_LOCAL_POSTGRES=1 .venv/bin/pytest -q -s --qdrant-docker colima --replay-corpus)
(cd 04-fine-tuning && .venv/bin/pytest -q)
helm lint --strict 05-platform/charts/llm-platform
03-rag-service/.venv/bin/python 05-platform/scripts/validate.py
```

Ruff lint, changed-file formatting, shell syntax, Compose validation, Helm
rendering, static dashboard and workflow checks passed. A broader format check
also identified pre-existing differences in `02-vllm-benchmark/report.py` and
`04-fine-tuning/gpu/KAGGLE.md`. These files were left untouched. The local environment
did not provide ShellCheck, kubeconform, promtool or cached service images.
The non-root image smoke checks and optional CI drill were added to workflows.
Remote CI, live scrapes, dashboard rendering, alert delivery, Argo sync and
production cutover were outside this run. The 70 review cases remain unlabelled.
