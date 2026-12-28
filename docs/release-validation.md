# Release candidate · local evidence

Validation on 22 December 2026 used an 8 GiB Apple Silicon laptop. The branch
was compared against main at `a5689a8`. The checks below ran locally.

| Area | Evidence |
|---|---|
| Ollama API | 50 tests, including ambiguous and malformed authorization headers |
| Benchmark tooling | 6 offline tests and a self-comparison of 12 historical variant/concurrency pairs |
| RAG | 263 tests in local mode plus 6 integration cases, all 269 passed with disposable services |
| Extraction | 30 tests without training |
| Console | 8 backend tests and a separate Chromium end-to-end scenario |

The [browser harness](../06-web-console/tests/browser.mjs) exercised six views at
1440 × 1200 and 390 × 844. It tested loading, empty, invalid file, upload,
replace, delete, cancellation, recorded answer, stale evidence and cross-tenant
denial. It also checked heading count, button labels, mobile menu focus and
Escape. These are targeted accessibility checks. No screen-reader certification
or cross-browser coverage is implied.

## Disposable services

The integration run used an existing ARM64 Qdrant image and a temporary
PostgreSQL instance. Both recovery drills verified restored data on new
targets. Public corpus replay processed 27 documents and 1,290 chunks in
12.28 seconds. The following query timings used deterministic embeddings,
48 questions per method and k=4.

| Retrieval | Median | p95 |
|---|---:|---:|
| Dense | 12.84 ms | 15.70 ms |
| BM25 | 7.74 ms | 9.33 ms |
| Hybrid | 22.36 ms | 27.29 ms |

The query timings exclude live model inference. Replaying the synthetic
[grounding evaluation](../03-rag-service/scripts/grounding_eval.py) reproduced
the stored warning confusion matrix. No human judgement was added.

## Boundaries

The local Python image base was unavailable and the laptop had about 1.8 GiB
free disk with substantial swap use. The release pass did not pull an image,
load a model, train an adapter, measure new GPU performance, run a browser
against live inference or deploy to Kubernetes. Helm rendering, Compose
configuration and [static contracts](../05-platform/scripts/validate.py) run
without a cluster. The [PR workflows](../.github/workflows/) report separate
hosted results. A successful PR is insufficient authorization to sync main.
