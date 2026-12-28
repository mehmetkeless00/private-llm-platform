# Private LLM Platform

A self-hosted platform for answering questions about private documents and
extracting structured data from real estate listings. It combines model serving,
owner-scoped retrieval, citation checks, reproducible experiments and operational
recovery in a single repository.

[Run the console](06-web-console/README.md#local-startup) · [Architecture](docs/web-console.md) · [Recovery drill](05-platform/RECOVERY.md) · [Interview notes](docs/interview.md)

![Operator overview with service readiness, model availability and historical throughput](docs/console/overview.jpg)

The screenshots show a **local Chromium test** with a temporary PDF, in-memory
Qdrant and a [recorded model answer](03-rag-service/results/answers_hybrid-region-k4.json)
for question `q02`. The demo deliberately keeps Ollama offline. Its retrieval
timing measures the test path with deterministic vectors.

| Document management | Citation inspection |
|---|---|
| [![PDF upload and versioned library](docs/console/documents.jpg)](docs/console/documents.jpg) | [![An answer flagged for review and the source passage](docs/console/citations.jpg)](docs/console/citations.jpg) |

[Mobile view](docs/console/mobile.jpg) · [Earlier Kubernetes walkthrough](DEMO.md)

## Architecture

```mermaid
flowchart LR
    Browser --> Web[FastAPI console]
    Web -->|per-user key| RAG[RAG API]
    Web -->|model catalog| API[Ollama API]
    Web --> Reports[Reviewed experiment summaries]
    RAG --> Q[(Qdrant)]
    RAG -->|local| Ollama
    RAG -->|cluster| Gateway[LiteLLM]
    API --> Ollama
    Gateway --> Ollama
    Gateway --> PG[(PostgreSQL)]
    Prometheus -->|scrape| API
    Prometheus -->|scrape| RAG
    Grafana --> Prometheus
    Argo[Argo CD] --> Chart[Helm applications]
```

| Component | Engineering focus |
|---|---|
| [Ollama API](01-ollama-api/) | FastAPI, OpenAI-compatible endpoints, token streaming, latency instrumentation |
| [vLLM](02-vllm-benchmark/) | Matched-workload comparisons across FP16, AWQ and GPTQ, run manifests and regression checks |
| [RAG](03-rag-service/) | Page-aware chunking, dense retrieval, BM25, reciprocal rank fusion and claim-level checks |
| [Fine-tuning](04-fine-tuning/) | QLoRA adapters, structured extraction, field-level scoring and hallucination analysis |
| [Operations](05-platform/) | Docker, Kubernetes, Helm, Argo CD, LiteLLM, Prometheus and Grafana |
| [Console](06-web-console/) | Jinja, native JavaScript and SVG, six responsive views, separate member and operator permissions |

## Quick start

For a **model-free browser demo**, use Python 3.12, Node 22 and a local Chrome or
Chromium executable. From the repository root, follow the [test environment setup](06-web-console/README.md#test-without-a-model)
for the RAG and console dependencies. Set `CHROME` to the executable path. Then run

```sh
cd 06-web-console
PYTHON=../03-rag-service/.venv/bin/python JINJA_SITE="$PWD/.venv/lib/python3.12/site-packages" node tests/browser.mjs
```

The test starts its own loopback server, checks two tenants, uploads and replaces
a PDF, replays an answer, opens the evidence and deletes the test document. It
exits automatically. It does not require Docker or a GPU.

For **interactive use**, follow the [three-terminal setup](06-web-console/README.md#local-startup)
to start the current RAG service, optionally connect the Ollama API and provision
a private console account. With the APIs running and that account file in place,
start the single console worker from `06-web-console`

```sh
export CONSOLE_ACCOUNTS="$HOME/.config/private-llm/accounts.json"
.venv/bin/uvicorn console.main:create_app --factory --host 127.0.0.1 --port 8088 --no-access-log --no-proxy-headers
```

Open `http://127.0.0.1:8088`. Upload a text PDF, select it in **RAG Playground**,
ask a specific question and open a numbered reference. The RAG endpoint returns
one complete response. Live inference requires locally available models.

## Evidence and limitations

These are **historical experiments**. Workloads and hardware differ between rows.

| Experiment | Result | Interpretation |
|---|---|---|
| [Ollama load test](01-ollama-api/results/load_test.csv) | At concurrency 4, median time to first token fell from 15.724 s to 0.218 s with four parallel slots instead of one | Eight requests per setting. Other runs include failures. |
| [vLLM on a T4](02-vllm-benchmark/results/summary.csv) | At concurrency 64, AWQ delivered 534.8 output tokens/s and FP16 delivered 489.6 | AWQ p95 time to first token was higher, 8.21 s versus 7.69 s. Legacy revisions were unpinned. |
| [Retrieval](03-rag-service/results/retrieval.csv) | Hit@5 rose from 89.6% for dense search to 100% for hybrid search with region filtering | 48 answerable questions across 27 documents. A retrieved passage does not guarantee a correct answer. |
| [QLoRA extraction](04-fine-tuning/results/summary.csv) | The rank-16 adapter reached 0.975 micro F1 and a 1.4% hallucination rate | 200 test examples. These metrics concern structured listing extraction. |

**Synthetic development evaluation.** The [grounding detector](03-rag-service/results/grounding_phase2_2.json)
scored 0.930 F1 for flagging answers that need review on 60 AI-labelled cases.
Five false alarms and zero misses were recorded. Only 34 of 70 citation links
passed the heuristic support check. The detector score and link precision answer
different questions. The [70 independent cases](03-rag-service/data/review/README.md)
remain unlabelled, so no result here was checked by a person.

**Release validation.** [Local evidence](docs/release-validation.md) separates
the disposable storage drill, browser replay and offline regression checks from
live model performance.

## Security and recovery

- The browser receives an opaque HttpOnly session. Service keys stay on the
  server. Requests use same-origin checks and CSRF protection. RAG derives
  tenant and owner from a verified service key, including for evidence reads.
- A single writer stages chunks and publishes a versioned manifest. Conditional
  writes protect against stale edits. Superseded evidence becomes unavailable.
- [Recovery tooling](05-platform/RECOVERY.md) verifies archives, restores to
  fresh targets and can compact an isolated Qdrant copy. Retention is report-only.
- This is a portfolio implementation for a trusted local environment. Remote
  access requires TLS and identity integration. The console uses process-local
  sessions. Grounding remains heuristic. Review the [GitOps configuration](05-platform/argocd/apps/llm-platform.yaml)
  before merging chart changes because Argo CD tracks `main` automatically.

## Development

AI coding assistants, mainly Claude Code, were used during development. The measurements
come from the scripts and raw result files in this repository.
