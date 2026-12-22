# Private LLM Platform

A self-hosted LLM platform for companies that cannot send their data to external APIs:
model serving, retrieval-augmented generation (RAG) with citations, and fine-tuning on
sector data (real estate), deployed on Kubernetes with GitOps, monitoring, and a gateway
with per-team keys, rate limits, and budgets.

Everything runs on an **8 GB MacBook** (Ollama + k3d). GPU work (vLLM benchmarks, QLoRA
training) ran on **free Kaggle T4s: total GPU spend $0**. The module folders contain experiment results and operational notes.

**Demo:** [the platform in seven screens](DEMO.md): GitOps, a cited RAG answer, fine-tuned
extraction, gateway limits, Grafana under load, and the network policies.

## Web console

[Start the console locally](06-web-console/README.md#local-startup) to manage private PDFs,
ask questions, check source passages and explore historical vLLM, RAG and QLoRA results.
The console uses FastAPI, Jinja and native JavaScript.

These screenshots come from the Chromium integration test. It uses a disposable
library, deterministic vectors and a [recorded answer](03-rag-service/results/answers_hybrid-region-k4.json)
to question q02. The Ollama service is deliberately unavailable in this fixture.
The dashboard plots repository artifacts. The displayed retrieval time belongs
to the isolated test. No human labels or live generation are implied.

![Console overview with service readiness and historical throughput](docs/console/overview.jpg)

| Document manager | Citation viewer |
|---|---|
| [![Indexed PDF and upload form](docs/console/documents.jpg)](docs/console/documents.jpg) | [![Recorded answer, grounding warning and owner-checked evidence](docs/console/citations.jpg)](docs/console/citations.jpg) |

[Mobile layout at 390 px](docs/console/mobile.jpg) · [Run the browser test without a model](06-web-console/README.md#test-without-a-model)

## Engineering evidence

- [Local validation record](docs/local-validation.md) with isolated recovery and retrieval measurements
- [Storage recovery runbook](05-platform/RECOVERY.md) for Qdrant and PostgreSQL
- [Benchmark manifests and regression checks](02-vllm-benchmark/README.md#reproduction-and-regression-checks)
- [Monitoring and dashboards](05-platform/README.md#day-4-monitoring)
- [Manual review protocol](03-rag-service/data/review/README.md) with 70 unlabelled cases
- [Web console architecture](docs/web-console.md) and [local startup](06-web-console/README.md#local-startup)

## Architecture

```mermaid
flowchart LR
    subgraph company["Company boundary: no data leaves"]
        direction LR
        user(["Teams / apps<br/>virtual key sk-..."])
        subgraph k8s["Kubernetes (k3d)"]
            gw["LiteLLM gateway<br/>keys · RPM/TPM · budgets · spend log"]
            pg[("Postgres<br/>keys, spend")]
            rag["rag-service<br/>FastAPI: upload, hybrid search, cited answers"]
            api["ollama-api<br/>FastAPI: chat, streaming, API keys"]
            qd[("Qdrant<br/>vectors, PVC")]
            mon["Prometheus · Grafana · Alertmanager"]
            argo["Argo CD<br/>syncs everything from git"]
        end
        ollama["Ollama on the host (Metal)<br/>llama3.2:3b · nomic-embed-text"]
        vllm["vLLM on a GPU node<br/>base + real-estate LoRA adapter"]
    end
    git[("GitHub<br/>code, chart, apps")] -->|poll 60 s| argo
    ci["GitHub Actions<br/>tests → multi-arch images"] --> ghcr[("GHCR")]
    browser[Browser] --> console[Optional web console]
    console --> rag & api
    user --> gw
    user --> rag
    rag -->|LLM + embeddings| gw
    rag --> qd
    gw --> pg
    gw --> ollama
    gw -.GPU day.-> vllm
    api --> ollama
    mon -.scrape.-> gw & rag & api
```

The model never leaves the company network: Ollama or vLLM serve open-weight models
(Llama 3.2, Qwen 2.5), embeddings are computed locally, and vectors stay in Qdrant.

## Results

| Phase | Folder | What was built | Key result |
|---|---|---|---|
| 1 | [`01-ollama-api`](01-ollama-api/) | FastAPI over Ollama: streaming, OpenAI-compatible endpoint, API keys, Prometheus metrics, load test | Parallel slots 1 → 4: TTFT p50 at 4 users **15.7 s → 0.22 s**, throughput **2.1×** |
| 2 | [`02-vllm-benchmark`](02-vllm-benchmark/) | vLLM on a T4: FP16 vs AWQ vs GPTQ, throughput/latency at 1-64 users + GSM8K quality | AWQ: **3.8×** faster decode at 1 user, **535 tok/s** at 64 users, quality within 0.5 pt of FP16 |
| 3 | [`03-rag-service`](03-rag-service/) | RAG over 27 public tenancy/real-estate documents (4 jurisdictions): hybrid BM25 + dense, region filter, [claim and citation checks](03-rag-service/README.md#citation-checks-and-review), 54 pipeline questions and 60 synthetic grounding development cases | hit@5 **0.90 → 1.00**, correct answers **87.5% → 93.8%** at the service's k=4 (95.8% with k=8), Claude review (AI) |
| 4 | [`04-fine-tuning`](04-fine-tuning/) | Listing → JSON extraction (UCI dataset, 3,000 train): baselines, QLoRA on a T4, eval, merge for Ollama | Hallucination **45% → 24% → 1.4%** (zero-shot → 5 retrieved examples → QLoRA); F1 **0.67 → 0.79 → 0.975**; 94 min on a free T4, 4.4 GB |
| 5 | [`05-platform`](05-platform/) | Production images, Helm, Argo CD app-of-apps, CI to GHCR, kube-prometheus-stack, alerts, LiteLLM gateway | git → cluster 142 s, self-heal 2 s, TTFT alert fired under load; gateway 401/403/429/422 and `e2e.sh` 8/8 with RAG through the gateway |
| 6 | [`06-web-console`](06-web-console/) | Private document management, citation inspection, operational health and experiment explorer | Desktop and mobile Chromium checks with two tenant bindings |

### Highlights

- **Batching is the whole story of LLM serving.** Decode is memory-bandwidth bound, so one
  request at a time wastes the GPU: on the laptop a single Ollama slot kept throughput flat
  at ~24 tok/s while TTFT grew with the queue (0.16 s → 7.8 s at 4 users, through
  Kubernetes). vLLM's continuous batching on a T4 went from 70 tok/s (1 user) to 535 tok/s
  (64 users).
- **INT4 helps most where you'd expect least.** AWQ's big win is at low load (smaller
  weights to read per token). At high load the gap shrinks to 1.09×, but the freed memory
  became 63% more KV cache: **71 vs 44** concurrent 4k-token requests fit.
- **In RAG, retrieval is the first thing to fix.** The main failure was the wrong
  jurisdiction (an NSW question answered from a Victoria guide): a region filter plus BM25
  fixed it. The local 3B judge scored 58–77% and Claude scored 88–96%. Both are AI
  assessments. Independent human review is pending.
- **Examples beat instructions; fine-tuning beats examples.** Showing 1-5 similar labelled
  listings halved hallucinations and then plateaued (`pets_allowed` stuck at F1 0.31).
  QLoRA on 3,000 listings (0.76% of the weights trained) brought hallucinations to 1.4% and
  `pets_allowed` to 0.98 with the short zero-shot prompt. The remaining errors are mostly
  label noise: the model found cities the labels missed.

## Run it

For the RAG service, configure [private document keys](03-rag-service/README.md#private-documents).
Before using the cluster quickstart with this change, follow the
[RAG image promotion and migration notes](05-platform/README.md#private-rag-release).

```bash
# laptop: macOS, 8 GB RAM, Homebrew, Ollama with llama3.2:3b + nomic-embed-text
brew install colima docker k3d kubectl helm gh
bash 05-platform/scripts/up.sh      # cluster → images → secrets → Argo CD → everything synced
bash 05-platform/scripts/e2e.sh     # gateway key → upload a document → cited answer → metrics
```

Each phase can also run alone; see its README.

## Design decisions & trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Ollama on the host, pods call it via a selector-less Service | Docker on macOS has no GPU; the Service name stays the same when vLLM replaces it | Laptop-only wiring (EndpointSlice to the VM's host IP) |
| LiteLLM for team and RAG calls. Ollama API calls the host directly | Keys, limits, budgets and spend in one place; backends swappable by config | An extra hop that must stay up (run 2+ replicas in production) |
| Hybrid retrieval + region filter, not a bigger model | The failure was retrieval (wrong jurisdiction), not generation | BM25 index kept in memory, rebuilt on start |
| QLoRA on a free T4 | 2.7 GB for weights + grads + optimizer vs 51 GB for full fine-tuning | T4 has no bf16: fp16 needed fixes in TRL (documented) |
| Argo CD owns every app; scripts only bootstrap | One owner per object: no drift, every change is a commit | Secrets are created out-of-band (next step: External Secrets / Sealed Secrets) |
| Trimmed monitoring, no log stack | 8 GB RAM and a small SSD (the disk ran full once, see 05) | Logs are read with `kubectl logs`; Loki is the next step |

## Cost

| Item | Spend |
|---|---|
| GPU (Kaggle T4, vLLM benchmark ~1 h + QLoRA training + evals 2 h 25 min) | $0 |
| Everything else (laptop, GitHub, GHCR) | $0 |

The plan's budget was 50-70 USD of rented GPUs; free GPUs covered every run.

## Repository

```
01-ollama-api/       FastAPI service over Ollama, load test
02-vllm-benchmark/   vLLM quantization benchmark (Kaggle T4)
03-rag-service/      RAG service, corpus list, eval set and results
04-fine-tuning/      dataset prep, baselines, QLoRA training, eval, merge for Ollama
05-platform/         Helm chart, Argo CD apps, gateway, monitoring, scripts
06-web-console/      FastAPI console, static interface and browser tests
PLAN.md              6-week plan with checkboxes · NOTES.md: daily learning log
```

**Stack:** Python 3.12 · FastAPI · httpx · Ollama · vLLM · Qdrant · TRL + PEFT ·
Docker · k3d · Helm · Argo CD · GitHub Actions · Prometheus · Grafana · LiteLLM · Postgres
