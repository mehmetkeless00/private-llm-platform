# CLAUDE.md

Guidance for Claude Code sessions in this repository.

## Project

A private, self-hosted LLM platform on Kubernetes that a company could run without
sending data to external APIs: model serving, RAG, and fine-tuning on sector-specific
data (primary sector: real estate).

The source of truth for scope and progress is `PLAN.md`. The daily learning log is `NOTES.md`.

## Repository layout

```
01-ollama-api/       FastAPI service calling a local model via Ollama
02-vllm-benchmark/   vLLM on a rented GPU, quantization benchmarks (FP16 vs AWQ vs GPTQ)
03-rag-service/      RAG with Qdrant, document upload, cited answers, evaluation
04-fine-tuning/      LoRA/QLoRA on a sector dataset, evaluation, serving the adapter with vLLM
05-platform/         Docker, k3d, Helm, ArgoCD, Prometheus/Grafana, auth, LiteLLM
PLAN.md              6-week plan with checkboxes
NOTES.md             daily learning log
```

## Working rules

- Code, comments, commit messages and docs are in **English**.
- Keep `PLAN.md` checkboxes in sync with the work that is done.

## Hardware and cost constraints

- Local machine: **MacBook Pro, 8 GB RAM**. Everything must run within that, except
  vLLM and training, which run on **rented RunPod GPUs**.
  - Local model: Ollama with `llama3.2:3b` (runs on the host, uses Metal).
  - Inside Docker/k3d on macOS there is no GPU access, so containers call Ollama on
    the host (`host.docker.internal` / `host.k3d.internal`) instead of running models.
  - Prefer small footprints: limit Docker VM memory, single-node k3d, trimmed
    monitoring stack, no EFK (too heavy for 8 GB).
- **GPU budget: ~50-70 USD total.** GPU work is grouped into a few planned GPU days.
  - Before any GPU session: scripts must be tested locally first (against Ollama's
    OpenAI-compatible API or a tiny CPU model), so paid time is only for real runs.
  - Always remind the owner to **stop/terminate the pod** and copy results off it.
  - Track spend in `NOTES.md`.

## Tech choices (defaults; can change with a reason recorded in NOTES.md)

- Python 3.12, FastAPI, httpx, pydantic, pytest.
- Serving: Ollama (local), vLLM (GPU, OpenAI-compatible server).
- RAG: Qdrant, local embeddings (Ollama embedding model or sentence-transformers).
- Fine-tuning: Unsloth or TRL + PEFT, QLoRA; adapter served with vLLM `--enable-lora`.
- Platform: Docker (Colima), k3d, Helm, ArgoCD, Prometheus + Grafana, LiteLLM gateway.

## Conventions

- Each phase folder has its own `README.md` with: what it does, how to run it, and
  results (numbers, tables, plots) where relevant.
- No secrets in git (`.env` files are ignored; provide `.env.example`).
- Measured results beat claims: every benchmark/eval writes its raw output to a file
  in the phase folder (e.g. `results/*.csv` or `*.json`).
