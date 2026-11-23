# Private LLM Platform

A self-hosted LLM platform on Kubernetes for companies that cannot send data to external
APIs: model serving, retrieval-augmented generation (RAG), and fine-tuning on
sector-specific data (real estate).

Runs locally on an 8 GB laptop (Ollama + k3d); GPU-heavy work (vLLM benchmarks,
QLoRA training) runs on rented RunPod GPUs.

## Roadmap

| Phase | Folder | What | Status |
|---|---|---|---|
| 1 | [`01-ollama-api`](01-ollama-api/) | FastAPI service over a local model (Ollama), streaming, metrics | ⬜ |
| 2 | [`02-vllm-benchmark`](02-vllm-benchmark/) | vLLM on GPU, FP16 vs AWQ vs GPTQ benchmarks | ⬜ |
| 3 | [`03-rag-service`](03-rag-service/) | RAG with Qdrant, cited answers, evaluation | ⬜ |
| 4 | [`04-fine-tuning`](04-fine-tuning/) | QLoRA on a real-estate task, eval vs base & RAG, adapter serving | ⬜ |
| 5 | [`05-platform`](05-platform/) | k3d, Helm, ArgoCD, Prometheus/Grafana, LiteLLM auth & rate limits | ⬜ |
| 6 | — | Integration, architecture diagram, demo video | ⬜ |

Detailed day-by-day plan: [`PLAN.md`](PLAN.md).

## Tech stack

Python · FastAPI · Ollama · vLLM · Qdrant · Unsloth / TRL + PEFT · Docker · k3d ·
Helm · ArgoCD · Prometheus · Grafana · LiteLLM
