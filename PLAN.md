# PLAN — Private LLM Platform (6 weeks)

**Schedule:** 6 weeks × 6 days × 5 hours. Day 6 of every week is a **buffer day**.
**GPU days (RunPod):** 🟣 marked. Only 3 planned (W2D3, W4D4, optional W6D3).
**Rule:** every day ends with something runnable or measurable (✅ line).

## GPU budget

| Session | Day | GPU (suggested) | Est. hours | Est. cost* |
|---|---|---|---|---|
| vLLM + quantization benchmarks | W2D3 | 48 GB card (L40S / A6000) or 24 GB (RTX 4090) | 5-6 h | ~5-8 USD |
| QLoRA training + eval + adapter serving | W4D4 | 24 GB card (RTX 4090 / L4 / A5000) | 5-6 h | ~4-6 USD |
| Re-run / second training config (if needed) | W4D6 | same | 2-4 h | ~2-4 USD |
| Live demo recording with vLLM + LoRA (optional) | W6D3 | 24 GB card | 1-2 h | ~1-2 USD |
| **Planned total** | | | **~13-18 h** | **~15-25 USD** |
| **Actual** | W2D3, W4D4 | free Kaggle T4 (not RunPod) | ~4 h | **0 USD** |

\*Check current RunPod prices before each session; numbers are rough. The remaining
~30-45 USD is a safety margin for mistakes (a forgotten running pod is the #1 risk).

**GPU-day checklist (every time):** scripts tested locally → HF token ready → start pod →
run → copy results to laptop → **terminate pod** → log spend in `NOTES.md`.

## Sector & dataset decision

- **Primary: real estate.** Fine-tuning task = **listing description → structured JSON**
  (property type, rooms, area m²/sqft, price, location, features). Fine-tuning shines on
  format/structure tasks and is measurable (JSON validity, field-level accuracy/F1).
  Labels can come from the structured columns that public listing datasets (e.g. on
  Kaggle / Hugging Face) already have next to the free-text description — no expensive
  teacher model needed.
- **RAG corpus:** public real-estate documents (lease/sales contract templates, buyer
  guides, regulations) → question answering with citations.
- **Fallback if no good listing dataset is found on W4D1:** legal contract clause
  extraction (CUAD) or financial QA (FinQA). Both have well-known public benchmarks.
- **Comparison story:** base model vs base + RAG (retrieved few-shot examples) vs
  fine-tuned adapter, on the same held-out test set.

---

## Week 1 — LLM basics, Ollama, FastAPI (`01-ollama-api/`)

### Day 1 — How LLMs generate text
- [x] Concepts: tokens & tokenizers, context window, chat templates, sampling
      (temperature, top-p, top-k), stop tokens
- [x] Call Ollama's REST API with `curl` (`/api/generate`, `/api/chat`), read the timing fields
- [x] Python script that sends a prompt and prints tokens/s and time-to-first-token (TTFT)
- ✅ `scripts/measure.py` prints TTFT and tokens/s for `llama3.2:3b`

### Day 2 — Inference fundamentals & memory math
- [x] Concepts: prefill vs decode, KV cache, why decode is memory-bandwidth bound
- [x] Memory math: weights = params × bytes/param; KV cache size formula
- [x] Quantization intro: GGUF Q4_K_M vs Q8_0; pull `llama3.2:1b` and a Q8 variant of 3B
- [x] Benchmark the variants locally (TTFT, tokens/s, RAM) with Day 1 script
- ✅ `results/local_quant.csv` + a short table in `NOTES.md` with your memory-math predictions vs measured

### Day 3 — FastAPI service over Ollama
- [x] Project setup (`pyproject.toml`, venv), settings via env vars (ruff moved to Day 4)
- [x] `POST /chat` with pydantic request/response models, async `httpx` client
- [x] `GET /health` that also checks Ollama reachability
- ✅ `curl localhost:8000/chat` returns a model answer

### Day 4 — Streaming, errors, tests
- [x] Streaming responses (SSE) end-to-end
- [x] Timeouts, retries, mapping upstream errors to proper HTTP codes
- [x] pytest with a mocked Ollama (`respx`), structured JSON logging, ruff (lint + format)
- ✅ Streaming works in terminal; `pytest` green

### Day 5 — OpenAI-compatible API, metrics, load test  🏁 Milestone 1
- [x] `POST /v1/chat/completions` (OpenAI-compatible shape) so any OpenAI client works
- [x] Simple API-key auth (header check) as a first auth step
- [x] Prometheus `/metrics`: request count, latency histogram, TTFT, output tokens/s
- [x] Async load-test script (concurrency 1/2/4/8); observe `OLLAMA_NUM_PARALLEL` effect
- ✅ Load-test table (p50/p95 latency vs concurrency) in `01-ollama-api/README.md`
- [x] Milestone interview (3 questions)

### Day 6 — Buffer + GPU-day prep
- [x] Catch up on anything unfinished
- [x] Create RunPod + Hugging Face accounts and an HF access token (RunPod: MFA on, no credit yet)
- [x] Request access to `meta-llama/Llama-3.2-3B-Instruct` (and any other gated models) on
      Hugging Face **now** — approval can take time and W4 depends on it (granted 2026-12-02)
- [x] Weekly recap in `NOTES.md`

---

## Week 2 — vLLM & quantization (`02-vllm-benchmark/`)

### Day 1 — vLLM concepts + benchmark design
- [x] Concepts: PagedAttention, continuous batching, prefix caching, key flags
      (`--max-model-len`, `--gpu-memory-utilization`, `--max-num-seqs`, `--quantization`)
- [x] Quantization methods: FP16/BF16 vs AWQ vs GPTQ (INT4 weight-only), FP8; Marlin kernels
- [x] Pick a 7-8B instruct model that has official/trusted FP16, AWQ and GPTQ checkpoints
      (Qwen2.5-7B-Instruct, see `02-vllm-benchmark/BENCHMARK_PLAN.md`)
- [x] Write `BENCHMARK_PLAN.md`: metrics (TTFT, ITL/TPOT, output tok/s, req/s, p50/p95,
      GPU memory), concurrency levels (1, 8, 32, 64), input/output lengths, quality check
- ✅ Benchmark plan committed; model IDs verified on Hugging Face

### Day 2 — Make the GPU day boring (local dry run)
- [x] `run_all.sh`: for each variant → start vLLM → wait for health → run `bench.py` (own client; `vllm bench serve` optional cross-check)
      → run quality subset (`gsm8k_eval.py`, GSM8K 200 samples) → stop server
- [x] Results collector → `results/*.json` → `results/summary.csv`
- [x] Plot script (matplotlib) tested with fake data
- [x] Dry run the load/quality parts against Ollama's OpenAI-compatible endpoint locally
- ✅ Whole pipeline runs locally end-to-end against Ollama

### Day 3 — 🟣 GPU DAY: vLLM benchmarks (done free on Kaggle T4, Qwen2.5-3B; see NOTES.md)
- [x] Smoke test on Kaggle T4 (vLLM 0.34.0): all 3 variants start, 0 errors
- [x] Run AWQ → GPTQ → FP16 benchmarks + GSM8K 200 (Kaggle "Save & Run All", 52 min, $0)
- [ ] Optional later: 7B BF16/AWQ/GPTQ on a rented L40S; `--enable-prefix-caching` / `--max-num-seqs`
- [x] Copy results off (`02-vllm-benchmark/results/`), log cost ($0)
- ✅ `results/` contains raw JSON for all 3 variants

### Day 4 — Analysis & write-up  🏁 Milestone 2
- [x] Plots: throughput vs concurrency, TTFT/ITL p95 vs concurrency, memory, quality
- [x] `02-vllm-benchmark/README.md`: setup, tables, plots, conclusions & recommendations
      ("which variant would I deploy and why"), comparison with local Ollama numbers
- ✅ Published benchmark report with plots
- [x] Milestone interview (3 questions)

### Day 5 — RAG foundations
- [x] Install Colima + Docker CLI (limit VM to ~3 GB RAM); run Qdrant container (done in Week 3 Day 5: VM 2 GB, Qdrant in compose)
- [x] Concepts: embeddings, cosine similarity, chunking, vector index (HNSW)
- [x] Pick a local embedding model: `nomic-embed-text` (corpus is English; weak on Turkish)
- [x] Script: embed 20 sentences, store in Qdrant, run similarity queries (Qdrant local mode, no Docker yet)
- ✅ Query returns sensible nearest neighbours from Qdrant

### Day 6 — Buffer
- [x] Catch up on anything unfinished
- [x] Select the RAG corpus: 38 candidate documents, 4 countries (`03-rag-service/CORPUS.md`)
- [x] Download the corpus and check the license notice inside each document (27 of 38 downloaded; site-level terms in `CORPUS.md`, per-PDF notices not checked: corpus is local-only, never committed or published)
- [x] Weekly recap in `NOTES.md`

---

## Week 3 — RAG service with evaluation (`03-rag-service/`)

### Day 1 — Ingestion
- [x] Parse PDF/text (pypdf or similar), chunking (size/overlap), metadata (doc, page, chunk id)
- [x] `POST /documents` upload endpoint → chunk → embed → upsert into Qdrant
- [x] Checked via `GET /documents` (no Qdrant dashboard yet: local mode, no Docker)
- ✅ Upload a PDF and see its chunks in the Qdrant dashboard

### Day 2 — Retrieval + cited answers
- [x] `POST /ask`: retrieve top-k → prompt with numbered sources → answer with `[1]`-style citations
- [x] Response includes sources (doc name, page, snippet); "I don't know" via the prompt
- [x] "I don't know" from a retrieval score threshold (tune it on the Day 3 eval set) — tested on Day 6, not shipped: the stamp-duty question scores like an answerable one; `unverified_numbers` warning instead
- ✅ `/ask` returns an answer with correct, clickable sources

### Day 3 — Evaluation set & retrieval metrics
- [x] Write 40-50 questions with gold answers and gold source chunks/pages (48 + 6 unanswerable, 27 docs)
- [x] Eval script: hit@k, MRR for retrieval; save to `results/` (baseline hit@5 0.90, MRR 0.73)
- ✅ Baseline retrieval metrics table

### Day 4 — Improve & measure
- [x] Experiments: chunk size, top-k, hybrid search (dense + BM25/sparse), small reranker (+ jurisdiction filter; default `hybrid+region`, hit@5 0.90 → 1.00)
- [x] Answer quality: citation correctness + LLM-as-judge faithfulness (note: 3B judge is weak; document the limitation) (correct answers 87.5% → 93.8%, assessed by Claude, human validation pending; 3B judge fails faithfulness → rule-based number check)
- ✅ Comparison table: baseline vs each improvement

### Day 5 — Hardening  🏁 Milestone 3
- [x] Tests, `docker-compose.yml` (rag-service + Qdrant), `.env.example` (64 tests; health checks, 503 when Qdrant is down, smoke test script)
- [x] `03-rag-service/README.md` with architecture sketch and eval results
- ✅ `docker compose up` → upload → ask works from a clean checkout (verified on Colima: smoke test PASS, data survives restart)
- [x] Milestone interview (3 questions)

### Day 6 — Buffer
- [x] Catch up; weekly recap in `NOTES.md` (score threshold tested, `unverified_numbers` in `/ask`; Week 2 + Week 3 recaps)

---

## Week 4 — Fine-tuning with LoRA/QLoRA (`04-fine-tuning/`)

### Day 1 — Concepts + dataset decision
- [x] Concepts: full fine-tuning vs LoRA vs QLoRA, rank/alpha/target modules,
      loss masking (train on completions only), overfitting, **when to fine-tune vs RAG** (`04-fine-tuning/CONCEPTS.md`, `scripts/lora_math.py`)
- [x] Find and inspect candidate real-estate listing datasets; decide (or switch to fallback) (UCI Apartment for Rent Classified, 99K rows, CC BY 4.0; 4 HF candidates rejected)
- [x] Base model: `Llama-3.2-3B-Instruct` (same family as local Ollama model) — cheap to train and serve (`unsloth/Llama-3.2-3B-Instruct`, ungated mirror; QLoRA fits a free T4)
- ✅ Dataset chosen, `DATASET.md` documents source, license, size, task definition

### Day 2 — Dataset preparation + baseline
- [x] Clean, dedupe, build chat-format examples (system/user/assistant JSON), token-length stats (99,492 → 89,572 near-duplicate groups; silver labels with 9 rules from reading examples; p95 540 tokens, answer = 11% of tokens)
- [x] Split train / val / test (held-out test ~200 examples, never trained on) (3,000 / 300 / 200, one row per near-duplicate group, seed 42)
- [x] Eval script against any OpenAI-compatible endpoint: JSON validity, field-level accuracy/F1 (`scripts/eval_extraction.py`, + hallucination rate; `scripts/analyze_errors.py`)
- [x] Baseline: base model via Ollama on the test set (zero-shot) (F1 0.67, recall 0.89, **hallucination rate 46%**; pets F1 0.14; JSON mode fixes format, not hallucination)
- ✅ `data/*.jsonl` + baseline metrics in `results/baseline.json`

### Day 3 — Training pipeline dry run (local, CPU/MPS)
- [x] Training script (Unsloth on GPU; TRL `SFTTrainer` + PEFT path for the local dry run) (one path for both: TRL + PEFT, `--qlora` on GPU; Unsloth dropped so the GPU runs code already tested on the laptop; built-in loss mask check)
- [x] Dry run a few steps with a tiny model (e.g. SmolLM2-135M) on the laptop to catch bugs (CPU, 6 steps, 1 min; MPS stalled; loss on 10.4% of tokens; val loss 0.36 → 0.28)
- [x] "Base + RAG" variant: retrieve similar training examples as few-shot context; evaluate locally (BM25, 3 shots: F1 0.67 → 0.76, hallucination 46% → 25%, 2x slower; k=1/3/5 ablation: F1 0.75/0.76/0.78, 3.9/6.2/8.2 s)
- [x] Pod script: install → train → save adapter → push to HF Hub (private) → start vLLM with `--enable-lora` → run eval (`gpu/run_gpu_day.sh`; `DRY_RUN=1` passes on the laptop, vLLM step untested until the GPU day)
- ✅ Dry run produces an adapter; base+RAG metrics in `results/`

### Day 4 — 🟣 GPU DAY: train, evaluate, serve
- [x] QLoRA training run (watch train/val loss), push adapter to HF Hub (Kaggle T4, 94 min, val loss 0.0315 → 0.0083, no overfitting; HF push skipped: no token on Kaggle, adapter kept locally)
- [x] Serve base + adapter with vLLM (`--enable-lora --lora-modules`), run eval for base vs fine-tuned (F1 0.667 / 0.792 (5-shot) / 0.975; hallucination 44.9% / 23.7% / 1.4%)
- [ ] Bonus if time: merge + export GGUF to run the fine-tuned model in local Ollama (prepared: `merge` step + `scripts/ollama_import.sh`, tested with the dry-run adapter; Ollama 0.40 has no LoRA support, needs RoPE key fix)
- [x] Copy results off, **terminate the pod**, log cost (Kaggle session ended on its own; $0)
- ✅ Metrics: base vs base+RAG vs fine-tuned on the same test set

### Day 5 — Analysis & write-up  🏁 Milestone 4
- [x] Error analysis: which fields improved, failure examples, overfitting signs (remaining city errors mostly label noise)
- [x] `04-fine-tuning/README.md`: dataset, training config, loss curves, results table, cost, "fine-tune vs RAG" conclusion
- ✅ Published fine-tuning report
- [x] Milestone interview (3 questions) (few-shot vs fine-tuning, QLoRA memory, why the LoRA was slower per request)

### Day 6 — Buffer (or 🟣 second training run if Day 4 failed/underperformed)
- [x] Catch up; weekly recap in `NOTES.md` (+ `scripts/up.sh` rewritten as an idempotent bootstrap: cluster → images → secrets → Argo CD → root app)

---

## Week 5 — Platform: Kubernetes, GitOps, monitoring, auth (`05-platform/`)

### Day 1 — Containers & local cluster
- [x] Production Dockerfiles (multi-stage, non-root, slim) for `01-ollama-api` and `03-rag-service` (248 / 380 MB, UID 10001, pinned `requirements.lock`, new `/live` endpoint)
- [x] k3d single-node cluster; services reach Ollama on the host via `host.k3d.internal` (does not resolve under Colima → selector-less Service + EndpointSlice to 192.168.5.2; FQDN needed, Ollama 403s unknown Host headers)
- [x] Memory budget check (`docker stats`, `kubectl top`) (pods 170 MiB, k3s node 760 MiB, VM 1.05 / 3.9 GB used)
- ✅ Both services run in k3d and answer via `kubectl port-forward`

### Day 2 — Helm
- [x] Helm chart(s) for the services: Deployment, Service, ConfigMap, Secret, probes, resources (umbrella chart `llm-platform`, one generic app template, config checksum rollouts; Secret created outside Helm)
- [x] Qdrant via its official Helm chart with a PVC (chart 1.20.3, 1 Gi local-path PVC; data survives pod deletion)
- ✅ `helm install` brings up the full app stack in k3d

### Day 3 — GitOps with ArgoCD + CI
- [x] GitHub Actions: build & push images to GHCR on push to `main` (tests first; amd64 + arm64; tags = short SHA + `main`)
- [x] ArgoCD (minimal install) with an app-of-apps pointing at `05-platform/` (read-only deploy key; EndpointSlice exclusion override)
- ✅ Change a value in git → ArgoCD syncs it to the cluster

### Day 4 — Monitoring
- [x] Prometheus + Grafana (trimmed `kube-prometheus-stack`: no Alertmanager HA, low retention) (via Argo CD, 1.0 GiB for the whole monitoring namespace)
- [x] ServiceMonitors for the services; Grafana dashboard: RPS, p95 latency, TTFT, tokens/s, errors (12 panels; new rag-service /metrics with retrieval vs generation time)
- [x] One alert rule (e.g. p95 latency or error rate) (TTFT p95 > 5 s fired under 4-user load; + error ratio, service unavailable)
- [ ] *Only if RAM allows:* lightweight logging (skipped: RAM would fit, the Mac disk does not — 99% full incident) — Grafana Loki (single-binary, low retention)
      + Grafana Alloy shipping the services' structured JSON logs; query them in Grafana
- ✅ Dashboard screenshot under load (reuse Week 1 load-test script)

### Day 5 — Gateway, auth & rate limiting  🏁 Milestone 5
- [x] LiteLLM proxy (+ small Postgres) as the single OpenAI-compatible entry point (deployed by Argo CD; needed a 5 GB VM, see 05 README "What deploying it took")
- [ ] Routes: local Ollama model; vLLM endpoint configured (used when a pod is up) (in the values: llama3.2-3b + nomic-embed-text; vLLM route commented)
- [x] Virtual keys per team, RPM/TPM rate limits, budgets; LiteLLM metrics in Grafana (keys/RPM/budgets verified live by `gateway/smoke.sh`: 401/429/403/422; Prometheus scrapes the gateway; 4 gateway panels in the "LLM platform" dashboard: requests by team/status, latency p95, spend, remaining budget)
- ✅ No key → 401; over limit → 429; valid key → answer
- [x] Milestone interview (3 questions) (single owner in GitOps, TTFT vs throughput under queueing, why limits live in the gateway)

### Day 6 — Buffer
- [x] Catch up; weekly recap in `NOTES.md` (+ `scripts/up.sh` rewritten as an idempotent bootstrap: cluster → images → secrets → Argo CD → root app)

---

## Week 6 — Integration & portfolio

### Day 1 — End-to-end integration
- [x] RAG service calls the model through LiteLLM (one gateway for everything) (own virtual key, `gateway/service-keys.sh`)
- [x] `e2e.sh`: create key → upload document → ask question → check Grafana metrics (8/8 on the live cluster, `05-platform/results/e2e-2026-12-05.txt`; 8/8 on a fresh cluster, `e2e-2026-12-06-fresh.txt`)
- [x] Secrets handling note (k8s Secrets now; Sealed Secrets / External Secrets as next step) (`05-platform/README.md` → Secrets)
- ✅ `e2e.sh` passes on a fresh `k3d` cluster (2026-12-06, from `k3d cluster delete` to 8/8)

### Day 2 — Architecture & README
- [x] Architecture diagram (Mermaid or Excalidraw) — data never leaves the company boundary (Mermaid in the root README)
- [x] Root `README.md`: problem, architecture, results (benchmark, RAG eval, fine-tuning eval), how to run, design decisions & trade-offs, cost
- ✅ README reviewed and pushed

### Day 3 — Demo (screenshots + text instead of a video; no GPU needed)
- [x] Write a 3-5 min demo script (`DEMO.md`, with a real fine-tuning example: listing 5197727408)
- [x] Switch to a screenshot walkthrough: `DEMO.md` (7 screens) + `05-platform/scripts/demo.sh` (clean terminal output per screen, no keys printed)
- [x] Capture: Argo CD tree → cited RAG answer → fine-tuned extraction → gateway 401/429 → Grafana under load → security probe (`docs/demo/*.png`; the load run is short on the 8 GB laptop, Week 5 plot alongside, see `DEMO.md`)
- ✅ Screenshots in `docs/demo/`, `DEMO.md` linked in README

### Day 4 — Polish
- [x] Code cleanup, lint + tests in GitHub Actions, per-phase READMEs consistent (ruff + pytest for 01-04; new `platform.yml`: helm lint, kubeconform 26/26, shellcheck; README numbers aligned)
- [x] Tag `v1.0` (GitHub release with the results table)
- [x] Security review, findings verified live: NetworkPolicies (gateway is now the only path to the model), `pip-audit` in CI, Dependabot, gitleaks + trivy (images patched, Qdrant/Postgres hardened) (`05-platform/README.md` → Network policies)
- ✅ CI green, release tagged

### Day 5 — LinkedIn & interview prep  🏁 Final milestone
- [ ] LinkedIn post (problem, what you built, 2-3 numbers, link to repo + demo screenshots)
- [ ] 3-4 CV bullet points with measured results
- [ ] Final mock interview across all phases
- ✅ Post published

### Day 6 — Buffer / wrap-up
- [ ] Final recap in `NOTES.md`, list of next steps (multi-GPU, autoscaling, guardrails, EFK/Loki)

---

## Risks & mitigations

- **8 GB RAM in Week 5** is the tightest point: Colima VM + k3d + Qdrant + ArgoCD +
  Prometheus/Grafana + LiteLLM + Postgres, while Ollama runs on the host. Mitigation:
  trimmed charts, low resource requests, scale down what you are not using that day,
  run Ollama with the 1B model during platform work if needed.
- **GPU days have no slack inside the day.** Mitigation: local dry runs (W2D2, W4D3);
  W4D6 is the reserve GPU day.
- **Dataset quality** may force a sector switch on W4D1 (fallbacks listed above).
- **LLM-as-judge with a 3B model is unreliable.** Rely on retrieval metrics and
  citation checks; treat judge scores as indicative only.
- **Week 5, Day 5** (LiteLLM + Postgres + keys + limits) is dense; it may spill into the buffer.
