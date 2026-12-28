# Demo: the platform in seven screens

A walkthrough with screenshots instead of a video. Each screen says what it shows and
how to reproduce it. Everything ran on the 8 GB MacBook (k3d + Ollama); the fine-tuning
results come from a free Kaggle T4.

## 1. Architecture: self-hosted models

See the diagram in the [root README](README.md#architecture). Teams and apps call one
LiteLLM gateway with their own virtual key; the gateway and the RAG service run in
Kubernetes; the models (Llama 3.2 3B and a local embedding model) run on the company's
own hardware. Model calls go to these local models, not to an external API.

## 2. GitOps: everything in the cluster comes from git

![Argo CD: root app with four child apps, all Synced and Healthy](docs/demo/02-argocd-tree.png)

Argo CD's app-of-apps: `root` owns the platform chart (`llm-platform`), the monitoring
stack, the LiteLLM gateway and its database. A change is a commit; a manual change in the
cluster is reverted (self-heal in ~2 s, measured). A fresh cluster goes from
`k3d cluster delete` to all apps green with one script (`05-platform/scripts/up.sh`).

## 3. RAG: answers with citations, numbers checked

![RAG answer about NSW rent increases, citing the NSW tenancy agreement](docs/demo/03-rag.png)

```bash
bash 05-platform/scripts/demo.sh rag
```

The answer (60 days' written notice) cites the NSW standard tenancy agreement, page 7.
Retrieval is hybrid (BM25 + vectors) with a jurisdiction filter: the main failure before
was answering an NSW question from a Victoria guide. In the historical 54-question evaluation, Claude (AI) rated 87.5% and
93.8% of the 48 answerable cases correct. Local source now reports claim-level citation
warnings. Older images may lack this status. Inspect the cited passage before relying
on a figure, including years in Act names.
The model call goes through the gateway on the RAG service's own key, so it is rate
limited and shows up in the spend log.

## 4. Fine-tuning: listings to structured data without inventing facts

![Listing 5197727408: zero-shot vs 5 examples vs QLoRA, field by field](docs/demo/04-finetune.png)

```bash
bash 05-platform/scripts/demo.sh finetune
```

A real test listing: only the price is stated for this unit. The base model invents a
city, bedrooms, size and pets; five retrieved examples still invent the city and "dogs";
the QLoRA model (3,000 training listings, 94 minutes on a free T4) returns the price and
`null` for everything else. Over the whole test set:

![Hallucination and F1: zero-shot, few-shot, QLoRA](04-fine-tuning/results/plots/compare.png)

Invented values in empty fields **45% → 24% → 1.4%**; all seven fields right in 88% of
listings instead of 31%.

## 5. Gateway: keys, rate limits, budgets

![Gateway checks: 401 without a key, 200, 200, 429, 403, budget refused](docs/demo/05-gateway.png)

```bash
bash 05-platform/scripts/demo.sh gateway
```

No key → 401. A team key limited to 2 requests per minute → 200, 200, 429. A model
outside the team's list → 403. A key whose budget is used up → refused. Spend is tracked
per key and per team in Postgres. Swapping Ollama for vLLM is one route in the gateway's
config, not a change in every service.

## 6. Observability under load

![Grafana "LLM platform" dashboard during a 4-user load test](docs/demo/06-grafana.png)

```bash
REQUESTS=16 bash 05-platform/scripts/demo.sh load    # Grafana: localhost:13000
```

Four concurrent users against ollama-api in the cluster. Per-request decode speed stays at
~20 tokens/s, but Ollama serves one request at a time, so the others queue:
time-to-first-token p95 is 19 s and p50 climbs from 7.5 s to 13 s as the queue builds. That
is what the alert watches (TTFT p95 over 5 s for 3 minutes). The fix is batching: vLLM on
a T4 reached 535 tokens/s at 64 users in the benchmark (`02-vllm-benchmark`).

This run is short (16 requests) and 4 of them failed: with the gateway and its database now
in the cluster too, the model and the cluster no longer fit in 8 GB together. macOS
swapped, the VM stalled, and the ollama-api pods briefly failed their readiness probes (a
40-request run failed 26). The clean measurement is from Week 5, 6 minutes, no errors,
with the alert firing:

![Requests/s, time to first token, tokens/s and generations in flight under 4 users](05-platform/results/load-c4.png)

## 7. Security: the gateway is the only way to the model

![A pod without a key is blocked from Ollama, rag-service, Qdrant and LiteLLM metrics](docs/demo/07-security.png)

```bash
bash 05-platform/scripts/demo.sh security
```

A pod with no key in another namespace tries to go around the gateway. Before the
security review all four calls answered 200; NetworkPolicies (default deny plus an
allow-list per app) now block them, while the internet still works. CI also runs
gitleaks, trivy and pip-audit on every push (`.github/workflows/security.yml`).

---

Raw results behind every number: the `results/` folder of each phase.
