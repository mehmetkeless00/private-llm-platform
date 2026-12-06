# Demo script (3-5 min)

Screen recording with voice-over. Prepare before recording: cluster up
(`scripts/up.sh`), port-forwards open, browser tabs ready, terminal font large, the RAG
corpus loaded. Run each command once beforehand so models are warm (no 10 s cold start
on camera).

```bash
kubectl -n gateway    port-forward svc/litellm      14000:4000 &
kubectl -n llm        port-forward svc/rag-service  18001:8001 &
kubectl -n monitoring port-forward svc/kps-grafana  13000:80   &
kubectl -n argocd     port-forward svc/argocd-server 8080:80  &
KEY=...   # a team key: POST /key/generate (see 05-platform/gateway/smoke.sh)
```

---

### 0:00 – 0:30 · The problem
**Show:** root README, architecture diagram.
**Say:** "Companies with sensitive data, like real-estate agencies with tenant records,
can't send it to OpenAI. This is a private LLM platform: models, RAG and fine-tuning on
Kubernetes, and nothing leaves the company network. It runs on an 8 GB laptop; the GPU
work ran on free T4s, total spend zero."

### 0:30 – 1:00 · GitOps
**Show:** Argo CD UI, the app tree (root → llm-platform, monitoring, litellm, litellm-db).
**Say:** "Everything in the cluster comes from git through Argo CD. If someone changes
something by hand, it's reverted in seconds."
**Do (optional):** `kubectl -n llm scale deploy/ollama-api --replicas=1` → watch it go back to 2.

### 1:00 – 2:00 · RAG with citations
**Show:** terminal.
```bash
curl -s localhost:18001/ask -H 'Content-Type: application/json' \
  -d '{"question":"In New South Wales, how much notice is needed for a rent increase?"}' | jq
```
**Say:** "The answer cites its sources: document and page. Retrieval is hybrid (BM25 +
vectors) with a jurisdiction filter; that fixed the main failure, answering an NSW question
from a Victoria guide. Correct answers went from 87.5 to almost 94 percent on my eval set, and
numbers in the answer are checked against the cited text."

### 2:00 – 2:45 · Fine-tuned extraction
**Show:** test listing `5197727408` ("Little Italy ... city lights twinkling on Bay",
"Pets: Up to 100 pounds", a price range) next to three answers, from the saved results
(`04-fine-tuning/results/*.json`; live only on a GPU day with vLLM + LoRA):
```bash
cd 04-fine-tuning && python3 -c "
import json
for f in ['base-vllm','base-rag-5shot-vllm','finetuned-llama3b-r16']:
    r=[r for r in json.load(open(f'results/{f}.json'))['rows'] if r['id']=='5197727408'][0]
    print(f'{f:24}', r['prediction'])"
```
Base: `San Francisco, CA`, 2 bedrooms, 1000 sq ft, cats and dogs, none of it in the text.
5-shot: still San Francisco and "dogs". Fine-tuned: price 4700, everything else `null`.
**Say:** "Second use case: turning free-text listings into structured data. The base model
invented values in 45% of empty fields; showing it five similar examples halved that and
then stopped improving. QLoRA fine-tuning on 3,000 listings, 94 minutes on a free T4,
brought it to 1.4%, with all seven fields right in 88% of listings instead of 31%."

### 2:45 – 3:30 · Gateway: keys, limits, budgets
**Show:** terminal: no key → 401; a key with 2 requests/minute → 200, 200, 429.
```bash
bash 05-platform/gateway/smoke.sh
```
**Say:** "Every team and service gets its own virtual key with model access, rate limits
and a budget. The RAG service itself calls the model through the gateway, so its spend
shows up too. Swapping Ollama for vLLM is a config change here, not in every service."

### 3:30 – 4:30 · Observability under load
**Show:** Grafana "LLM platform" dashboard while `01-ollama-api/scripts/load_test.py` runs
with 4 users; then Alertmanager.
**Say:** "Under 4 users, throughput stays flat at ~24 tokens/s because Ollama serves one
request at a time, so time-to-first-token climbs. That's what the alert watches: TTFT p95
over 5 seconds. The fix is batching: vLLM on a T4 did 535 tokens/s at 64 users in my
benchmark, and AWQ quantization fit 71 instead of 44 long requests in memory."

### 4:30 – 5:00 · Wrap-up
**Show:** README results table.
**Say:** "Measured numbers for every phase are in the repo with raw data. Next steps:
vLLM on a GPU node in the cluster, autoscaling on queue depth, guardrails, and log
aggregation."

---

Checklist after recording: unlisted YouTube upload → link in README; no keys visible on
screen (regenerate any that were).
