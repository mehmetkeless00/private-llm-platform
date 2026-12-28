# Learning Log

## 2026-11-23 — Week 1, Day 1
**Goal:** Understand how LLMs generate text; measure TTFT and tokens/s with Ollama.

**Setup notes:**
- Homebrew, Python 3.12, Claude Code, Ollama installed
- Network issues: curl needed `-4` (IPv6 problem), DNS lookup failures during downloads
- llama3.2:3b mixes languages in Turkish (answered partly in Spanish), fine in English
- Model claimed it "continuously learns": wrong, weights are frozen during inference

**Learned today:**
- Token: Models read text as tokens, not words. Same sentence: EN 11, TR 16 tokens (35 vs 40 incl. template) → Turkish is ~45% more tokens, slower and more expensive.
- Chat template: Ollama wraps my message with special tokens (<|start_header_id|>, <|eot_id|>) + a hidden system line. ~24 extra tokens per request.
- Without template (raw): model doesn't follow instructions, just continues the text and never stops (done_reason: length instead of stop).

**Questions:**
-


## 2026-11-29 — Week 1, Day 2
**Goal:** Understand prefill vs decode, KV cache, and memory math.

**Learned today:**
- Prefill vs decode: prefill reads all prompt tokens in parallel (fast, compute-bound); decode
  writes one token at a time and reads all weights for each token (slow, memory-bandwidth bound).
  Prompt 29 → 995 tokens: prefill 0.13 s → 3.45 s (TTFT grows), decode stayed ~27 tok/s.
- KV cache: K/V vectors of every past token are stored so they are not recomputed each step.
  Cost is memory (~112 KB/token for llama3.2:3b). Same prefix reused: 986 of 999 tokens
  came from cache, prefill 3.45 s → 0.11 s (prefix caching) → put the static part of the prompt first.
- Memory math: weights = params × bytes/param. llama3.2:3b Q4_K_M = 3.2B × ~0.6 ≈ 2.0 GB (measured 2.0 GB).
- KV cache memory: num_ctx 2048 → 8192 increased memory 2.3 GB → 3.0 GB (predicted +0.67 GB).

**Predictions vs measured** (measured 2026-12-03, `scripts/quant_bench.py`,
raw data in `01-ollama-api/results/local_quant.csv`, median of 2 passes × 5 runs):

| Model | File size predicted / actual | Decode tok/s predicted | Decode tok/s measured | Speed vs 3B Q4 predicted / measured |
|---|---|---|---|---|
| llama3.2:3b (Q4_K_M) | 2.0 / 2.0 GB | 23.5 (Day 1) | 13.7 | 1.0x / 1.0x |
| llama3.2:3b-instruct-q8_0 | 3.2 / 3.4 GB | ~15 | 10.3 | 0.63x / 0.75x |
| llama3.2:1b (Q8_0) | 1.2 / 1.3 GB | ~40 | 25.2 | 1.7x / 1.84x |

- File sizes: Q8_0 stores 8.5 bits/weight (8-bit values + a scale per block of 32), so
  3.2B × 1.06 bytes ≈ 3.4 GB and 1.24B × 1.06 ≈ 1.3 GB. The formula holds.
- Absolute speeds are low: swap was 3.5 of 4 GB during the run (Day 1 quiet machine: 23.5).
  Relative ordering matches the prediction: smaller model in memory = faster decode.
- 1B vs 3B Q4: predicted 1.7x, measured 1.84x. 3B Q8 vs Q4: predicted 0.63x, measured
  0.75x; the bigger model is hit harder by memory pressure, so these ratios are noisy.
- Cold load: 3B Q4 2.6-6.3 s, 3B Q8 ~10 s, 1B 1.8-2.9 s (bigger file = slower cold start).
- Not measured here: quality. Q8 should be closest to FP16; 1B is clearly weaker. Week 2
  adds a quality check (GSM8K subset) next to speed.

**Questions:**
-

## 2026-11-29 / 2026-12-02 — Week 1, Days 3-5
**Goal:** Wrap Ollama in a FastAPI service with production basics.

**Learned:**
- Why a service in front of Ollama: Ollama has no auth and no limits (anyone on the port can
  use or delete models, or ask for num_ctx 131072 ≈ 14 GB KV cache). The service sets limits.
- /health as a readiness probe: 200/503 depending on Ollama. Not a liveness probe (restart loop).
- Pydantic validates input before my code runs (422); unknown fields are ignored.
- SSE streaming: same total time, but first word after ~0.2 s instead of ~8 s.
  JSON-encode each token, otherwise a "\n\n" token breaks the SSE framing.
- Gateway status codes: 503 unavailable / 504 timeout / 502 bad upstream, not 500.
  Status code decides which team gets paged.
- Retry only when the request never reached the backend (connection refused).
  Never retry timeouts: the model may still be generating (retry storm).
- Tests with respx (mocked Ollama): 46 tests in < 1 s; a broken 504→500 change was caught.
- JSON logs with sizes and timings, never prompt/answer text (private data).
- OpenAI-compatible /v1/chat/completions: the official OpenAI SDK works by changing base_url.
- API keys: `Authorization: Bearer`, fail closed, constant-time comparison.
- Load test (details in 01-ollama-api/README.md):
  - OLLAMA_NUM_PARALLEL=1: throughput flat ~12 tok/s, TTFT 0.28 s → 37 s at 8 users (queue).
  - OLLAMA_NUM_PARALLEL=4: at 4 users TTFT 0.22 s, total 25.8 tok/s (2.1x), each user 6.5 tok/s.
  - Memory 2.3 → 3.1 GB for 4 KV slots, as the Day 2 formula predicted.
  - 8 GB laptop is noisy (swap): compare configs back-to-back, not absolute numbers.

**Questions:**
-

## 2026-12-03 — Week 1 recap

**Built:** `01-ollama-api`: FastAPI service in front of Ollama with OpenAI-compatible
`/v1/chat/completions` (+ streaming), API keys, limits, 503/504/502 error mapping,
connect retries, JSON logs, Prometheus metrics, 46 tests, load test. Milestone 1 done.

**Key numbers (llama3.2:3b Q4_K_M, MacBook 8 GB):**

| What | Value |
|---|---|
| TTFT cold / warm | ~3.4 s / ~0.16 s |
| Decode speed (quiet machine) | ~24-26 tok/s |
| Prefill 29 → 995 prompt tokens | 0.13 s → 3.45 s (decode unchanged) |
| Prefix cache hit (986/999 tokens) | prefill 3.45 s → 0.11 s |
| Memory: weights / + KV 2048 / + KV 8192 | 2.0 GB / 2.3 GB / 3.0 GB |
| 4 users, NUM_PARALLEL 1 vs 4: TTFT p50 | 15.7 s vs 0.22 s |
| 4 users, NUM_PARALLEL 1 vs 4: total tok/s | 12.1 vs 25.8 |

**Biggest lessons:**
1. Speed is two numbers: TTFT (prefill + queueing) and tokens/s (decode, memory bound).
2. Memory is predictable: weights = params × bytes, KV = ~112 KB/token per sequence.
3. Under load the problem is queueing, and the fix is batching (with a per-user speed and
   KV memory cost).
4. A gateway in front of the model owns limits, auth, error codes and observability.
5. Measure, don't guess; and on an 8 GB laptop, compare configs back-to-back.

**Setup done for Week 2:** Hugging Face account + read token (in Apple Passwords),
Llama 3.2 access granted, RunPod account with MFA (no credit yet).

**Open (done 2026-12-03, see Day 2 table):** Day 2 quantization measurements needed a fast
connection.

**GPU spend so far:** $0.

## 2026-12-03 — Week 2, Days 1-2
**Learned:**
- vLLM vs Ollama: PagedAttention allocates KV cache in small blocks on demand instead of
  reserving the full context per slot (0.9 GB: ~4 users with 2048-token slots vs ~26 users
  at 300 tokens each). Continuous batching adds/removes sequences every step.
- vLLM memory: weights + activations, the rest of `--gpu-memory-utilization` becomes the KV
  pool. Smaller (INT4) weights → more KV → more concurrent users, not only faster decode.
- Quantization formats: BF16 (2 B), FP8 (1 B, native on Ada/Hopper), AWQ/GPTQ INT4
  (~0.5 B). Qwen2.5-7B INT4 is 5.6 GB, not 3.8 GB: embedding + LM head stay 16-bit (~2.2 GB).
- Metrics: TTFT, TPOT (per-user decode speed), ITL p95 (stream stalls), throughput.

**Decision (tooling):** own `bench.py` + `gsm8k_eval.py` instead of `vllm bench serve` +
`lm-eval`. Reason: those need PyTorch/vLLM, which cannot be installed and dry-run on the
8 GB Mac; ours need only httpx + tokenizers and run against Ollama and vLLM alike.
`vllm bench serve` stays as an optional cross-check on the GPU day.

**Dry run:** `DRY_RUN=1 ./run_all.sh` passed end-to-end against Ollama (llama3.2:1b).

## 2026-12-03 — Week 2, Day 3 (part 1): Kaggle smoke test
**Goal:** prove `vllm serve` + the whole pipeline works on a real GPU before paying for RunPod.

**Setup:** Kaggle notebook, free T4 (16 GB, capability 7.5), vLLM 0.34.0, torch 2.14.0+cu130.
`SMOKE=1 MODEL_SET=3b-t4 ./run_all.sh` (Qwen2.5-3B-Instruct, `--dtype half`, input 128 /
output 32, 4 requests, GSM8K 5 questions). All 3 variants: 0 errors, server started and stopped
cleanly, `summary.csv` written.

| Variant | Startup | TPOT p50 c=1 | tok/s c=1 | tok/s c=4 | TPOT p50 c=4 | GSM8K (5 q) |
|---|---|---|---|---|---|---|
| AWQ INT4 | 2m45s | 11.6 ms | 76.6 | 223.1 | 12.4 ms | 4/5 |
| GPTQ INT4 | 2m45s | 11.5 ms | 75.6 | 222.9 | 12.3 ms | 4/5 |
| FP16 | 2m25s | 36.7 ms | 26.4 | 113.2 | 29.9 ms | 5/5 |

**Learned:**
- Startup (~2.5-3 min) barely depends on file size (2 GB vs 6 GB): Kaggle downloads are fast,
  most of the time is fixed work (PyTorch import, torch.compile, CUDA graphs). Plan ~3 min
  per variant on RunPod.
- Decode is memory-bandwidth bound: 3x bigger weights → ~3x slower decode (11.6 vs 36.7 ms).
- Continuous batching: AWQ 1 → 4 users gives 2.9x total throughput while per-user TPOT
  stays ~12 ms (Ollama NUM_PARALLEL=4 gave only 2.1x and slowed each user).
- Kaggle/RunPod storage is ephemeral: a session restart wiped `/kaggle/working`
  (code, vLLM install, AWQ results). Copy results off before stopping.
- 4 requests / 5 questions are only a "does it work" check, not a comparison.

**Prediction for RunPod (L40S, 7B AWQ, c=64 TPOT):** b) 30-60 ms. Reasoning: L40S has ~2.7x
the T4 bandwidth, 7B is ~2x the weights → ~8-10 ms at c=1, x2-4 at c=64.

**GPU spend:** $0 (Kaggle free tier).

**Decision (GPU):** the full benchmark runs on the free Kaggle T4 with Qwen2.5-3B
(`MODEL_SET=3b-t4`) instead of RunPod L40S + 7B. Reason: no paid GPU spend for now; the
lessons (quantization vs speed/memory/quality, batching limits) are the same, only the
absolute numbers differ. RunPod 7B stays an optional later experiment.
- Interactive Kaggle sessions die when the browser connection drops (lost a run after
  the c=1 step). Long jobs run as **Save Version → Save & Run All (Commit)**: runs on
  Kaggle's side without the browser, and `/kaggle/working` is kept as version output.
- First full-workload point (AWQ, c=1, 512 in / 256 out): TTFT p50 212 ms vs 49 ms with a
  128-token prompt → prefill grows with prompt length (same as Week 1 on the laptop).

## 2026-12-03 — Week 2, Day 5 (part 1): first real embeddings
`03-rag-service/scripts/embed_demo.py`, Ollama `nomic-embed-text` (768 dimensions), cosine
similarity of 3 sentences (2 about apartments for sale in Kadikoy / Asian side, 1 about weather):

| Language | apartment ↔ apartment | apartment ↔ weather | Gap |
|---|---|---|---|
| English | 0.674 | 0.426 / 0.413 | ~0.25 |
| Turkish | 0.663 | 0.579 / 0.598 | ~0.07 |

- Works in English: same meaning, different words ("apartment ... Kadikoy" vs "flat ... Asian
  side of Istanbul") scores clearly higher than an unrelated sentence.
- Weak in Turkish: the gap almost disappears. nomic-embed-text is trained mostly on English,
  so Turkish retrieval would often return the wrong chunk.
- Scores are only meaningful relative to each other (unrelated sentences still score ~0.4).
- For Turkish documents the RAG service needs a multilingual embedding model
  (candidates: bge-m3, multilingual-e5). To test next with the same script (`EMBED_MODEL=...`).

## 2026-12-04 — Week 2, Day 5 (part 2): Qdrant similarity search
`03-rag-service/scripts/qdrant_demo.py`: 20 sentences (renting / buying / energy+safety /
unrelated, 5 each) embedded with `nomic-embed-text` (768 dims, 1.2 s for all 20), stored in
Qdrant (cosine distance), 4 questions that share few words with the answer:

| Question | Top-1 (score) | Correct? | Top-3 all on topic? |
|---|---|---|---|
| How long does my landlord have to protect my deposit? | deposit protection certificate within 30 days (0.783) | ✅ | ✅ |
| What happens on the day I move into the house I bought? | Completion ... you get the keys (0.592) | ✅ | ✅ |
| Is a CO detector mandatory? | Carbon monoxide alarms are required ... (0.692) | ✅ | ✅ |
| How do I make my flat cheaper to heat? | Better insulation lowers heating bills (0.624) | ✅ | ❌ (stamp duty, 0.534) |

**Learned:**
- Semantic search works without shared words: "CO detector" → "carbon monoxide alarms",
  "move into the house I bought" → "completion ... keys".
- Margins can be tiny: completion 0.592 vs stamp duty 0.576. Top-1 is right, but an
  answer should use top-k (3-5) chunks, and the Week 3 eval needs hit@k, not just top-1.
- No score threshold separates "relevant" from "not relevant" well (off-topic hit at 0.534,
  correct hit at 0.592) → "I don't know" logic needs care (Week 3 Day 2).
- The corpus (CORPUS.md) is all English, so `nomic-embed-text` fits it. A multilingual model
  (bge-m3) only matters if users ask in Turkish; test that cross-lingual case later.

**Decision (Qdrant):** qdrant-client **local mode** (in-process, `QdrantClient(":memory:")`)
instead of a Docker Qdrant for now. Reason: Docker/Colima is not installed yet and the
network is slow; local mode has the same API, so switching later is one env var
(`QDRANT_URL`). Docker Qdrant comes with `docker-compose.yml` in Week 3 Day 5.

**Code added:** `app/chunking.py` (word windows with overlap, never across pages, ids like
`doc:p3:c0`), `app/embeddings.py` (Ollama `/api/embed`, batches of 32), 12 tests.

## 2026-12-04 — Week 3, Day 1 (early): ingestion pipeline + first real document
Code: `app/documents.py` (PDF via pypdf / txt / md → pages), `app/store.py` (Qdrant: stable
UUID per chunk id, delete-then-upsert on re-upload, filter by doc), `app/ingest.py`
(file → pages → chunks → vectors → Qdrant), `scripts/ingest_file.py` (CLI). 19 tests
(fake hash embedder + in-memory Qdrant, no Ollama needed).

First real document: CORPUS #4 "The Renters' Rights Act Information Sheet 2026" (4 pages →
9 chunks, ingest 0.8 s, `nomic-embed-text`, chunks of 200 words / 40 overlap). Not committed
(downloaded to a temp folder).

| Question | Top-1 chunk | Score | Contains the answer? |
|---|---|---|---|
| Can my landlord evict me without a reason? | p3 "section 21 eviction ..." | 0.804 | ✅ |
| How often can the rent be increased? | p2 "new rent increases after 1 May 2026 ..." | 0.769 | ✅ |
| Can I keep a pet in my rented home? | p4 "Keeping a pet ... right to request" | 0.736 | ✅ |
| How much notice do I need to give to end my tenancy? | p3 "... at least 2 months' notice" | 0.835 | ✅ |

**Observations:**
- 4/4 top-1 hits on a small document; easy case (9 chunks). The real test is all 38 docs,
  where similar documents (landlord vs tenant guides) compete.
- Word-window chunks ignore headings: the "2 months' notice" chunk starts mid-sentence in
  the eviction section and only then reaches "If you want to end the tenancy". Candidate
  improvement for Week 3 Day 4: heading/paragraph-aware chunking.
- CORPUS.md said 4 pages and pypdf agrees (`file` reports a different count, not reliable).

## 2026-12-04 — Week 2, Day 3-4: full benchmark results (Kaggle T4, Qwen2.5-3B)
Full table, plots and findings: `02-vllm-benchmark/README.md`. Kaggle commit run, 52 min,
0 errors, $0. Key numbers:

| | AWQ | GPTQ | FP16 |
|---|---|---|---|
| c=1 tok/s | 69.8 | 70.6 | 18.5 |
| c=64 tok/s | 534.8 | 533.7 | 489.6 |
| KV cache tokens | 292,864 | 292,864 | 180,224 |
| GSM8K (200) | 82.0% | 77.5% | 82.5% |

**Learned:**
- INT4 is 3.8x faster at 1 user (memory bound) but only 1.09x at 64 (compute bound +
  dequantization cost). "Quantization makes it faster" depends on the load.
- INT4 → 3.8 GiB freed → 63% more KV cache. My KV formula (36 KB/token for 3B) matched the
  vLLM log within a few %.
- `nvidia-smi` memory is useless with vLLM (always ~90%); read the KV cache line in the log.
- Knee at ~32 concurrent: after that throughput +9%, per-user speed halves, ITL p95 ~0.7 s.
- TPOT 110 ms = ~9 tok/s per user (answered "a" in the quiz: slow but readable).
- n=200 → ±5.5 points per score; GPTQ −5 points is a warning, not proof.
- Anomaly: FP16 c=1 slower per user than c=8 (51 vs 37 ms), steady over 30 requests. Open.

**Decision:** deploy AWQ for this model.

## 2026-12-04 — Week 3, Day 2 (early): cited answers
`app/answer.py`: top-k chunks → numbered sources `[n] (doc, page)` → llama3.2:3b (Ollama,
temperature 0, num_ctx 4096) → answer with `[n]` citations; invalid numbers are dropped.

| Question | Prompt v1 (strict) | Prompt v2 (allows simple inference) |
|---|---|---|
| Can my landlord increase the rent twice a year? | ❌ "I don't know" (retrieval was right!) | ✅ No, only once per year [1] |
| What is the stamp duty rate for first-time buyers? (not in doc) | ✅ I don't know | ✅ I don't know |
| Pet / 2 months' notice / eviction without reason | – | ✅ ✅ ✅ all cited the right page |

**Learned:**
- Two separate failure points: retrieval (wrong chunk) and generation (right chunk, wrong
  answer). Case 1 was a generation failure → evaluate them separately (hit@k + answer checks).
- Prompt strictness is a trade-off: too loose → hallucination, too strict → **over-refusal**.
  A 3B model refused when the answer needed one step of inference ("once per year" → "no").
- The fix was a general rule ("simple inference from a stated limit/rule is allowed"), not
  the test answer itself, to avoid overfitting the prompt to my test questions.
- Out-of-document question: top scores ~0.49-0.51 vs ~0.75 for answerable ones; the model
  refused correctly. A score threshold may help later, but needs the eval set to tune.

## 2026-12-04 — Week 3, Day 3: eval set + retrieval baseline
- Corpus download (`scripts/download_corpus.py`): 27 of 38 documents. CFPB/HUD block
  scripts (403, need a browser), 3 FTC pages moved (404), Scottish link is a web page now.
  Files stay git-ignored in `data/raw/`; `manifest.json` records size + sha256.
- HTML support in `read_pages`: `<main>` only, nav/header/footer dropped, `<h2>` sections
  act as "pages" so citations still point somewhere useful.
- Eval set: 48 answerable questions (England 20, Australia 11, NZ 9, US 8) + 6 unanswerable,
  every fact checked in the parsed text. Same fact in several docs → `also` alternatives.

| Run | Chunk | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|
| baseline (nomic-embed-text, 1,290 chunks) | 200 / 40 | 0.604 | 0.812 | 0.896 | 0.958 | 0.726 |

**Learned:**
- hit@5 looks fine (90%) but hit@1 is only 60%: the right chunk is usually close, not first.
- **Wrong jurisdiction** is the main failure: 7/48 top-1 results come from another
  country/state (NSW → Victoria, NZ → Queensland ...). Embeddings weight the topic ("rent
  increase notice") far more than the place name. With different rules (60 vs 90 days)
  this gives confident wrong answers → Day 4: metadata filter / hybrid BM25 / reranker.
- Long legal forms (NSW standard agreement) lose to short plain-language guides.
- My first gold label for the radon question was too narrow (fact on 5 pages, marked 1):
  the eval set itself needs review; a "miss" can be a labelling bug.

## 2026-12-04 — Week 3, Day 4: improve retrieval, measure answers
New: `app/retrieval.py` (one `Retriever` for API + evals), BM25 (`app/bm25.py`, pure
Python), RRF fusion, jurisdiction filter from place names (`app/regions.py`), cross-encoder
reranker (`app/rerank.py`, MiniLM via fastembed/ONNX, no PyTorch). Upload takes `region`.

| Retrieval (200/40) | hit@1 | hit@5 | MRR | ms/q |
|---|---|---|---|---|
| dense (baseline) | 0.604 | 0.896 | 0.726 | 27 |
| hybrid | 0.646 | 0.917 | 0.759 | 32 |
| hybrid + region (**default**) | 0.750 | 1.000 | 0.851 | 41 |
| hybrid + region + rerank | 0.854 | 0.979 | 0.914 | 1,184 |

| Answers (llama3.2:3b) | dense k=4 | hybrid+region k=4 | hybrid+region k=8 |
|---|---|---|---|
| correct (Claude assessment) | 87.5% | 93.8% | 95.8% |
| correct (3B judge) | 58.3% | 68.8% | 77.1% |
| gold page in prompt | 89.6% | 100% | 100% |
| s / question | 6.2 | 7.0 | 10.2 |

Correction (2026-12-28): this log first called the correctness row "manual". Claude, an LLM,
assessed the answers (`data/eval/manual_review.json`). No person has validated them yet.

**Learned:**
- Fix the failure you measured: the region filter targets the Day 3 "wrong jurisdiction"
  errors and is the biggest win. But my questions all name a place → best case for it.
- Hybrid: BM25 alone ≈ dense, but they miss different questions, so RRF beats both.
- Reranker = best hit@1, but 30× slower on CPU. `/ask` uses k=4, so top-4 matters more
  than top-1 → default without rerank. Chunk size 100-400: differences are noise (n=48).
- After better retrieval the remaining errors are generation errors (right page, wrong
  clause). Next lever = bigger model, not more retrieval tricks.
- k=8: +1 correct, +46% latency, and a more confident hallucination ("12%, £240,000").
- **3B judge**: with a reference it is strict but never passes a wrong answer (0 false
  passes, 9-14 false fails); for faithfulness it gives the same verdict to everything.
  Calibrate a judge before trusting it; reference-based grading is the easier task.
- My number-grounding check had a bug (counted "page 5" from source labels as claims) and
  the rescore script had another (one chunk per page). Metrics need tests and spot checks.
- RAM: the laptop froze when a 2nd VS Code + Claude window ran next to Ollama (swap 11.7 of
  12 GB). One heavy thing at a time on 8 GB.

## 2026-12-04 — Week 3, Day 5: Docker Compose + hardening
Installed Colima + Docker CLI + Compose with Homebrew (`colima start --cpu 2 --memory 2
--vm-type vz`; `colima stop` when done to give the RAM back to Ollama). New in
`03-rag-service/`: `Dockerfile`, `docker-compose.yml` (rag + Qdrant v1.20.3), `.env.example`,
`scripts/smoke_test.py`; Qdrant errors → 503; README architecture sketch. 64 tests.

| Check (clean copy, Colima 2 CPU / 2 GB) | Result |
|---|---|
| image size | rag 363 MB (545 MB with reranker), qdrant 295 MB |
| memory at rest | rag 85 MB, qdrant 87 MB (rag 529 MB with reranker) |
| smoke test (upload → ask → check → delete) | PASS, 60 days, NSW cited, VIC filtered out |
| `down` + `up` | 132 chunks still there (named volume) |
| Qdrant stopped | 503 `vector store unavailable`; healthy again 2 s after restart |

**Learned:**
- Container → host model: `host.docker.internal:11434`. No GPU in Docker on macOS, so
  models stay on the host; in Kubernetes the same env var points to a vLLM Service.
- Dependencies in their own layer (copy `pyproject.toml` first, code later) → code-only
  rebuilds take seconds. Non-root user; exec-form `CMD` so uvicorn gets SIGTERM.
- `depends_on: condition: service_healthy` + health checks = start order that waits for
  readiness, not just for the container process. `/health` touches Qdrant, so a broken
  dependency shows up as unhealthy (this becomes a readiness probe in Kubernetes).
- Colima's builder is the classic one (no BuildKit): a heredoc in `RUN` built "fine" but
  installed nothing; the error appeared only at start. Build success ≠ working image.
- Downloading a model at startup (reranker, ~3 min) blocks readiness. Cache it in a volume
  or, better, bake it into the image / an init container.
- Ports bound to `127.0.0.1` only: Qdrant and the API have no auth yet.

## 2026-12-04 — Week 3, Day 6: catch-up
**Score threshold for "I don't know" (open since Day 2):** `scripts/eval_threshold.py`
records the best-match score of all 54 eval questions. Dense cosine: answerable ≥ 0.707,
unanswerable 0.58-0.79; threshold 0.68 refuses 3/6 with 0 blocked. Reranker: threshold
-1.9 refuses 5/6 but blocks 1/48. **Not shipped:** every caught question is one the LLM
already refuses, and stamp duty (the one it hallucinates) scores like a normal question
(cosine 0.78, reranker +3.1): the docs are about stamp duty, they just lack the rate.
A threshold answers "is the topic here?", not "is the answer here?".

**Shipped instead:** the number-grounding check moved from the eval script to the API
(`app/grounding.py`); `/ask` returns `unverified_numbers` (numbers in neither the cited
sources nor the question). Real pipeline: flags the stamp-duty answers ("12", "240000";
"0", "125000" where £125,000 came from an uncited source); empty on correct answers except
law years ("Act 2019"). A warning for the UI, not a refusal. 66 tests.

**PLAN catch-up:** Week 2 Colima/Docker item done (in Week 3 Day 5); corpus licence: site
terms in CORPUS.md, per-PDF notices not checked (corpus stays local, never committed).

**Learned:** a negative result is a result. Measuring the threshold took ~5 min and showed
it would add a knob that does not fix the failure. Hallucination checks belong on the
answer side (is each claim in the sources?), retrieval scores only say "on topic".

## 2026-12-04 — Week 2 recap (written late)
**Built:** `02-vllm-benchmark`: own benchmark client (`bench.py`, TTFT/TPOT/ITL/throughput),
GSM8K quality check, `run_all.sh` that starts/stops vLLM per variant; dry-run against
Ollama first, then one free Kaggle T4 run (Qwen2.5-3B AWQ / GPTQ / FP16, 52 min, $0).
RAG foundations: embeddings, cosine similarity, chunking, Qdrant. Milestone 2 done.

| Key numbers (T4, Qwen2.5-3B) | AWQ | GPTQ | FP16 |
|---|---|---|---|
| tok/s, 1 user | 69.8 | 70.6 | 18.5 |
| tok/s, 64 users | 534.8 | 533.7 | 489.6 |
| KV cache tokens | 292,864 | 292,864 | 180,224 |
| GSM8K (200) | 82.0% | 77.5% | 82.5% |

**Biggest lessons:**
1. Decode is memory-bandwidth bound: INT4 is 3.8x faster for 1 user, only 1.09x at 64
   users (compute bound + dequantization). Whether quantization "is faster" depends on load.
2. Smaller weights free GPU memory for KV cache (+63%) → more concurrent users.
3. vLLM's PagedAttention + continuous batching: 4 users cost almost nothing per user
   (TPOT 11.6 → 12.4 ms); Ollama's fixed slots do not scale like that.
4. Make the GPU day boring: everything dry-run locally, paid/limited time only for the run.
   Cloud notebooks are ephemeral: copy results off.
5. Embeddings: English works (gap ~0.25), Turkish barely (~0.07) with nomic-embed-text.

**GPU spend so far:** $0.

## 2026-12-04 — Week 3 recap
**Built:** `03-rag-service`: upload (PDF/HTML/text, `region`) → chunk → embed → Qdrant;
`/ask` with hybrid search (dense + BM25, RRF), jurisdiction filter, optional cross-encoder
reranker, cited answers, `unverified_numbers` warning. Eval set of 48 + 6
questions over 27 documents; retrieval and answer evals; Docker Compose (rag + Qdrant)
verified on Colima. 66 tests. Milestone 3 done.

| Key numbers | Baseline (dense) | Final default (hybrid+region) |
|---|---|---|
| retrieval hit@5 / MRR | 0.896 / 0.726 | 1.000 / 0.851 |
| answers correct (Claude assessment, k=4) | 87.5% | 93.8% |
| answers citing a gold page | 79.2% | 91.7% |
| unanswerable refused | 5/6 | 5/6 |
| retrieval latency / answer time | 27 ms / 6.2 s | 41 ms / 7.0 s |

**Biggest lessons:**
1. Evaluate retrieval and generation separately (hit@k vs "gold in prompt" vs correct):
   it tells you which half to fix. After the fixes, the errors left are generation errors.
2. Fix the failure you measured: "wrong jurisdiction" → a metadata filter beat fancier
   models. Hybrid search helps because dense and BM25 miss different questions.
3. A small LLM judge must be calibrated: the 3B judge was usable with a reference, useless
   for faithfulness. The Claude assessment is a provisional reference, not ground
   truth; human validation is pending. Rule checks (numbers) fill part of the gap.
4. Retrieval scores say "on topic", not "answer present": no threshold catches the
   stamp-duty hallucination; an answer-side check does.
5. Containers: models stay on the host (no GPU in Docker on macOS); health checks that
   touch dependencies; a successful build is not a working image.

**Open / next:** bigger generator (on a GPU day) for the remaining generation errors;
missing documents (CFPB/HUD/FTC/Scotland); Turkish questions need a multilingual
embedding model. Week 4: fine-tuning (LoRA/QLoRA).

## 2026-12-04 — Week 4, Day 1: fine-tuning concepts + dataset decision
**Dataset:** UCI *Apartment for Rent Classified* (99,492 US rental ads, Dec 2019,
CC BY 4.0, DOI 10.24432/C5X623). Task: title + body → JSON (bedrooms, bathrooms,
square_feet, price_usd_month, pets_allowed, city, state). Details: `04-fine-tuning/DATASET.md`.
Rejected: 4 Hugging Face candidates (license "other", synthetic + NC, Spanish without
descriptions, no description text). Fallbacks CUAD/FinQA not needed.

| Label stated in the text? | bedrooms | city | sq ft | price | baths | state |
|---|---|---|---|---|---|---|
| share of rows | 74% | 73% | 48% | 29% | 27% | 20% |

**Decision (labels):** a field gets the column value only if the text states it, else
`null`. Reason: the columns come from the site, not the text; training on values the text
does not contain teaches guessing (= hallucination). Amenities left out (labels too noisy).

**Decision (split):** group split on the body with digits removed (same building text with
another unit number = same group), train 3,000 / val 300 / test 200.

**Concepts (numbers from `scripts/lora_math.py`, Llama-3.2-3B):**
- Full FT: 16 bytes per trained weight with AdamW → 51 GB. LoRA r=16 on all 7 linear
  layers: 24.3 M params (0.76%), ~49 MB adapter, ~7 GB. QLoRA (4-bit base): ~3 GB → a
  free T4 is enough.
- LoRA: W + (α/r)·B·A, B starts at 0 → training starts from the base model.
- Loss masking: loss only on the assistant JSON; otherwise ~70% of the gradient teaches the
  model to write listings.
- Fine-tune for behaviour/format, RAG for knowledge that changes or must be cited.

**Learned:**
- Check that the label is in the input before choosing a task: "price" looked like the
  most useful field and is missing from 71% of the texts.
- Listings contain distractors ("More units available: ... $3,270/mo"): a good test that
  the model reads this unit's facts rather than copying the first number.
- 10% of listings are near-copies of another (same building): random splits would leak.

## 2026-12-04 — Week 4, Day 2: dataset preparation + zero-shot baseline
**Data** (`04-fine-tuning/scripts/prepare_data.py`, seed 42): 99,492 rows → 99,424 monthly-USD
apartments → 99,062 after exact dedupe → 89,572 near-duplicate groups → one row per group →
train 3,000 / val 300 / test 200 (`data/*.jsonl`, chat format system/user/assistant).
Tokens: total p95 540, max 608 → `max_seq_length` 1024; answer = 11% of tokens.

**Labels needed 9 rules found by reading examples** (`DATASET.md`, `tests/test_labels.py`):
ignore "More units available", ambiguous room counts ("1, 2 and 3 beds") → null, `$` before
a price, size word next to sq ft, pets text must match the column, case-sensitive state
codes ("Pet OK!" is not Oklahoma), un-glue template text. The bedrooms coverage dropped from
74% to 55% once ambiguous building-level counts were removed.

**Baseline** (`llama3.2:3b` via Ollama, zero-shot, 200 test listings, ~3.1 s each):

| | JSON ok | F1 | precision | recall | hallucination | pets F1 | state F1 |
|---|---|---|---|---|---|---|---|
| prompt only | 98.5% | 0.67 | 0.54 | 0.89 | 46% | 0.14 | 0.65 |
| + JSON mode | 100% | 0.67 | 0.54 | 0.90 | 47% | 0.15 | 0.65 |

**Learned:**
- The base model finds stated facts (recall 0.89) but also fills what is not stated: pets
  `cats_and_dogs` on listings with no pet word (66 cases), state inferred from city (66).
  The prompt forbids both; a 3B model does not follow it. That is the fine-tuning target.
- Constrained decoding (`response_format`) fixes format, not content.
- Measure hallucination separately: accuracy over all fields hides it because half the
  labels are null, and F1 alone does not say *why* precision is low.
- Silver labels have their own errors; reading failure examples (`analyze_errors.py`)
  separates model mistakes from label strictness.
- Running an eval in the background (`caffeinate`) and preparing docs meanwhile saves time.

**Next:** Day 3: training script + local dry run with a tiny model; base + RAG (few-shot
from similar training listings) evaluated locally.

## 2026-12-04 — Week 4, Day 3: training pipeline dry run + base + RAG
**Base + RAG** (`extraction/fewshot.py`, BM25 over train listings, 3 examples as earlier
chat turns, `llama3.2:3b` via Ollama, 200 test listings):

| | F1 | precision | recall | hallucination | all fields correct | s / listing |
|---|---|---|---|---|---|---|
| zero-shot | 0.67 | 0.54 | 0.89 | 46% | 4.5% | 3.1 |
| base + RAG 3-shot | 0.76 | 0.67 | 0.87 | 25% | 23% | 6.2 |

Examples did what the instruction "use null if not stated" could not: state hallucinations
71 → 18, pets 165 → 90. Price: ~3x prompt tokens (1,200 vs 420), 2x latency here.
This is the bar for the fine-tuned model.

**Training** (`scripts/train.py`, TRL 1.19 `SFTTrainer` + PEFT 0.22, transformers 5.26):
- Decision: one code path (TRL + PEFT) for laptop and GPU, `--qlora` adds 4-bit NF4 on
  CUDA. Unsloth dropped: faster, but a second code path that can only be tested on a GPU.
- Loss masking = prompt/completion dataset format (`completion_only_loss`). The script
  checks a real batch before training: 10.4% of tokens carry loss, decoded = only the JSON.
- Laptop dry run (SmolLM2-135M, 32 examples, 6 steps, CPU): ~1 min, train loss 0.62 →
  0.33, val loss 0.36 → 0.28, adapter 19 MB (4.9 M params, r=16, 7 linear layers).
- `gpu/run_gpu_day.sh`: setup (separate venvs for training and vLLM) → train → loss plot
  → vLLM `--enable-lora` → base / base+RAG / fine-tuned evals on the same server → plots
  → `.tgz`. `DRY_RUN=1` passes on the laptop (everything except vLLM and 4-bit).

**Problems and fixes:**
- Label bug found while reading retrieved examples: "2.50 BA" parsed as 50 baths and
  "2 1/Two BA" as 2 → 42 bathroom labels fixed (all null → 1.5/2.5). `scripts/rescore.py`
  re-scored the saved baseline answers without calling the model (F1 unchanged, 0.67).
- Ollama returned a 500 at listing 118 and the run was lost → eval now retries (4x with
  backoff) and appends every answer to `<label>.partial.jsonl`, so a rerun resumes. The
  second run hit one 500 and recovered.
- HF download stalled at 0 bytes (Xet transfer); `HF_HUB_DISABLE_XET=1` (plain HTTPS) worked.
- Apple MPS training stalled after the first batch (>10 min for 6 steps of a 135M model);
  CPU finished in 1 min. `--cpu` flag for laptop dry runs.
- Dry-run outputs go to `results-dryrun/` (`RESULTS_DIR`), so they never mix with real results.

**Learned:**
- Few-shot retrieval is a strong, cheap baseline: it halves hallucination with no training.
  Fine-tuning has to win on quality *and* on prompt length / latency to be worth it.
- Test the training loop on a tiny model first: the loss-mask check, adapter saving and
  generation all ran before any GPU money was spent.
- Long evals need retries and resume; a single 500 should not cost 15 minutes.

**Next:** Day 4 GPU day. Free option first: Kaggle T4 (QLoRA 3B fits in 16 GB; ~2 epochs
of 1.35 M tokens). Needs: an HF *write* token only if the adapter should go to the Hub.

## 2026-12-05 — Week 4, Day 4 prep: few-shot ablation + Kaggle runbook
**Few-shot k = 1 / 3 / 5** (Ollama `llama3.2:3b`, same 200 test listings):

| | zero-shot | k = 1 | k = 3 | k = 5 |
|---|---|---|---|---|
| F1 | 0.67 | 0.746 | 0.757 | 0.782 |
| Hallucination | 46% | 27.6% | 25.0% | 23.5% |
| All fields correct | 4.5% | 19.5% | 23.0% | 28.5% |
| s / listing | 3.1 | 3.9 | 6.2 | 8.2 |

- One example gives most of the gain; after that quality grows slowly and latency linearly.
- `pets_allowed` F1 stays ~0.30 for every k → the clearest test for fine-tuning.
- The fine-tuned model is compared against k = 3 (as planned) and k = 5 (best prompt-only).

**Kaggle prep** (`gpu/KAGGLE.md`): the repo is private, so the folder goes up as a private
Kaggle dataset (`gpu/make_kaggle_bundle.sh`, 1.2 MB). The two venvs (~10 GB) live in `/tmp`
because `/kaggle/working` (20 GB) is the saved output. `SMOKE=1` = 10 QLoRA steps + 5-listing
evals (~15 min) before the real commit run. Training is pinned to GPU 0 (`T4 x2` would
otherwise trigger DataParallel on a 4-bit model) and loads with `device_map={"": 0}`.

**Problem:** the 5-shot run stopped at 155/200 when the session ended; the resume
(`.partial.jsonl`) finished the remaining 45 without redoing the rest.

**Day 4 bonus prep: fine-tuned model in Ollama** (tested with the dry-run SmolLM2 adapter):
- Ollama 0.40 dropped LoRA adapters (`ADAPTER` → "no longer supported") → merge first
  (`scripts/merge_adapter.py`, W' = W + (alpha/r)·B·A; merged vs PEFT logits: max diff 0.08
  in fp16, same top token), then `ollama create` from safetensors (`scripts/ollama_import.sh`).
- Bug 1: Ollama showed `{{ .Prompt }}` as template (raw completion). transformers 5 writes
  the chat template to `chat_template.jinja`, Ollama looks in `tokenizer_config.json`.
  Fix: explicit TEMPLATE, copied from `llama3.2:3b` for the real model.
- Bug 2 (the interesting one): with the template fixed, Ollama still wrote prose while
  PyTorch wrote JSON from the same weights. Debugged by elimination: base model in Ollama
  = PyTorch (so Ollama is fine), merged = PEFT (so the merge is fine) → diff of the two
  `config.json`: transformers 5 writes `rope_parameters`, Ollama reads `rope_theta` and
  silently used 10,000 instead of 100,000. Fix: write the legacy keys too → 5/5 identical.
  For Llama 3.2 the same bug would drop theta 500,000 and the `llama3` RoPE scaling.
- Checked: no train/serve tokenizer skew (transformers 5 tokenization = raw tokenizer.json).
- Constraint: laptop disk is 95% full (12 GB free); importing the 3B model needs ~9 GB
  temporarily (merged fp16 download + Ollama copy).

**Learned:** a silent config mismatch does not crash, it just makes the model worse. Compare
outputs of two runtimes on the same prompt with greedy decoding before trusting an export.

## 2026-12-05 — Week 4, Day 4: Kaggle T4 smoke test (QLoRA + vLLM LoRA)
`SMOKE=1` on a free Kaggle T4 (16 GB, capability 7.5): 10 QLoRA steps, vLLM 0.34 with
`--enable-lora`, 4 evals on 5 listings, merge, pack. **Passed end to end after 4 fixes.**
Setup (two uv venvs) ~3 min, 3B download 40 s.

Bugs found on the GPU (none were visible in the laptop dry run, which runs on CPU in fp32):
1. `torch.cuda.is_bf16_supported()` says True on a T4 (counts emulation) → bf16 chosen →
   TRL's chunked loss kernel crashed (16-bit → fp32 matmul needs capability ≥ 8.0).
   Fix: `including_emulation=False` → fp16 on T4; and TRL's `_MM_OUT_DTYPE` off below sm80.
2. TRL 1.19 casts LoRA weights of a 4-bit model to bf16 unconditionally (QLoRA paper,
   assumes A100). fp16 training uses a GradScaler, which cannot unscale bf16 grads → crash
   at the first optimizer step. Fix: cast the 392 LoRA tensors back to fp32 (PEFT default).
3. Kaggle exports `MPLBACKEND=module://matplotlib_inline...` to child processes → plot
   crashed. Fix: `MPLBACKEND=Agg` in the script.
4. Kaggle notebooks pin the dataset version: a new upload is not used until the input is
   updated in the notebook.

Numbers (5 listings → only "it runs", not a comparison):
- Training: ~11 s/step (16 examples/step) → full run 375 steps ≈ 70 min. Loss already
  0.15 at step 1 (the model knows JSON), 0.05 after 10 steps; val loss 0.034 → 0.027.
- Adapter 93 MB (fp32 LoRA weights, r=16, 7 linear layers). Merged fp16 model 6.43 GB.
- vLLM latency: ~2.0 s/listing base, 3.4 s with the adapter. Not the 0.3-0.5 s I expected:
  fp16 3B on a T4 decodes ~37 ms/token (Week 2: FP16 TPOT 36.7 ms) × ~60 answer tokens;
  the LoRA path adds ~60% on a T4. Full eval: 4 × 200 sequential ≈ 30 min.
- Fine-tuned after only 10 steps: 0 hallucinated pets/state on the 5 listings (base: 5).

## 2026-12-05 — Week 5, Day 1: production images + k3d (while the Kaggle run trains)
- Images: multi-stage (`/opt/venv` copied into a fresh slim base), UID 10001, pinned
  `requirements.lock` from `pip-compile` in a Linux container. 248 MB / 380 MB.
- k3d `llm` on Colima (vz, 4 CPU / 4 GB), Traefik off. Images loaded with `k3d image import`.
- Pods: non-root, read-only root fs, caps dropped, seccomp, no SA token, memory limits,
  CPU requests only.
- New `/live` endpoint in both services: liveness must not check dependencies. Proven on the
  first deploy: Ollama unreachable → readiness 503 for 6 min, 0 restarts.
- Two surprises: `host.k3d.internal` does not resolve under Colima (host = 192.168.5.2,
  wrapped in a selector-less Service + EndpointSlice), and Ollama returns 403 for the Host
  `ollama:11434` (DNS-rebinding protection; only IPs, localhost, *.local, *.internal) →
  apps use `ollama.llm.svc.cluster.local`.
- Memory: pods 170 MiB, k3s node 760 MiB, VM 1.05 / 3.9 GB, macOS 21% free with Ollama
  (2.9 GB) loaded.
- Side effect: the compose `model_cache` volume was created for UID 1000; the image now uses
  10001, so only the optional reranker download would need `docker volume rm rag_model_cache`.

## 2026-12-05 — Week 5, Day 2: Helm
- Umbrella chart `05-platform/charts/llm-platform`: apps from one template looped over
  `values.apps`, host Ollama as Service + EndpointSlice, official Qdrant chart 1.20.3 as a
  dependency (StatefulSet + 1 Gi PVC, `fullnameOverride: qdrant`).
- `checksum/config` annotation: a ConfigMap change rolls the pods on `helm upgrade`
  (tested with RETRIEVAL=dense, then `helm rollback llm 1`).
- API-key Secret stays outside the chart: a template-generated random value would change on
  every render, and ArgoCD (Day 3) renders with `helm template`, where `lookup` is empty.
- PVC check: delete `qdrant-0` → recreated on the same volume → still 2 chunks. Meanwhile
  rag-service was not-ready (503) and recovered without a restart.
- Mistake: put `charts/` into `.helmignore` to keep the subchart tgz out of git → Helm then
  could not see the dependency. `.helmignore` is for packaging; git ignores belong in `.gitignore`.

## 2026-12-05 — Week 5, Day 3: CI + GitOps
- GitHub Actions `images.yml`: ruff + pytest matrix (~20 s), then multi-arch build (QEMU)
  → GHCR, tags short SHA + `main`, GHA layer cache. First run green in 3m41s.
- Argo CD 3.6 (chart 10.20.4), minimal; root app-of-apps → `argocd/apps/llm-platform.yaml`.
  Private repo via a read-only deploy key (private key only in the cluster Secret).
- Git → cluster 142 s (polling 60 s + jitter); self-heal reverted a manual scale in 2 s.
- Gotchas: Argo CD's default exclusions include EndpointSlice → host-Ollama slice never
  applied; server-side defaults (protocol, conditions) → permanent OutOfSync until written
  explicitly; chart version in pod labels → restarts on every chart bump.
- Cluster still uses imported local images; GHCR pull needs a read:packages token (owner).

## 2026-12-05 — Week 5, Day 4: monitoring
- kube-prometheus-stack via Argo CD (wave -1, ServerSideApply for the big CRDs), trimmed for
  k3s. Chart: ServiceMonitors, PrometheusRule, Grafana dashboard ConfigMap (sidecar).
- rag-service got /metrics, incl. retrieval vs generation time per /ask.
- Alert redesign: TTFT p95 instead of /chat latency — queueing shows up in TTFT first, and
  the real traffic uses the streaming OpenAI endpoint. Fired after 3 min under 4 users.
- Load through k3d: 24 tok/s total no matter how many users (Ollama serial); TTFT grows with
  the queue (0.16 s → 7.8 s at 4 users). k8s overhead invisible next to model time.
- Decode 24 tok/s vs 12 in Week 1 for the same model: most likely the newer Ollama (0.40).
- **Incident:** Mac disk 99% full → Colima VM I/O errors → cluster down mid-test. Freed caches,
  pruned images, `fstrim` gave 1.2 GB back from the sparse VM disk. Everything recovered,
  PVC data intact. Disk, not RAM, is now the tightest limit on this laptop.
- Helm `mul` is integer math (0.05 × 100 = 0 in the alert text) → `mulf`.

## 2026-12-05 — Week 5, Day 5: LiteLLM gateway (prepared, deploy blocked by disk)
- Argo CD apps in `05-platform/argocd/staged/`: `litellm-db` (wave 0, own Postgres 17.7-alpine)
  and `litellm` (wave 1, official chart 1.110.4, `litellm-non_root` image, UID 65534).
- Not the chart's bundled Postgres: its `bitnamilegacy` images get no security updates.
- Routes: llama3.2-3b + nomic-embed-text → host Ollama via the FQDN; vLLM route commented
  for the GPU day. Internal per-token prices so budgets mean something for a free model.
- Master key + DB password from `bootstrap-secrets.sh`; teams and keys via the API (data in
  Postgres, not git). `gateway/smoke.sh`: 401 / 429 / budget / spend checks.
- Validated with `helm template` + `kubectl --dry-run`. Not deployed: the LiteLLM image is
  ~730 MB compressed and the Mac has ~3 GB free — after the Day 4 incident, not worth it.
  Deploy = free ≥ 5 GB, `git mv` the two files into `argocd/apps/`, push.
- Gotcha found while reading the chart: its migration Job is an Argo CD **PreSync hook**, so
  it runs before any normal resource of the same app. A Postgres inside the same app would
  not exist yet → Postgres is a separate Application in an earlier wave.

## 2026-12-05 — Week 5, Day 6: recap
- `scripts/up.sh` rewritten: the old one ran `helm upgrade --install`, which fights Argo CD
  since Day 3. Now an idempotent bootstrap: Colima + k3d → images for the tag pinned in
  `values.yaml` (built from that commit with `git archive`) → secrets → Argo CD + deploy key
  → root app → wait for all Applications Synced/Healthy.

**Week 5 recap**
- Built: production images (multi-stage, non-root, pinned), k3d with host Ollama behind a
  selector-less Service, an umbrella Helm chart with Qdrant + PVC, CI to GHCR (multi-arch),
  Argo CD app-of-apps with self-heal, kube-prometheus-stack with ServiceMonitors, a 12-panel
  dashboard and a TTFT alert that fired under load, and a staged LiteLLM gateway.
- Numbers: images 248 / 380 MB; git → cluster 142 s; self-heal 2 s; TTFT 0.16 s (1 user)
  → 7.8 s p50 (4 users), ~24 tok/s total (Ollama serial); all pods 1.8 GiB.
- Lessons: GitOps means one owner per object (Argo CD vs helm/up.sh); server-side defaults
  must be written explicitly or the app never syncs; queueing shows up first in TTFT; on an
  8 GB / small-SSD laptop the disk, not RAM, is the first wall — monitor it.
- Open: LiteLLM deploy (disk), Milestone 5 interview, Loki (skipped, disk), GHCR pull secret
  (owner's token decision).

## 2026-12-05 night — Week 5, Day 5: LiteLLM gateway deployed

- Live smoke test passes: no/wrong key 401, RPM 2 → 200/200/429, model outside the team
  403 (authenticated but forbidden; 401 means "who are you?"), tiny budget → 422, spend per
  key and team in Postgres.
- Deploying it showed what `helm template` cannot: WARP broke DNS; `k3d image import`
  silently loaded nothing (fix: `docker save | ctr images import`); the migration Job's
  `prisma generate` step pushed it over 768 Mi (run only the migration); `/metrics` needs
  auth by default (401 for Prometheus).
- Capacity lesson: the proxy is ~625 MB RSS. In a 4 GB VM the kernel's global OOM killer
  picked it (not the pod limit). 5 GB VM + Ollama 2.4 GB on an 8 GB Mac → 6-7 GB swap,
  node NotReady, taint evictions, disk full again → Colima data disk read-only (e2fsck).
  Lesson: measure RSS of every component and budget the *host*, not just the pods.

## 2026-12-06 early — Week 6, Day 1: RAG through the gateway, e2e passes

- rag-service now calls chat + embeddings through LiteLLM with its own virtual key (team
  `platform-services`). Images rebuilt for d571b2e and loaded with `docker save | ctr import`;
  `up.sh` now does the same, and creates the service key once the gateway is up (a fresh
  cluster would otherwise wait forever on rag-service's missing Secret).
- `e2e.sh` 8/8: 401 without key, team key chats, upload → cited answer (350 pounds),
  rag-service key spend grew, RAG timings and gateway `up` in Prometheus.
- First run failed with 502: Ollama loading on an 8 GB Mac stalled the whole VM (all probes
  timed out together). Lesson: a 502 from a healthy-looking service can be the *host*, not
  the code. Check events across namespaces before debugging the app.

## 2026-12-06 — Week 4, Days 4-5: results in (Kaggle QLoRA run)

- QLoRA r=16 on Llama-3.2-3B, 3,000 listings, 2 epochs: 93.8 min on a free T4, 4.36 GB peak
  (estimate without activations: 2.7 GB). Val loss 0.0315 → 0.0083, still falling: no
  overfitting.
- Test (200, same vLLM server): F1 0.667 → 0.792 (5-shot) → 0.975; hallucination 44.9% →
  23.7% → 1.4%; all 7 fields right 10% → 31% → 88%; `pets_allowed` 0.18 → 0.31 → 0.98.
- Checked: no test listing in train (exact text); val loss curve; error examples. Several
  "hallucinated" cities are stated in the text and missing from the labels: the test set's
  label noise is now the ceiling.
- Surprise: the fine-tuned model was the slowest per request on vLLM (3.45 s vs 2.96 s for
  5-shot) with the same answer length. GPU prefill is cheap, decode dominates, and an
  unmerged LoRA adds work to every decode step. Merge for one task; multi-LoRA for many.
- Cost: $0 (Kaggle). Downloaded only the .tgz (results + adapter); the merged 6.4 GB model
  stays on Kaggle (laptop disk).
- Milestone 4 interview: core intuitions right, answers too short. Use mechanism + my own
  number + one trade-off.

## 2026-12-06 — Week 6, Days 2 and 4: README, CI for the platform, v1.0
- New CI workflow `platform.yml`: shellcheck on every script, `helm lint`, and kubeconform
  on the rendered chart + Argo CD apps (26/26 valid, CRD schemas from the datree catalog).
- shellcheck found real issues: unquoted `$(printf ...)` for secret values (a value with a
  space would split into two arguments; now an array), and `$?` of a `[[ ]]` test in e2e.sh.
- README numbers aligned: RAG 93.8% is the service default (k=4); 95.8% needs k=8. A
  headline number must match what the deployed config does.
- Tagged `v1.0` with a GitHub release.
- Not re-run on the cluster since the edits: `e2e.sh` (helper rewritten) and the new
  service-key step in `up.sh` (needs a fresh cluster).

## 2026-12-06 — Week 6: re-test of the new scripts (key rotation + e2e)
- Deleted the rag-service key Secret and re-ran `up.sh`: found 3 bugs (old key alias still
  in Postgres → `/key/generate` failed, hidden by `curl -f`; `up.sh` still said "healthy";
  `e2e.sh` exited silently). Fixed: revoke-then-issue, pods restarted with the new key, `up.sh`
  waits for the Secret, ERR trap in `e2e.sh`. Rotation verified live.
- `e2e.sh` with the new key: 5/8. The user path passed (401, team key chat, upload, cited
  "350 pounds"); spend and the two Prometheus checks failed because the Mac stalled (swap
  6.6 GB, 0.8 GB disk free, node NotReady, rag-service killed by its liveness probe right
  after answering, so its counters reset). The checks now poll for up to a minute and use
  `max_over_time`, so a slow host or a restart after the answer no longer fails them.
- Lesson: checks that read asynchronous data (spend batches, 15 s scrapes) must poll, not
  sleep a fixed time. And a test that kills the machine it runs on measures the machine.
- Still open: a clean 8/8 run with the polling checks, on a fresh cluster, with more disk.

## 2026-12-06 — Week 6: fresh-install test (phone hotspot)
- `k3d cluster delete llm` → `up.sh` → `e2e.sh`: **8/8** on a fresh cluster
  (`05-platform/results/e2e-2026-12-06-fresh.txt`). The service key was created by `up.sh`.
- Weak network: kubelet's parallel image pulls hit TLS handshake / DNS timeouts; the first
  `up.sh` stopped after its 15 min wait. Kubelet kept retrying on its own and everything
  was pulled within ~1 h; a second `up.sh` finished. Idempotent scripts paid off.
- Bug found: `llm-platform` / `litellm` need monitoring's CRDs (ServiceMonitor,
  PrometheusRule). Their 5 retries (~10 min) were used up before monitoring existed, and
  Argo CD never retried again. Fix: `retry.limit: -1` (cc751c6). Ordering between apps
  of an app-of-apps is not guaranteed; either retry forever or use sync waves with an
  Application health check.
- First `/ask` lost to a swap stall again; warmed the models first, then 8/8.
- Lesson: a fresh install on a slow network tests things a warm cluster never does.

## 2026-12-06 — Week 6: security review (after "AI checked it, it's safe")
- Reviewed the repo myself first, then verified every finding live from a throwaway pod.
- Found: Ollama reachable directly from any pod (gateway keys/budgets bypassable), rag-service
  and Qdrant with no auth, LiteLLM `/metrics` open, no dependency scanning.
- Fixed with NetworkPolicies (default deny + allow-lists in `llm` and `gateway`, "anything
  but the model host" egress elsewhere). Re-probe: all blocked, internet still OK,
  Prometheus targets up, e2e 8/8.
- The model host lives outside the cluster: no ingress policy possible, only egress per
  namespace. In-cluster vLLM would make it one ingress policy.
- kube-router race: a pod is unpoliced for its first seconds (first probe still got 200).
- Added `pip-audit` to CI (clean), Dependabot alerts + weekly update PRs.
- Good already: no secrets in git history, Ollama bound to 127.0.0.1 only, non-root
  containers, constant-time key compare, upload size/type checks, least-privilege CI.
- Lesson: "the gateway enforces limits" was a promise, not a control, until the network
  made the gateway the only path.
- Then rule-based scanners (not AI): gitleaks (history clean), trivy image (7 fixable HIGH
  in Debian packages, missing even from the newest base image → `apt-get upgrade`, now 0
  fixable, 47 unfixed, 0 critical), trivy config (Qdrant root init container, no seccomp;
  Postgres writable root fs → fixed). All three run in CI now. Lesson: pip-audit only sees
  Python; most of an image is the OS.
