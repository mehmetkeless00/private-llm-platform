# 01 — Ollama API

A FastAPI service in front of a local model (`llama3.2:3b` on Ollama). It is the control
layer a company needs before exposing a model to its teams: API keys, request limits,
OpenAI-compatible endpoints, proper error codes, structured logs and Prometheus metrics.

```
client (curl / OpenAI SDK) ──HTTP──▶ FastAPI service ──HTTP──▶ Ollama (llama3.2:3b, Metal)
                                      │ auth, limits, retries,
                                      │ error mapping, logs, /metrics
```

## Endpoints

| Endpoint | Auth | What it does |
|---|---|---|
| `POST /v1/chat/completions` | Bearer key | OpenAI Chat Completions (normal + `stream: true` SSE) |
| `GET /v1/models` | Bearer key | OpenAI model list |
| `POST /chat` | Bearer key | Simple API: `{"message"}` → `{"answer", "prompt_tokens", ...}` |
| `POST /chat/stream` | Bearer key | Simple API, SSE token stream |
| `GET /health` | public | Readiness: 200 if Ollama is reachable, else 503 |
| `GET /metrics` | public | Prometheus metrics (keep on the internal network) |

Any OpenAI client works by changing only `base_url`
(see [`scripts/openai_client_demo.py`](scripts/openai_client_demo.py)):

```python
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="<your key>")
```

## Run

```bash
cd 01-ollama-api
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

ollama pull llama3.2:3b                         # Ollama runs on the host
API_KEYS=dev-key uvicorn app.main:app --reload --no-access-log

curl localhost:8000/v1/chat/completions -H "Authorization: Bearer dev-key" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name two rooms."}]}'
```

Configuration (environment variables, see [`.env.example`](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama address (`host.k3d.internal` in Week 5) |
| `MODEL` | `llama3.2:3b` | The only model served; other names get `404 model_not_found` |
| `API_KEYS` | *(empty)* | Comma-separated keys. **Empty = every request is rejected** (fail closed) |

## Design decisions

- **Limits belong to the service.** `num_ctx` is fixed at 2048 and output is capped at 512
  tokens. A client sending `num_ctx: 131072` (≈14 GB of KV cache) is ignored, not obeyed.
- **Gateway status codes, not 500.** Ollama down → 503, slow → 504, error → 502. A 500 would
  page the API team for an inference problem.
- **Retry only failed connections** (request never reached Ollama). Timeouts are not
  retried: the model may still be generating, and a retry would double the load.
- **Streaming connects before sending headers**, so connection errors can still be a 503.
  Errors after the stream started are sent as an SSE error event.
- **Logs contain sizes, never text.** Prompts and answers are user data; token counts and
  timings are enough for cost and performance analysis.
- **Metric labels use route templates**, never raw URLs or user input (cardinality).

## Observability

JSON logs, one object per line (`request`, `chat_completed`, `stream_completed` with
`ttft_ms`, `upstream_error`, `auth_failed`).

| Metric | Type | Why |
|---|---|---|
| `http_requests_total{method,route,status}` | counter | RPS and error rate by status class |
| `http_request_duration_seconds{route}` | histogram | p50/p95 latency |
| `llm_time_to_first_token_seconds{endpoint}` | histogram | user-perceived latency (streaming) |
| `llm_output_tokens_per_second{endpoint}` | histogram | decode speed per request |
| `llm_prompt_tokens_total`, `llm_completion_tokens_total` | counter | usage / cost per endpoint |
| `llm_requests_in_flight` | gauge | concurrent generations (queueing) |
| `llm_upstream_errors_total{error_type}` | counter | model backend failures |

## Tests

```bash
python -m pytest     # 46 tests, < 1 s, Ollama mocked with respx (no model, no network)
ruff check . && ruff format --check .
```

Covered: validation (422), auth (401 for missing / wrong / malformed keys, `/health` public,
fail closed), upstream error mapping (503/504/502), SSE format (including tokens that
contain newlines), OpenAI response and stream shape, metrics updates.

## Load test: concurrency vs `OLLAMA_NUM_PARALLEL`

[`scripts/load_test.py`](scripts/load_test.py): closed-loop async workers send streaming
`/v1/chat/completions` requests (64 output tokens, temperature 0, 8 different real-estate
prompts) after one warm-up request. Raw rows: [`results/load_test_raw.csv`](results/load_test_raw.csv),
summary: [`results/load_test.csv`](results/load_test.csv).

Setup: MacBook Pro 8 GB, Ollama 0.40.18, `llama3.2:3b` Q4_K_M, `num_ctx` 2048, both runs
back-to-back on a separate `ollama serve` instance.

**`OLLAMA_NUM_PARALLEL=1`** (one request at a time, the rest wait in Ollama's queue)

| Concurrency | Latency p50 / p95 (s) | TTFT p50 / p95 (s) | Per-request tok/s | Total tok/s | Req/s |
|---|---|---|---|---|---|
| 1 | 5.4 / 6.5 | 0.28 / 0.40 | 12.4 | 11.6 | 0.18 |
| 2 | 10.5 / 10.7 | 5.3 / 5.6 | 12.2 | 12.1 | 0.19 |
| 4 | 20.9 / 21.3 | 15.7 / 16.1 | 12.2 | 12.1 | 0.19 |
| 8 | 41.9 / 42.4 | 36.8 / 37.2 | 12.2 | 12.1 | 0.19 |

**`OLLAMA_NUM_PARALLEL=4`** (up to 4 requests decoded together in one batch)

| Concurrency | Latency p50 / p95 (s) | TTFT p50 / p95 (s) | Per-request tok/s | Total tok/s | Req/s |
|---|---|---|---|---|---|
| 1 | 5.4 / 6.5 | 0.27 / 2.17 | 12.3 | 12.6 | 0.20 |
| 2 | 9.9 / 9.9 | 0.19 / 0.57 | 6.5 | 13.0 | 0.20 |
| 4 | 9.8 / 10.0 | **0.22 / 0.24** | 6.5 | **25.8** | **0.40** |
| 8 | 19.9 / 20.0 | 10.0 / 10.2 | 6.4 | 25.7 | 0.40 |

### Findings

1. **Parallel 1 = a queue.** Throughput is flat (~12 tok/s, 0.19 req/s) at every
   concurrency; extra users only wait. TTFT grows from 0.28 s to **37 s** at 8 users,
   almost all of it queueing time, so for users the service looks "down".
2. **Parallel 4 = batching.** With 4 users, TTFT stays at **0.22 s** and total throughput
   doubles (**25.8 vs 12.1 tok/s**, 0.40 vs 0.19 req/s). The price: each user's stream is
   about half as fast (6.5 vs 12.3 tok/s). Beyond 4 slots (8 users) queueing comes back
   (TTFT 10 s).
3. **Why batching helps:** decode is memory-bandwidth bound. In one step the weights are
   read from memory once and used for every sequence in the batch, so more sequences
   share the same cost. Here, going from 1 to 2 sequences doubled the step time but going
   from 2 to 4 was almost free; a likely cause is llama.cpp switching from a
   matrix-vector to a batched matrix-matrix kernel when the batch is larger than 1.
4. **Memory matches the Day 2 formula.** 4 slots × 2048 tokens of KV cache: model size in
   `ollama ps` went from 2.3 GB to **3.1 GB** (predicted +0.67 GB at ~112 KB/token).
5. **Noise on an 8 GB laptop.** With VS Code, a browser and the model in 8 GB, swap use was
   2.3-2.9 GB and single-request decode speed varied between 10 and 26 tok/s in isolated
   checks (vs ~24-26 tok/s on Day 1). Absolute numbers above are therefore low; the
   comparison is still valid because both configurations ran back-to-back under the same
   conditions and show the same per-request speed at concurrency 1.

**Recommendation:** for several users on this machine, `OLLAMA_NUM_PARALLEL=4`: a slightly
slower stream is far better than a 15-37 s wait before the first word. Set it to the
expected peak concurrency, and budget the KV cache memory it costs. Real continuous
batching with many more slots is what vLLM adds in Week 2.

## Files

```
app/main.py         app, middleware (logs + metrics), error handlers, /health, /chat
app/openai_api.py   /v1/chat/completions, /v1/models
app/ollama.py       Ollama client: config, limits, retries, streaming
app/auth.py         Bearer API-key check (fail closed)
app/metrics.py      Prometheus metrics
app/log.py          JSON log formatter
scripts/measure.py  Day 1: TTFT and tokens/s with plain Ollama
scripts/load_test.py, scripts/openai_client_demo.py
tests/              pytest + respx
```
