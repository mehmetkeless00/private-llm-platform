### Quality and memory

| Variant | Model | GSM8K accuracy | GPU MiB (idle) | KV cache tokens | Max concurrency @4k |
|---|---|---|---|---|---|
| awq | Qwen/Qwen2.5-3B-Instruct-AWQ | 82.0% (n=200) | 12,957 | 292,864 | 71.5 |
| fp16 | Qwen/Qwen2.5-3B-Instruct | 82.5% (n=200) | 12,955 | 180,224 | 44.0 |
| gptq | Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 | 77.5% (n=200) | 12,957 | 292,864 | 71.5 |

### Scaling (lowest → highest concurrency)

| Variant | Concurrency | Throughput gain | TPOT p50 (per-user slowdown) |
|---|---|---|---|
| awq | 1 → 64 | 7.7x | 13.4 → 109.7 ms (8.2x) |
| fp16 | 1 → 64 | 26.5x | 51.4 → 121.9 ms (2.4x) |
| gptq | 1 → 64 | 7.6x | 13.2 → 109.9 ms (8.3x) |

### Latency and throughput per concurrency level

**Concurrency 1**

| Variant | Output tok/s | Req/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | ITL p95 ms | E2E p95 s | Errors |
|---|---|---|---|---|---|---|---|---|
| awq | 69.8 | 0.27 | 219 | 232 | 13.4 | 14.1 | 3.81 | 0 |
| fp16 | 18.5 | 0.07 | 231 | 294 | 51.4 | 93.4 | 16.93 | 0 |
| gptq | 70.6 | 0.28 | 220 | 234 | 13.2 | 14.1 | 3.81 | 0 |

**Concurrency 8**

| Variant | Output tok/s | Req/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | ITL p95 ms | E2E p95 s | Errors |
|---|---|---|---|---|---|---|---|---|
| awq | 323.6 | 1.26 | 999 | 1,633 | 19.3 | 19.3 | 6.37 | 0 |
| fp16 | 186.0 | 0.73 | 1,012 | 1,706 | 37.5 | 37.8 | 11.09 | 0 |
| gptq | 325.8 | 1.27 | 1,036 | 1,668 | 19.0 | 19.2 | 6.33 | 0 |

**Concurrency 32**

| Variant | Output tok/s | Req/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | ITL p95 ms | E2E p95 s | Errors |
|---|---|---|---|---|---|---|---|---|
| awq | 492.6 | 1.92 | 2,200 | 4,050 | 56.3 | 44.4 | 18.04 | 0 |
| fp16 | 376.3 | 1.47 | 2,180 | 3,893 | 76.7 | 65.7 | 23.10 | 0 |
| gptq | 491.0 | 1.92 | 2,217 | 4,130 | 56.7 | 44.3 | 18.07 | 0 |

**Concurrency 64**

| Variant | Output tok/s | Req/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | ITL p95 ms | E2E p95 s | Errors |
|---|---|---|---|---|---|---|---|---|
| awq | 534.8 | 2.09 | 2,481 | 8,212 | 109.7 | 686.5 | 36.05 | 0 |
| fp16 | 489.6 | 1.91 | 2,197 | 7,685 | 121.9 | 716.9 | 38.25 | 0 |
| gptq | 533.7 | 2.08 | 2,504 | 8,244 | 109.9 | 690.1 | 35.99 | 0 |
