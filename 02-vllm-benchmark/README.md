# 02 — vLLM Benchmark

vLLM on a rented GPU: latency, throughput, memory and quality of BF16 vs AWQ vs GPTQ
for Qwen2.5-7B-Instruct. The full design (question, hypotheses, settings, runbook) is in
[`BENCHMARK_PLAN.md`](BENCHMARK_PLAN.md).

Status: **done on a free Kaggle T4 with Qwen2.5-3B-Instruct** (AWQ vs GPTQ vs FP16), 2026-12-03.
The original plan (7B on a rented L40S) is kept as an optional later run; see NOTES.md for why.

## Files

| File | What it does |
|---|---|
| `run_all.sh` | Per variant: start `vllm serve` → wait for `/health` → `bench.py` → `gsm8k_eval.py` → stop. `DRY_RUN=1` runs everything against local Ollama instead |
| `bench.py` | Streaming load test on `/v1/completions`: exact-length random prompts, TTFT / TPOT / ITL / E2E percentiles, throughput, per concurrency level |
| `gsm8k_eval.py` | Quality check: first 200 GSM8K test questions, zero-shot CoT, greedy |
| `collect.py` | `results/<variant>/*.json` + vLLM log (KV cache size) → `results/summary.csv` |
| `report.py` | `summary.csv` → markdown tables for this README (`results/report.md`) |
| `plot.py` | `summary.csv` → `results/plots/*.png` (`--fake` to test without data) |
| `data/gsm8k_test_200.jsonl` | Fixed question set (openai/gsm8k, MIT) |

Why our own scripts instead of `vllm bench serve` + `lm-eval`: both need PyTorch and vLLM,
which do not install sensibly on the 8 GB Mac, so they could not be dry-run before paying
for GPU time. Our scripts only need `httpx` + `tokenizers` and run unchanged against Ollama
and vLLM. If time allows on the GPU day, `vllm bench serve` is run once as a cross-check.

## Reproduction and regression checks

Each driver invocation creates a **new** OUT directory (default outputs/run-UTC-PID).
Existing directories are refused so failed runs cannot reuse historical scores.
Use a Python 3.12 client environment. `requirements.lock` records the local Apple
Silicon client versions. The GPU server is a separate environment. Keep the exact
server image digest with the run and record GPU, driver and runtime versions.
The historical T4 results predate these manifests and have no verified weight revision.

For a pinned GPU run set `STRICT_REPRO=1`, `TOKENIZER_REVISION` for the fixed
Qwen/Qwen2.5-7B-Instruct prompt generator, and one lowercase 40-hex HF commit
per selected model in `REVISION_awq`, `REVISION_gptq`, `REVISION_fp16`,
`REVISION_bf16` or `REVISION_fp8`. Run `OUT=outputs/base ./run_all.sh awq`
then use a new path for another run. The server receives the model revision.
Unpinned exploratory runs and Ollama dry runs are excluded from strict comparisons.

Every variant produces manifest.json (seed, revisions, flags, dependency versions,
GPU, Git HEAD where available, script and GSM8K hashes) and complete.json binding
benchmark and quality outputs. Keep raw logs private. No token is needed by the
comparison tool.

```bash
python -m unittest -v test_experiment
python experiment.py compare outputs/base outputs/candidate
```

Comparison requires matching workload, hardware metadata and model settings.
Errors, over 10% throughput loss, over 15% TTFT p95 increase or over two percentage
points GSM8K loss fail the check. Missing or altered data fails closed. Repeat
noisy trials on the same hardware before drawing conclusions. Use `--allow-legacy`
only for exploratory inspection of historical files with missing provenance.
The tests include injected regressions and offline inspection of the 12 recorded
T4 rows. No new hardware measurements are implied.

## Laptop dry run

```bash
cd 02-vllm-benchmark
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:1b
OUT=outputs/laptop-01 DRY_RUN=1 PYTHON=.venv/bin/python ./run_all.sh
python plot.py --results outputs/laptop-01
```

## Free run on Kaggle (what produced the results below)

Kaggle notebook, accelerator **GPU T4 x2**, Internet on, this folder attached as a private
dataset. Cells: `pip install vllm` → copy the folder to `/kaggle/working/bench` →
`MODEL_SET=3b-t4 bash run_all.sh 2>&1 | tee run.log`. Run it with **Save Version → Save &
Run All (Commit)**: interactive sessions die when the browser disconnects, a commit runs on
Kaggle's side and keeps `/kaggle/working` as downloadable output. `SMOKE=1` first (~10 min).

## GPU day (RunPod, vLLM template)

```bash
git clone <this repo> && cd private-llm-platform/02-vllm-benchmark
pip install httpx tokenizers        # usually already present in the vLLM image
export HF_TOKEN=...                 # from RunPod Secrets
./run_all.sh                        # awq → gptq → bf16;  ./run_all.sh fp8  for the bonus
# Copy the new run directory to the laptop before terminating the pod.
```

## Results (Kaggle T4, Qwen2.5-3B-Instruct)

**Setup:** 1× Tesla T4 (16 GB, Turing, no bf16 → `--dtype half`), vLLM 0.34.0,
`--max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 128`. Workload: random
prompts of exactly 512 tokens, 256 output tokens (`ignore_eos`), streaming `/v1/completions`,
concurrency 1 / 8 / 32 / 64 with 32 / 64 / 256 / 512 requests. Quality: first 200 GSM8K test
questions, zero-shot CoT, greedy. 0 errors in all runs. Total runtime 52 min, cost $0.
Raw data: `results/<variant>/` (per-request JSON, vLLM `server.log`, `env.txt`),
`results/summary.csv`, tables in `results/report.md` (`python report.py`).

### Summary

| | AWQ INT4 | GPTQ INT4 | FP16 |
|---|---|---|---|
| Weights in GPU memory | 1.95 GiB | 1.95 GiB | 5.79 GiB |
| KV cache pool (tokens) | 292,864 | 292,864 | 180,224 |
| Max 4k-token requests that fit | 71.5 | 71.5 | 44.0 |
| c=1: output tok/s · TPOT p50 | 69.8 · 13.4 ms | 70.6 · 13.2 ms | 18.5 · 51.4 ms |
| c=8: output tok/s · TPOT p50 | 323.6 · 19.3 ms | 325.8 · 19.0 ms | 186.0 · 37.5 ms |
| c=32: output tok/s · TPOT p50 | 492.6 · 56.3 ms | 491.0 · 56.7 ms | 376.3 · 76.7 ms |
| c=64: output tok/s · TPOT p50 | 534.8 · 109.7 ms | 533.7 · 109.9 ms | 489.6 · 121.9 ms |
| c=64: TTFT p95 · ITL p95 | 8.2 s · 687 ms | 8.2 s · 690 ms | 7.7 s · 717 ms |
| GSM8K accuracy (n=200) | 82.0% | 77.5% | 82.5% |

GPU memory used was ~12.9 GB for every variant: vLLM reserves 90% of the GPU up front, so
"memory used" says nothing; the KV cache pool size in the vLLM log is the real number.

### Plots

| | |
|---|---|
| ![throughput](results/plots/throughput.png) | ![tpot](results/plots/tpot_p50.png) |
| ![ttft](results/plots/ttft_p95.png) | ![itl](results/plots/itl_p95.png) |

![gsm8k](results/plots/gsm8k_accuracy.png)

### Findings

1. **INT4 wins big at low load, little at high load.** At 1 user AWQ/GPTQ decode 3.8× faster
   than FP16 (decode is memory-bandwidth bound: 1.95 vs 5.79 GiB of weights read per token).
   At 64 users the gap is 1.09×: the batch is large enough that the GPU becomes compute
   bound, and INT4 weights must be dequantized on every step (no Marlin kernels on Turing).
2. **Smaller weights = more KV cache = more users.** INT4 frees 3.8 GiB, which becomes 63%
   more KV cache (293k vs 180k tokens), so 71 instead of 44 full-length (4k) requests fit.
   Checked by hand: Qwen2.5-3B uses 36 layers × 2 KV heads × 128 dims × 2 (K,V) × 2 bytes
   = 36 KB per token; 180k tokens × 36 KB ≈ 6.3 GiB = 13.5 GiB budget − 5.8 weights − ~1.4
   activations/CUDA graphs.
3. **Batching has a knee around 32.** Throughput grows 4.6× from 1 → 8 users but only 9%
   from 32 → 64, while per-user speed halves (56 → 110 ms/token). Beyond the knee, extra
   users only add latency.
4. **Capacity under an SLO.** With "≥ 20 tok/s per user" (TPOT ≤ 50 ms) one free T4 serves
   about 25-30 concurrent streams with AWQ and about 10-15 with FP16 (c=8 passes at 37 ms,
   c=32 fails at 77 ms).
5. **Tail latency explodes at 64.** ITL p95 jumps from ~44 ms (c=32) to ~690 ms (c=64):
   prefill of newly arriving 512-token prompts stalls the running streams. TTFT p95 reaches
   8 s because requests wait for a free slot and for prefill.
6. **Quality:** AWQ is within 0.5 points of FP16; GPTQ is 5 points lower. With n=200, the
   95% interval of one score is about ±5.4 points, so the GPTQ gap is a warning sign, not
   proof. A larger eval (full 1,319 questions) would settle it.

### Compared with the laptop (Week 1, Ollama)

Similar size class (3B, 4-bit), very different serving stacks:

| | Laptop: Ollama, llama3.2:3b Q4_K_M | Kaggle T4: vLLM, Qwen2.5-3B AWQ |
|---|---|---|
| 1 user: decode speed | ~24-26 tok/s | 70-75 tok/s (TPOT 13.4 ms) |
| 4 users (laptop `NUM_PARALLEL=4`) / 8 users (T4): total | 25.8 tok/s | 323.6 tok/s |
| Most concurrent streams measured | 8 (queueing above 4) | 64, 0 errors |

Different models and prompt sizes, so this is an order-of-magnitude comparison: a free
datacenter GPU with continuous batching gives ~3x the single-user speed and >10x the
multi-user throughput of the 8 GB laptop.

**Which variant would I deploy?** AWQ: same quality as FP16 within noise, 3.8× faster for a
single user, 63% more KV cache, and never slower than FP16 at any load. GPTQ has the same
speed but the lower GSM8K score makes it the riskier INT4 choice for this model.

### Open questions

- FP16 at c=1 (51 ms/token) is *slower per user* than FP16 at c=8 (37 ms). The smoke test
  measured 37 ms at c=1, and all 30 steady-state requests were ~51 ms, so it is not warm-up
  noise. Likely a poor batch-size-1 FP16 GEMM kernel choice on T4; not investigated.
- On the L40S (Ada, FP8 + Marlin kernels) the INT4 vs 16-bit gap at high load should look
  different; that is the reason to still do the 7B run later.
