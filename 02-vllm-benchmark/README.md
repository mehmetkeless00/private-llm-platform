# 02 — vLLM Benchmark

vLLM on a rented GPU: latency, throughput, memory and quality of BF16 vs AWQ vs GPTQ
for Qwen2.5-7B-Instruct. The full design (question, hypotheses, settings, runbook) is in
[`BENCHMARK_PLAN.md`](BENCHMARK_PLAN.md).

Status: pipeline written and dry-run on the laptop against Ollama. GPU run: Week 2, Day 3.

## Files

| File | What it does |
|---|---|
| `run_all.sh` | Per variant: start `vllm serve` → wait for `/health` → `bench.py` → `gsm8k_eval.py` → stop. `DRY_RUN=1` runs everything against local Ollama instead |
| `bench.py` | Streaming load test on `/v1/completions`: exact-length random prompts, TTFT / TPOT / ITL / E2E percentiles, throughput, per concurrency level |
| `gsm8k_eval.py` | Quality check: first 200 GSM8K test questions, zero-shot CoT, greedy |
| `collect.py` | `results/<variant>/*.json` + vLLM log (KV cache size) → `results/summary.csv` |
| `plot.py` | `summary.csv` → `results/plots/*.png` (`--fake` to test without data) |
| `data/gsm8k_test_200.jsonl` | Fixed question set (openai/gsm8k, MIT) |

Why our own scripts instead of `vllm bench serve` + `lm-eval`: both need PyTorch and vLLM,
which do not install sensibly on the 8 GB Mac, so they could not be dry-run before paying
for GPU time. Our scripts only need `httpx` + `tokenizers` and run unchanged against Ollama
and vLLM. If time allows on the GPU day, `vllm bench serve` is run once as a cross-check.

## Laptop dry run

```bash
cd 02-vllm-benchmark
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:1b
DRY_RUN=1 PYTHON=.venv/bin/python ./run_all.sh     # → results-dryrun/ (git-ignored)
python plot.py --results results-dryrun
```

## GPU day (RunPod, vLLM template)

```bash
git clone <this repo> && cd private-llm-platform/02-vllm-benchmark
pip install httpx tokenizers        # usually already present in the vLLM image
export HF_TOKEN=...                 # from RunPod Secrets
./run_all.sh                        # awq → gptq → bf16;  ./run_all.sh fp8  for the bonus
# copy results/ to the laptop, then TERMINATE THE POD; plot on the laptop:
python plot.py
```

## Results

*Pending the GPU run.*
