# Benchmark plan: vLLM, BF16 vs AWQ vs GPTQ

The GPU day costs money per second, so every decision is made here, in advance.
On the day we only run `run_all.sh` (written and dry-run locally on Week 2, Day 2).

## Question

For a 7B instruct model served with vLLM on one GPU, how do **INT4 weight-only
quantization methods (AWQ, GPTQ)** compare with **BF16** on latency, throughput, memory
and answer quality, at different numbers of concurrent users? Which one would I deploy?

## Model

Qwen2.5-7B-Instruct: official checkpoints for all three variants from the same team,
Apache-2.0, not gated. Sizes verified on Hugging Face (2026-12-03):

| Variant | Hugging Face repo | Weights on disk |
|---|---|---|
| BF16 (baseline) | `Qwen/Qwen2.5-7B-Instruct` | 15.23 GB |
| AWQ, 4-bit, group 128 | `Qwen/Qwen2.5-7B-Instruct-AWQ` | 5.57 GB |
| GPTQ, 4-bit | `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` | 5.58 GB |
| *Bonus:* FP8 (online) | BF16 repo + `--quantization fp8` | (~8 GB in memory) |

INT4 files are larger than 7.6B × 0.5 bytes because the embedding and LM head
(2 × 152,064 × 3,584 ≈ 1.09B params) stay in 16-bit (~2.2 GB).

Architecture (from `config.json`): 28 layers, 4 KV heads, head dim 128 →
**KV cache ≈ 2 × 28 × 4 × 128 × 2 bytes ≈ 56 KB per token** (BF16 KV cache).

## Hardware

**One 48 GB GPU, preferably L40S** (Ada: native FP8 for the bonus run). Fallback: A6000
(no FP8 bonus). Why not 24 GB: BF16 leaves only ~5 GB for KV cache there (~43 sequences
of 2K tokens), so concurrency 64 would queue for BF16 only and the comparison would be
unfair. Check the current price before starting.

## Fixed server settings (same for every variant)

```bash
vllm serve <repo> \
  --max-model-len 4096 \           # enough for 512-token prompts + 256 output; avoids startup OOM
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 128 \             # above the highest tested concurrency (64)
  --seed 0
```

- Quantization method is read from each checkpoint's config; we log which kernel vLLM
  picked (expected: `awq_marlin`, `gptq_marlin`).
- Prefix caching stays at vLLM's default; the random workload has no shared prefixes.
- Record: vLLM version, GPU model, driver/CUDA (`nvidia-smi`), and the startup log lines
  with **KV cache size (tokens)** and **maximum concurrency**.

## Workload

`vllm bench serve` with random prompts (no dataset download, exact lengths):

| Setting | Value | Why |
|---|---|---|
| Input / output length | 512 / 256 tokens | chat-like request |
| Concurrency (`--max-concurrency`) | 1, 8, 32, 64 | one user → busy service |
| Requests per level | max(32, 8 × concurrency) | enough samples for p95 |
| Request rate | unlimited (closed loop) | measures capacity at fixed concurrency |
| Warm-up | 1 short request after each server start | exclude cold start |

Exact flags are checked with `vllm bench serve --help` during the Day 2 dry run.

## Metrics

| Metric | Meaning | Source |
|---|---|---|
| TTFT p50 / p95 | wait until the first token (prefill + queueing) | `vllm bench serve` |
| TPOT p50 / p95 | time per output token after the first (decode speed per user) | same |
| ITL p95 | gap between two tokens (stream smoothness) | same |
| Output tokens/s | total throughput of the server | same |
| Requests/s | total requests completed per second | same |
| E2E latency p50 / p95 | full request time | same |
| GPU memory, KV cache tokens | memory used, capacity left for sequences | `nvidia-smi`, vLLM startup log |
| GSM8K accuracy (200 samples) | quality check: does INT4 hurt reasoning? | `lm-eval`, same 200 questions for all |

## Hypotheses (written before measuring)

1. **Single user (concurrency 1):** AWQ and GPTQ decode faster (lower TPOT) than BF16,
   because decode is memory-bandwidth bound and they read ~3x fewer weight bytes.
2. **Many users (concurrency 64):** the gap shrinks or reverses. Large batches make the
   step compute-bound, and INT4 pays for de-quantizing weights.
3. **KV capacity:** 48 GB × 0.90 = 43.2 GB. BF16: 43.2 − 15.2 − ~2 ≈ 26 GB of KV ≈ 460K
   tokens. INT4: 43.2 − 5.6 − ~2 ≈ 35 GB ≈ 630K tokens (~1.4x). On 48 GB this does not
   limit concurrency 64 (64 × 768 tokens ≈ 50K), so differences come from compute.
4. **Quality:** AWQ and GPTQ within ~1-3 points of BF16 on GSM8K.
5. **AWQ vs GPTQ:** similar speed with Marlin kernels; small quality differences.

## Order of the GPU day (runbook)

Target: **≤ 3 hours of pod time**, hard stop at 4 hours.

1. Start pod (vLLM template), set `HF_TOKEN` from RunPod Secrets, record environment.
2. Download all three checkpoints in parallel while the first server starts (~27 GB).
3. For each variant: AWQ → GPTQ → BF16 (cheapest first, so a failure costs less):
   start server → wait for `/health` → warm-up → bench at 1, 8, 32, 64 →
   GSM8K 200 → save logs → stop server.
4. If time is left: FP8 bonus, then `--enable-prefix-caching` on/off with a shared prefix.
5. Copy `results/` to the laptop (`scp` / `runpodctl`), check files open.
6. **Terminate the pod.** Check the RunPod dashboard shows nothing running. Log the cost
   in `NOTES.md`.

## Output files

```
results/<variant>/env.txt            vLLM version, nvidia-smi, server flags
results/<variant>/server.log         full vLLM log (kernel choice, KV cache size)
results/<variant>/bench_c<N>.json    raw `vllm bench serve` result per concurrency
results/<variant>/gsm8k.json         lm-eval output
results/summary.csv                  one row per variant × concurrency (collector script)
```

## Known risks

| Risk | Mitigation |
|---|---|
| Startup OOM ("KV cache too small") | `--max-model-len 4096` set explicitly; lower to 2048 if needed |
| Slow model download | download all three at pod start in parallel; INT4 first |
| Flag changed between vLLM versions | dry run on Day 2; pin the vLLM version of the RunPod template |
| Forgotten running pod | terminate checklist above; check dashboard; budget alert in RunPod |
| Noisy numbers | same pod, same settings, warm-up, ≥ 32 requests per level |

## Not in scope

Multi-GPU (tensor parallel), speculative decoding, long-context (32K) runs, other
engines (TGI, SGLang). Possible follow-ups in the final "next steps".
