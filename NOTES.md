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

**Predictions (to measure when internet is better):**

| Model | Weights (predicted) | Tokens/s (predicted) | Tokens/s (measured) |
|---|---|---|---|
| llama3.2:3b (Q4_K_M) | 2.0 GB | 23.5 (measured) | 23.5 |
| llama3.2:3b-instruct-q8_0 | 3.2 GB | ~15 | |
| llama3.2:1b (Q8) | 1.2 GB | ~40 | |

**Questions:**
-