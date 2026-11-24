# Learning Log

## 2026-11-23 — Week 1, Day 1
**Goal:** Understand how LLMs generate text; measure TTFT and tokens/s with Ollama.

**Setup notes:**
- Homebrew, Python 3.12, Claude Code, Ollama installed
- Network issues: curl needed `-4` (IPv6 problem), DNS lookup failures during downloads
- llama3.2:3b mixes languages in Turkish (answered partly in Spanish), fine in English
- Model claimed it "continuously learns": wrong, weights are frozen during inference

**Learned today:**
- Token: Models read text as tokens, not words. Same sentence: EN 35, TR 40 tokens → Turkish is slower and more expensive.
- Chat template: Ollama wraps my message with special tokens (<|start_header_id|>, <|eot_id|>) + a hidden system line. ~23 extra tokens per request.
- Without template (raw): model doesn't follow instructions, just continues the text and never stops (done_reason: length instead of stop).

**Questions:**
-