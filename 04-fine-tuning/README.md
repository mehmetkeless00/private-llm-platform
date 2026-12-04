# 04 — Fine-tuning

QLoRA fine-tuning of a small instruct model on a real-estate task (listing description →
structured JSON), evaluated against the base model and a RAG baseline, and served as a
LoRA adapter with vLLM.

Status: Day 2 done. Dataset chosen ([`DATASET.md`](DATASET.md)): UCI *Apartment for Rent
Classified*, 99,492 US rental listings, CC BY 4.0. Base model: `Llama-3.2-3B-Instruct`
(same family as the local Ollama model). Concepts and memory math:
[`CONCEPTS.md`](CONCEPTS.md). Data prepared (3,000 / 300 / 200) and zero-shot baseline
measured (below). Next: Day 3, training pipeline dry run and the base + RAG variant.

## Task

Listing title + body → JSON with `bedrooms`, `bathrooms`, `square_feet`,
`price_usd_month`, `pets_allowed`, `city`, `state`; `null` for anything the text does not
state. Scored per field on a held-out test set of 200 listings: base model vs base + RAG
(similar labelled listings as few-shot examples) vs fine-tuned adapter.

## Files

| File | What it does |
|---|---|
| `DATASET.md` | Source, license, task and label rule, data findings, split plan, limitations |
| `CONCEPTS.md` | Full FT vs LoRA vs QLoRA, rank/alpha/targets, loss masking, overfitting, fine-tune vs RAG |
| `scripts/download_data.sh` | Download + checksum the UCI zip into `data/raw/` (git-ignored) |
| `scripts/inspect_uci.py` | Is each label actually stated in the text? Duplicates, lengths, sources |
| `scripts/lora_math.py` | Trainable params and GPU memory for full FT / LoRA / QLoRA of Llama-3.2-3B |
| `extraction/labels.py` | Silver labels: column value only if the text states it (rules in `DATASET.md`) |
| `extraction/prompt.py` | System prompt + chat messages, shared by data prep, eval and training |
| `extraction/metrics.py` | JSON parsing, per-field outcomes, precision / recall / F1, hallucination rate |
| `scripts/prepare_data.py` | Raw CSV → `data/{train,val,test}.jsonl` (group split, seed 42) + `results/data_stats.json` |
| `scripts/eval_extraction.py` | Score any OpenAI-compatible endpoint → `results/<label>.json` + `results/summary.csv` |
| `scripts/analyze_errors.py` | Outcome table per field, most common hallucinated values, failure examples; compares runs |
| `tests/` | Label rules and metric edge cases (`pytest`) |

```bash
cd 04-fine-tuning
./scripts/download_data.sh
python3 scripts/inspect_uci.py data/raw/apartments_for_rent_classified_100K.csv
python3 scripts/lora_math.py --rank 16          # 24.3 M trainable params, QLoRA ~2.7 GB

python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/python scripts/prepare_data.py        # 3000 / 300 / 200 examples
.venv/bin/python scripts/eval_extraction.py --label baseline              # Ollama llama3.2:3b
.venv/bin/python scripts/eval_extraction.py --label baseline-json-mode --json-mode
.venv/bin/python scripts/analyze_errors.py baseline baseline-json-mode --field state
.venv/bin/pytest -q
```

## Key numbers so far

| Llama-3.2-3B, r=16, all linear layers | Value |
|---|---|
| Trainable params | 24.3 M of 3.21 B (0.76%) |
| Adapter size (bf16) | ~49 MB |
| Weights + grads + optimizer: full FT / LoRA / QLoRA | 51.4 / 6.8 / 2.7 GB |
| Labels stated in the listing text | bedrooms 74%, city 73%, sq ft 48%, price 29%, baths 27% |

## Baseline (Day 2): zero-shot `llama3.2:3b` via Ollama, 200 test listings

`results/baseline.json`, `results/baseline-json-mode.json`, `results/summary.csv`.
Temperature 0, same system prompt as training. Precision = correct / values given,
recall = correct / values stated, hallucination rate = values given where the text states
none / fields with a null label.

| Metric | Prompt only | + `response_format: json_object` |
|---|---|---|
| JSON parseable | 98.5% | 100% |
| JSON with nothing around it | 85% (rest wrapped in ``` fences) | 100% |
| Micro precision / recall / F1 | 0.54 / 0.89 / 0.67 | 0.54 / 0.90 / 0.67 |
| **Hallucination rate** | **46%** | **47%** |
| All 7 fields correct | 4.5% | 4.0% |
| Seconds per listing (M-series CPU/Metal, 8 GB) | 3.1 | 3.1 |

| F1 per field (prompt only) | bedrooms | bathrooms | sq ft | price | pets | city | state |
|---|---|---|---|---|---|---|---|
| baseline | 0.79 | 0.72 | 0.86 | 0.61 | **0.14** | 0.83 | 0.65 |

**What goes wrong** (`scripts/analyze_errors.py baseline --field <field>`): recall is high
(the model finds stated facts), precision is low (it also fills fields the text does not
state). Of the hallucinations:

- `pets_allowed` 165 of 179 null labels filled, mostly `"cats_and_dogs"`; in 66 of them the
  text has no pet word at all. The rest stretch "Pet friendly" or "Dog OK!" into a class.
- `state` 71: in 66 the code is not in the text; the model infers it from the city
  (Englewood → CO). Often true in the world, but not stated, so not allowed by the task.
- `bedrooms` 52: almost all come from building-level options ("1 or 2 beds") where the
  prompt says null; a few are label misses (a 5-bed listing that also says "two beds
  downstairs and three beds upstairs" got a null label).
- `bathrooms` 29: in 17 the text never mentions a bathroom.

**Takeaways:** JSON mode fixes the *format* (fences) but not the *content*: hallucination
is unchanged. The prompt already says "use null if not stated" and the 3B model
ignores it; this is the behaviour fine-tuning should change (target: hallucination rate
well below 46% without losing the 0.89 recall). Part of the measured hallucination is
silver-label strictness (examples above), so the true error is somewhat lower and a perfect
score is not reachable on these labels; base, RAG and fine-tuned are scored on the same
labels, so the comparison stays fair.
