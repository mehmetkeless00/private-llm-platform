# 04 — Fine-tuning

QLoRA fine-tuning of a small instruct model on a real-estate task (listing description →
structured JSON), evaluated against the base model and a RAG baseline, and served as a
LoRA adapter with vLLM.

Status: done. Dataset ([`DATASET.md`](DATASET.md)): UCI *Apartment for Rent Classified*,
99,492 US rental listings, CC BY 4.0. Base model: `Llama-3.2-3B-Instruct` (same family as
the local Ollama model). Concepts and memory math: [`CONCEPTS.md`](CONCEPTS.md).

**Result (200 held-out listings, all served by the same vLLM on a T4):** QLoRA r=16 raised
micro F1 from 0.67 (zero-shot) and 0.79 (5 retrieved examples) to **0.975**, and cut the
hallucination rate (a value for a field the text does not state) from 45% and 24% to
**1.4%**. Trained in 94 min on a free Kaggle T4 with 4.4 GB peak GPU memory; cost $0.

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
| `extraction/fewshot.py` | Base + RAG: BM25 search over train listings → few-shot examples |
| `extraction/results.py` | Save a run to `results/<label>.json` + one row per label in `summary.csv` |
| `scripts/train.py` | LoRA / QLoRA SFT (TRL + PEFT), loss mask check, adapter + loss log |
| `scripts/rescore.py` | Re-score saved answers after a label fix, without calling the model |
| `gpu/run_gpu_day.sh` | GPU day: setup → train → vLLM `--enable-lora` → 3 evals → `.tgz`; `DRY_RUN=1` on the laptop |
| `scripts/report.py` | Markdown tables (runs side by side, F1 per field, training run) from saved results |
| `scripts/merge_adapter.py` | Merge the LoRA adapter into the base (plain safetensors) + restore the RoPE keys Ollama reads |
| `scripts/ollama_import.sh` | Import a merged model into Ollama with the chat template of `llama3.2:3b` |
| `gpu/KAGGLE.md`, `gpu/make_kaggle_bundle.sh` | Kaggle T4 runbook; zip of the tracked files for a private Kaggle dataset |
| `scripts/plot.py` | `loss <run>`: train/val loss curve; `compare <labels>`: F1 per field + hallucination → `results/plots/` |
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
.venv/bin/python scripts/eval_extraction.py --label base-rag-3shot --fewshot 3
.venv/bin/python scripts/analyze_errors.py baseline baseline-json-mode --field state
.venv/bin/pytest -q
```

## Key numbers (memory estimates from `scripts/lora_math.py`)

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

## Base + RAG (Day 3): 3 similar labelled train listings as few-shot examples

`extraction/fewshot.py` finds the 3 most similar train listings (BM25 over words, digits
removed) and puts them before the test listing as earlier user/assistant turns. Same model,
same prompt, same 200 test listings (`results/base-rag-3shot.json`).

| Metric | Zero-shot | + 3 retrieved examples |
|---|---|---|
| Micro precision / recall / F1 | 0.54 / 0.89 / 0.67 | 0.67 / 0.87 / **0.76** |
| **Hallucination rate** | 46% | **25%** |
| All 7 fields correct | 4.5% | **23%** |
| JSON with nothing around it | 85% | 99.5% |
| Prompt tokens (p50) / seconds per listing | ~420 / 3.1 | ~1,200 / 6.2 |

| F1 per field | bedrooms | bathrooms | sq ft | price | pets | city | state |
|---|---|---|---|---|---|---|---|
| zero-shot | 0.79 | 0.73 | 0.86 | 0.61 | 0.14 | 0.83 | 0.65 |
| base + RAG | 0.85 | 0.77 | 0.89 | 0.63 | 0.31 | 0.83 | 0.80 |

Examples teach what instructions could not: state hallucinations fell from 71 to 18 and
pets from 165 to 90 once the model *saw* listings where those fields stay null. The cost is
a 3x longer prompt (2x slower here, and more KV cache per request on a server). This is the
bar the fine-tuned model has to beat: the same behaviour without the extra prompt.

### How many examples? (k = 1, 3, 5)

Same 200 listings, `--fewshot 1/3/5` (`results/base-rag-{1,3,5}shot.json`).

| | zero-shot | k = 1 | k = 3 | k = 5 |
|---|---|---|---|---|
| Micro F1 | 0.67 | 0.746 | 0.757 | **0.782** |
| Hallucination rate | 46% | 27.6% | 25.0% | **23.5%** |
| All 7 fields correct | 4.5% | 19.5% | 23.0% | **28.5%** |
| Seconds per listing | 3.1 | 3.9 | 6.2 | 8.2 |
| F1 pets / price | 0.14 / 0.61 | 0.31 / 0.59 | 0.31 / 0.63 | 0.30 / 0.71 |

- The first example does most of the work: hallucination 46% → 28% for +0.8 s.
- More examples keep helping, but slowly, and latency grows with every example (prefill of a
  longer prompt). k = 5 is the strongest prompt-only baseline: F1 0.78 at 2.7x the latency.
- `pets_allowed` stays at F1 ≈ 0.30 for every k: more examples do not teach the model to
  leave it null. This is the field to watch in the fine-tuned results.

## Training setup (Day 3)

One code path for laptop and GPU: TRL `SFTTrainer` + PEFT (`scripts/train.py`); the GPU run
only adds `--qlora` (4-bit NF4 base weights via bitsandbytes). Unsloth would train faster,
but it is a second code path that can only be tested on a GPU; here the exact code that
runs on the paid GPU has already run on the laptop.

| Setting | Value | Why |
|---|---|---|
| Base model | `unsloth/Llama-3.2-3B-Instruct` | Same weights as meta-llama, not gated |
| Method | QLoRA: NF4 4-bit base + double quant, 16-bit compute | ~3 GB weights: fits a free T4 |
| LoRA | r=16, alpha=32, dropout 0.05, all linear layers | 24.3 M params (0.76%) |
| Data format | prompt (system + user) / completion (assistant JSON) | TRL masks the prompt from the loss |
| Optimizer | paged AdamW 8-bit, lr 2e-4, cosine, 5% warmup | Standard QLoRA recipe |
| Batch | 8 x 2 accumulation = 16, max length 1024 | Longest example is 608 tokens |
| Epochs | 2 (~375 steps), eval loss every 25 steps | Watch val loss for overfitting |

**Loss mask check:** before training, `train.py` takes a real batch and prints which tokens
carry loss. If more than half do, the prompt is not masked and it stops.

**Laptop dry run** (`DRY_RUN=1 bash gpu/run_gpu_day.sh`, SmolLM2-135M on CPU, 32 examples,
6 steps, ~1 min): loss mask 10.4% of tokens (the JSON + end token only), train loss
0.62 → 0.33, val loss 0.36 → 0.28, adapter saved (r=16, all 7 linear layers, 19 MB in
fp32), loss plot, 2 evals against Ollama, comparison plot and `.tgz` all produced. Not
covered: vLLM with `--enable-lora` (no vLLM on macOS) and 4-bit QLoRA (needs CUDA).
Apple MPS stalled after the first batch, so the dry run uses `--cpu`.

### GPU day (Day 4)

Free Kaggle T4 first: step-by-step in [gpu/KAGGLE.md](gpu/KAGGLE.md) (the folder is
uploaded as a private dataset with `gpu/make_kaggle_bundle.sh`, the venvs live in `/tmp`).
On a RunPod pod or any Linux + CUDA machine:

```bash
git clone <repo> && cd private-llm-platform/04-fine-tuning
export HF_REPO=<user>/listings-lora HF_TOKEN=...   # optional, write token, only to push
SMOKE=1 bash gpu/run_gpu_day.sh                   # ~15 min: 10 QLoRA steps, 5-listing evals
bash gpu/run_gpu_day.sh                           # setup, train, serve, eval, pack
# then download gpu-day-llama3b-r16.tgz and STOP the GPU
```

## Results (Days 4-5): base vs base + RAG vs fine-tuned

Kaggle notebook, 2 x T4 (one used), 2 h 25 min end to end: setup, QLoRA training, vLLM with
`--enable-lora`, three evals, merge. Raw files: `results/train-llama3b-r16.{json,log}`,
`results/{base-vllm,base-rag-3shot-vllm,base-rag-5shot-vllm,finetuned-llama3b-r16}.json`,
`results/vllm-llama3b-r16.log`, `results/summary.csv`. Tables below from `scripts/report.py`.

| Training run | llama3b-r16 |
|---|---|
| Device / dtype | T4 (cuda) / float16 |
| Train / val examples | 3000 / 300 |
| Optimizer steps | 375 (2 epochs) |
| Training time | 93.8 min |
| Peak GPU memory | 4.36 GB (2.7 GB estimated without activations) |
| Tokens with loss | 10.6% (the JSON answer only) |
| Train loss first / last | 0.129 / 0.008 |
| Val loss first / lowest (step) / last | 0.0315 / 0.0083 (376) / 0.0083 |

![loss](results/plots/loss-llama3b-r16.png)

**No overfitting:** validation loss falls until the last step and stays with the training
loss. A third epoch might still help a little; not needed at this score.

|  | base | base + RAG 3-shot | base + RAG 5-shot | **fine-tuned** |
|---|---|---|---|---|
| Micro precision | 0.54 | 0.68 | 0.69 | **0.98** |
| Micro recall | 0.87 | 0.89 | 0.92 | **0.97** |
| Micro F1 | 0.667 | 0.769 | 0.792 | **0.975** |
| Hallucination rate | 44.9% | 24.7% | 23.7% | **1.4%** |
| All 7 fields correct | 10.0% | 26.0% | 31.0% | **88.0%** |
| JSON parseable / strict | 95.5% / 85.5% | 100% / 99.5% | 100% / 100% | 100% / 100% |
| Seconds per listing (1 request at a time) | 2.68 | 2.36 | 2.96 | 3.45 |

| F1 per field | bedrooms | bathrooms | square_feet | price_usd_month | pets_allowed | city | state |
|---|---|---|---|---|---|---|---|
| base | 0.71 | 0.70 | 0.85 | 0.58 | 0.18 | 0.81 | 0.64 |
| base + RAG 3-shot | 0.84 | 0.75 | 0.91 | 0.68 | 0.31 | 0.84 | 0.82 |
| base + RAG 5-shot | 0.85 | 0.85 | 0.92 | 0.72 | 0.31 | 0.84 | 0.84 |
| **fine-tuned** | **0.99** | **0.97** | **1.00** | **0.99** | **0.98** | **0.94** | **0.98** |

![compare](results/plots/compare.png)

The vLLM base numbers match the laptop's Ollama baseline (F1 0.667 vs 0.67, hallucination
45% vs 46%), so the 4-bit Ollama model and the fp16 vLLM model behave the same on this task.

**What changed:**
- **Precision, not recall.** The base model already finds stated values (recall 0.87); its
  problem is inventing values for fields the text does not state. Examples in the prompt
  reduce that by half and then plateau; fine-tuning nearly removes it (precision 0.54 → 0.98).
- **`pets_allowed`: 0.18 → 0.98.** The field prompting never fixed (F1 ≈ 0.31 for k = 1, 3,
  5). Its labelling convention (`cats` / `dogs` / `cats_and_dogs` / `no`, `null` when only
  "pet friendly") is specific to this dataset: 5 examples show a few cases, 3,000 show the
  whole distribution.
- **Shorter prompt, same behaviour.** The fine-tuned model gets the zero-shot prompt; the
  behaviour lives in 24 M adapter weights instead of 5 examples per request.

**Latency.** The fine-tuned model was the slowest per request (3.45 s vs 2.96 s for
5-shot), although its prompt is much shorter. Answer lengths are the same (137 vs 139
characters), so the gap is per decoded token: on a GPU the prefill of a long prompt is
cheap (parallel, compute-bound) and decode dominates; an *unmerged* LoRA adds two small
matmuls to every linear layer at every decode step (memory-bound at batch 1). For a
single task, merge the adapter (`merge` step) and the overhead disappears; for many tasks
or tenants on one GPU, keep vLLM multi-LoRA and accept it. On the laptop the trade-off is
reversed: Ollama on Metal pays heavily for prefill (5-shot 8.2 s vs zero-shot 3.1 s).

**Error analysis** (`scripts/analyze_errors.py finetuned-llama3b-r16 --field city`): 23
field errors in 1,400 field decisions; `city` is the weakest field (F1 0.94: 9 missed,
6 invented, 1 wrong). The remaining errors are mostly the *labels'* limits, not the model's:
- Gold `null`, model `Cary`: the text says "Apartment Homes in Cary, North Carolina".
  Gold `null`, model `Clearfield`: "Apartment for rent in Clearfield." The labelling rule
  (column value kept only if found in the text) missed both; the model is right.
- Gold `Hyattsville`, model `null`: the text names Hyattsville only as a nearby metro stop
  next to Silver Spring and Washington, D.C. Ambiguous even for a person.
- Gold `Rockaway`, model `Rockaway Township`: the text's own name for the place.

So the score is close to the ceiling of this test set; the next gain would come from
cleaner labels (a manual pass over the 200 test listings), not from more training.

**Not done:** pushing the adapter to the Hugging Face Hub (no token was set on Kaggle;
the adapter is kept locally in `adapters/llama3b-r16/`, git-ignored), and the Ollama import
of the merged model (6.4 GB fp16 download; the laptop's disk could not take it).

## Cost

| Run | GPU | Time | Spend |
|---|---|---|---|
| Full run | Kaggle T4 | 2 h 25 min | $0 |

Kaggle gives 30 free GPU hours per week. On a rented T4-class card the same 2.5 h would
cost roughly 1 USD.

## Fine-tuned model in local Ollama (bonus, prepared, not run)

Ollama 0.40 refuses LoRA adapters (`Error: LoRA adapters are no longer supported`), so the
GPU script merges the adapter into the base (`merge` step, `merged/<run>/`, ~6.4 GB fp16 for
3B, too big for the 8 GB laptop's RAM). On the laptop (needs ~9 GB free disk while importing):

```bash
bash scripts/ollama_import.sh merged/llama3b-r16 listings-ft                 # fp16
QUANT=int4 bash scripts/ollama_import.sh merged/llama3b-r16 listings-ft-int4 # ~2 GB
.venv/bin/python scripts/eval_extraction.py --model listings-ft-int4 --label finetuned-ollama
```

Tested with the dry-run SmolLM2 adapter; two traps found:

- **RoPE keys.** transformers 5 saves RoPE settings as `rope_parameters`; Ollama's importer
  still reads `rope_theta` / `rope_scaling` and silently uses theta 10,000 without them. The
  merged model then wrote prose instead of JSON while the same weights in PyTorch wrote JSON.
  Llama 3.2 would lose theta 500,000 *and* its `llama3` scaling. `merge_adapter.py` writes
  both forms; after the fix, Ollama and PyTorch gave identical greedy answers on 5/5 listings.
- **Chat template.** Ollama only guesses a template from `tokenizer_config.json` (transformers
  5 writes it to `chat_template.jinja`) and falls back to raw completion. `ollama_import.sh`
  writes the template explicitly, copied from `llama3.2:3b`, so the prompt format is exactly
  the baseline's.

Checked as well: no train/serve tokenizer skew. transformers 5 drops SmolLM2's `Digits`
pre-tokenizer when *saving*, but the token ids it produced in training match the original
`tokenizer.json` for both SmolLM2 and Llama 3.2 (vLLM uses the original file).

The three variants are evaluated on the same vLLM server (fp16 base, same test set), so the
comparison does not mix Ollama's 4-bit model with vLLM's 16-bit one.
