# 04 — Fine-tuning

QLoRA fine-tuning of a small instruct model on a real-estate task (listing description →
structured JSON), evaluated against the base model and a RAG baseline, and served as a
LoRA adapter with vLLM.

Status: Day 1 done. Dataset chosen ([`DATASET.md`](DATASET.md)): UCI *Apartment for Rent
Classified*, 99,492 US rental listings, CC BY 4.0. Base model: `Llama-3.2-3B-Instruct`
(same family as the local Ollama model). Concepts and memory math:
[`CONCEPTS.md`](CONCEPTS.md). Next: Day 2, dataset preparation and baseline.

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

```bash
cd 04-fine-tuning
./scripts/download_data.sh
python3 scripts/inspect_uci.py data/raw/apartments_for_rent_classified_100K.csv
python3 scripts/lora_math.py --rank 16          # 24.3 M trainable params, QLoRA ~2.7 GB
```

## Key numbers so far

| Llama-3.2-3B, r=16, all linear layers | Value |
|---|---|
| Trainable params | 24.3 M of 3.21 B (0.76%) |
| Adapter size (bf16) | ~49 MB |
| Weights + grads + optimizer: full FT / LoRA / QLoRA | 51.4 / 6.8 / 2.7 GB |
| Labels stated in the listing text | bedrooms 74%, city 73%, sq ft 48%, price 29%, baths 27% |
