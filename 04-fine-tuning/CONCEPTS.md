# Fine-tuning concepts (Week 4 Day 1)

Short reference notes. Numbers are for Llama-3.2-3B-Instruct, from
`python scripts/lora_math.py` (shapes from the model's `config.json`).

## Full fine-tuning vs LoRA vs QLoRA

| | Full fine-tuning | LoRA | QLoRA |
|---|---|---|---|
| What is trained | all 3.21 B weights | small adapter matrices next to frozen weights | same as LoRA |
| Base weights in memory | bf16, trained | bf16, frozen | **4-bit (NF4)**, frozen |
| Trainable params (r=16, all linear layers) | 3.21 B | 24.3 M (0.76%) | 24.3 M |
| Weights + grads + AdamW states | ~51 GB | ~7 GB | ~3 GB |
| GPU for this model (+ activations) | A100/H100 80 GB | 16-24 GB | free T4 16 GB |
| Output | a new 6.4 GB model | a ~49 MB adapter | a ~49 MB adapter |

- **Why full fine-tuning is expensive:** AdamW keeps, per trained weight, the bf16
  weight (2 B) + gradient (2 B) + an fp32 master copy (4 B) + two moment estimates
  (4 + 4 B) = 16 bytes. 3.21 B × 16 B ≈ 51 GB before any activations.
- **LoRA (Low-Rank Adaptation):** keep W frozen and learn the *change* as a product of two
  thin matrices: W' = W + (α/r)·B·A, with A of shape r×in and B of shape out×r. For one
  `q_proj` (3072×3072): 9.4 M weights for a full update, 98 K for r=16. B starts at zero,
  so training starts exactly from the base model.
- **QLoRA:** LoRA on top of a base stored in 4-bit NormalFloat (NF4). The base is
  de-quantized on the fly for each matmul; gradients flow through it into the bf16
  adapter only. Costs some speed, saves ~4x base memory. Paged optimizers avoid
  out-of-memory spikes.
- **Serving:** the adapter is a separate file. vLLM loads the base once and applies
  adapters per request (`--enable-lora --lora-modules name=path`), so one GPU can serve
  many fine-tunes. It can also be merged into the weights (W + BA) for a standalone model.

## Rank, alpha, target modules

- **rank r:** size of the adapter: how much the update can express. 8-16 is typical
  for a narrow task like ours; 64+ for teaching a lot of new behaviour. Higher r = more
  parameters and more risk of overfitting a small dataset.
- **alpha:** scaling of the update (α/r). A common default is α = r or α = 2r; changing r
  while keeping α/r the same keeps the learning-rate behaviour similar.
- **target modules:** which linear layers get adapters. Attention only (`q,v`): 2.3 M
  params at r=8. All linear layers (`q,k,v,o,gate,up,down`): 24.3 M at r=16. Including the
  MLP layers usually works better for learning a new output format; it is the QLoRA-paper
  and Unsloth default.

## Loss masking (train on completions only)

A training example is a chat: system prompt + user (the listing) + assistant (the JSON).
The loss should be computed **only on the assistant tokens**. Otherwise most of the
gradient goes into predicting the listing text itself (~250 of ~350 tokens), which teaches
the model to write listings, not to extract from them. In TRL this is
`assistant_only_loss` / a completion-only collator; in Unsloth `train_on_responses_only`.
Check it by decoding the tokens whose label is not -100.

## Overfitting

- Signs: training loss keeps falling while validation loss stops falling or rises; the
  model copies training-set phrasings or fills fields with values from training examples.
- Levers: fewer epochs (1-3), lower rank, LoRA dropout, more and more varied data, early
  stopping on validation loss, and a **test set that is never used for any decision**.
- Data leakage looks like overfitting's opposite: suspiciously good test scores. Here the
  risk is near-duplicate listings of the same building in train and test, hence the group
  split in `DATASET.md`.

## When to fine-tune vs use RAG

| Need | Use |
|---|---|
| Knowledge that changes, must be cited, or is large (laws, guides, policies) | **RAG** (Week 3) |
| A behaviour: output format, style, a narrow task, consistent JSON | **Fine-tuning** |
| Both: answers from documents *in* a strict format | RAG + a fine-tuned model |

- Fine-tuning does not reliably add facts: the model may half-remember them, cannot cite
  them, and they go stale. Updating knowledge = re-training.
- RAG cannot teach a skill: few-shot examples in the prompt help (our "base + RAG" variant
  retrieves similar labelled listings as examples), but cost prompt tokens on every call.
- Fine-tuning a small model for a narrow task can match a larger model at lower serving
  cost and latency: the business case behind self-hosting.
- Order of attempts: prompt engineering → few-shot / RAG → fine-tuning. Week 4 measures
  all three on the same test set.
