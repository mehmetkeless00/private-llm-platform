"""LoRA / QLoRA fine-tuning of an instruct model on data/train.jsonl (TRL SFTTrainer + PEFT).

GPU day (QLoRA, Llama-3.2-3B):
    python scripts/train.py --qlora --run-name llama3b-r16
Laptop dry run (tiny model, a few steps, CPU: Apple MPS stalled in testing), to catch bugs:
    python scripts/train.py --cpu --model HuggingFaceTB/SmolLM2-135M-Instruct --run-name dryrun \\
        --max-steps 10 --limit-train 64 --limit-val 16 --batch 2 --grad-accum 2 --eval-steps 5

The same code runs in both places; only --qlora (4-bit base weights, needs CUDA) differs.
Loss masking: examples are given as prompt (system + user) / completion (assistant JSON),
so TRL computes the loss on the JSON answer only. The script checks this on a real batch
before training and prints the share of tokens that carry loss (~11% on this data).
Outputs: the adapter in adapters/<run-name>/, the loss log in results/train-<run-name>.json
($RESULTS_DIR overrides results/).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.metrics import score_example  # noqa: E402
from extraction.results import RESULTS  # noqa: E402


def load_split(name: str, limit: int) -> Dataset:
    rows = [json.loads(x) for x in (ROOT / f"data/{name}.jsonl").read_text().splitlines()]
    rows = rows[:limit] if limit else rows
    # prompt-completion format -> TRL masks the prompt out of the loss
    return Dataset.from_list(
        [{"prompt": r["messages"][:-1], "completion": r["messages"][-1:]} for r in rows]
    )


def device_and_dtype(force_cpu: bool) -> tuple[str, torch.dtype]:
    if force_cpu:
        return "cpu", torch.float32
    if torch.cuda.is_available():
        # T4 (compute capability 7.5) has no bf16 -> fp16; A100/L4/L40S/H100 -> bf16.
        # including_emulation=False: the default answers True on a T4 (bf16 emulated, slow)
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        return "cuda", torch.bfloat16 if bf16 else torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32  # fp16 training on MPS is unstable; tiny model anyway
    return "cpu", torch.float32


def check_loss_mask(trainer: SFTTrainer, tokenizer) -> float:
    """Take one real training batch and show which tokens carry loss (label != -100)."""
    batch = next(iter(trainer.get_train_dataloader()))
    labels = batch["labels"]
    real = batch["attention_mask"].bool()
    trained = labels != -100
    share = trained.sum().item() / real.sum().item()
    first = labels[0][trained[0]]
    print(f"loss mask check: {share:.1%} of real tokens carry loss; first example trains on:")
    print("   ", repr(tokenizer.decode(first)))
    if share > 0.5:
        sys.exit("loss mask looks wrong: most tokens train (prompt not masked)")
    return share


@torch.no_grad()
def sample_answers(model, tokenizer, ds: Dataset, n: int) -> list[dict]:
    """Generate for n val examples with the trained model, scored like the eval script.
    On the dry run (135M model) the answers are expected to be poor: this only proves
    that generation + parsing work end to end."""
    model.eval()
    out = []
    for ex in ds.select(range(min(n, len(ds)))):
        ids = tokenizer.apply_chat_template(
            ex["prompt"], add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        gen = model.generate(**ids, max_new_tokens=120, do_sample=False)
        answer = tokenizer.decode(gen[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        gold = json.loads(ex["completion"][0]["content"])
        s = score_example(gold, answer)
        out.append({"answer": answer, "json_valid": s["json_valid"], "fields": s["fields"]})
        print(f"  sample: json_valid={s['json_valid']}  {answer[:150]!r}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="unsloth/Llama-3.2-3B-Instruct")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--qlora", action="store_true", help="4-bit NF4 base weights (CUDA only)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs if > 0")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--eval-steps", type=int, default=25)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--samples", type=int, default=3, help="val answers to generate at the end")
    ap.add_argument("--push-to-hub", metavar="REPO", help="private HF repo; needs HF_TOKEN env")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true", help="laptop dry run: MPS stalled in testing")
    args = ap.parse_args()

    device, dtype = device_and_dtype(args.cpu)
    print(f"device={device} dtype={dtype} model={args.model} qlora={args.qlora}")
    if args.qlora and device != "cuda":
        sys.exit("--qlora needs a CUDA GPU (bitsandbytes 4-bit); use plain LoRA on the laptop")

    if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        # TRL 1.19's chunked loss kernel calls a 16-bit x 16-bit -> fp32 matmul that needs
        # compute capability >= 8.0 and does not check it (crashed on the Kaggle T4).
        # This flag makes it upcast to fp32 first: same result, a bit slower.
        import trl.kernels.chunked_logprob as chunked

        chunked._MM_OUT_DTYPE = False
        print("compute capability < 8.0: TRL chunked loss falls back to fp32 matmuls")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_kwargs = {"dtype": dtype}
    if device == "cuda":
        model_kwargs["device_map"] = {"": 0}  # whole model on GPU 0 (4-bit weights load there)
    if args.qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",  # 4-bit NormalFloat: suits normally distributed weights
            bnb_4bit_use_double_quant=True,  # also quantize the quantization constants
            bnb_4bit_compute_dtype=dtype,  # matmuls run in 16-bit, storage is 4-bit
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)

    train_ds = load_split("train", args.limit_train)
    val_ds = load_split("val", args.limit_val)

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,  # update is scaled by alpha / r = 2
        lora_dropout=args.dropout,
        target_modules="all-linear",  # q,k,v,o + gate,up,down (not lm_head)
        task_type="CAUSAL_LM",
    )
    config = SFTConfig(
        output_dir=str(ROOT / f"checkpoints/{args.run_name}"),
        run_name=args.run_name,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # 5% of the steps (a float < 1 is a ratio)
        weight_decay=0.0,
        max_length=args.max_length,
        completion_only_loss=True,  # loss on the JSON answer only (see docstring)
        packing=False,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        logging_steps=max(1, args.eval_steps // 5),
        save_strategy="no",  # the adapter is saved once at the end
        activation_checkpointing=device == "cuda",  # recompute activations: less memory
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        report_to="none",
        use_cpu=device == "cpu",
        seed=args.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora,
    )
    if args.qlora and dtype == torch.float16:
        # TRL 1.19 casts the LoRA weights of a 4-bit model to bf16 unconditionally (QLoRA
        # paper default, assumes an A100-class GPU). fp16 training (T4) uses a GradScaler,
        # which cannot unscale bf16 gradients -> crash at the first optimizer step. Keep the
        # trainable weights in fp32 (PEFT's own default); matmuls still run in fp16.
        n = 0
        for param in trainer.model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()
                n += 1
        print(f"fp16 run: {n} LoRA tensors cast back from TRL's bf16 to fp32")
    trainer.model.print_trainable_parameters()
    mask_share = check_loss_mask(trainer, tokenizer)

    t0 = time.perf_counter()
    result = trainer.train()
    minutes = (time.perf_counter() - t0) / 60
    final_eval = trainer.evaluate()

    adapter_dir = ROOT / f"adapters/{args.run_name}"
    trainer.save_model(str(adapter_dir))  # adapter only (~50 MB at r=16 on 3B), not the base
    tokenizer.save_pretrained(str(adapter_dir))
    samples = sample_answers(trainer.model, tokenizer, val_ds, args.samples)

    log = {
        "run_name": args.run_name,
        "args": vars(args),
        "device": device,
        "dtype": str(dtype),
        "train_examples": len(train_ds),
        "val_examples": len(val_ds),
        "loss_token_share": round(mask_share, 3),
        "minutes": round(minutes, 2),
        "train_loss": result.training_loss,
        "final_eval_loss": final_eval.get("eval_loss"),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if device == "cuda"
        else None,
        "history": trainer.state.log_history,  # loss curves: train loss + eval_loss per step
        "samples": samples,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"train-{args.run_name}.json").write_text(json.dumps(log, indent=2))
    print(f"adapter -> {adapter_dir}  ({minutes:.1f} min, eval_loss {log['final_eval_loss']})")

    if args.push_to_hub:
        if not os.environ.get("HF_TOKEN"):
            sys.exit("set HF_TOKEN (write access) to push; the adapter is saved locally anyway")
        trainer.model.push_to_hub(args.push_to_hub, private=True)
        tokenizer.push_to_hub(args.push_to_hub, private=True)
        print(f"pushed to https://huggingface.co/{args.push_to_hub} (private)")


if __name__ == "__main__":
    main()
