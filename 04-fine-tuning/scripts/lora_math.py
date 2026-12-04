"""Back-of-the-envelope numbers for fine-tuning Llama-3.2-3B: trainable parameters and GPU
memory for full fine-tuning vs LoRA vs QLoRA. No dependencies.

python scripts/lora_math.py            # rank 16, all linear layers
python scripts/lora_math.py --rank 8 --targets q,v

Shapes come from the model's config.json (unsloth/Llama-3.2-3B-Instruct). Activation
memory is left out (it depends on batch size x sequence length and gradient
checkpointing), so the totals are lower bounds.
"""

import argparse

# Llama-3.2-3B config.json
HIDDEN, INTER, LAYERS = 3072, 8192, 28
HEADS, KV_HEADS, HEAD_DIM = 24, 8, 128
VOCAB = 128256  # input embedding and LM head share one matrix (tie_word_embeddings)

# (in_features, out_features) of every linear layer in one transformer block
LINEAR = {
    "q": (HIDDEN, HEADS * HEAD_DIM),
    "k": (HIDDEN, KV_HEADS * HEAD_DIM),  # grouped-query attention: 8 KV heads, not 24
    "v": (HIDDEN, KV_HEADS * HEAD_DIM),
    "o": (HEADS * HEAD_DIM, HIDDEN),
    "gate": (HIDDEN, INTER),
    "up": (HIDDEN, INTER),
    "down": (INTER, HIDDEN),
}
GB = 1e9


def base_params() -> tuple[int, int]:
    """(linear-layer params, embedding params). Norm weights (~0.2M) ignored."""
    linear = LAYERS * sum(i * o for i, o in LINEAR.values())
    return linear, VOCAB * HIDDEN


def lora_params(rank: int, targets: list[str]) -> int:
    """LoRA adds B (out x r) and A (r x in) next to each frozen W (out x in):
    r * (in + out) new weights instead of in * out."""
    return LAYERS * sum(rank * (LINEAR[t][0] + LINEAR[t][1]) for t in targets)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--targets", default="q,k,v,o,gate,up,down")
    args = ap.parse_args()
    targets = args.targets.split(",")

    linear, embed = base_params()
    total = linear + embed
    lora = lora_params(args.rank, targets)
    print(f"base model: {total / 1e9:.2f} B params", end=" ")
    print(f"({linear / 1e9:.2f} B linear + {embed / 1e9:.2f} B embedding)")
    print(f"LoRA r={args.rank} on {','.join(targets)}: {lora / 1e6:.1f} M trainable", end=" ")
    print(f"({lora / total:.2%} of the model)")
    print(f"  adapter file ~{lora * 2 / 1e6:.0f} MB in bf16")
    q, d = LINEAR["q"]
    print(
        f"  one q_proj: full {q * d / 1e6:.1f} M weights vs LoRA {args.rank * (q + d) / 1e3:.0f} K"
    )

    # Bytes per trainable parameter with AdamW in mixed precision:
    # bf16 weight 2 + bf16 grad 2 + fp32 master weight 4 + Adam m 4 + Adam v 4 = 16
    full = total * 16
    lora_bf16 = total * 2 + lora * 16  # frozen bf16 base + trainable adapter
    # QLoRA: linear layers in 4-bit NF4 (~0.5 byte + ~0.03 for block scales);
    # embeddings stay bf16 in bitsandbytes.
    qlora = linear * 0.53 + embed * 2 + lora * 16
    print("\nGPU memory for weights + gradients + optimizer (activations not included):")
    print(f"  full fine-tuning (AdamW, mixed precision) {full / GB:5.1f} GB  -> A100/H100 80 GB")
    print(f"  LoRA on a bf16 base                       {lora_bf16 / GB:5.1f} GB  -> 16-24 GB GPU")
    print(f"  QLoRA on a 4-bit base                     {qlora / GB:5.1f} GB  -> free T4 16 GB")


if __name__ == "__main__":
    main()
