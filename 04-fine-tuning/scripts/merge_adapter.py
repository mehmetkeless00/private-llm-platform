"""Merge a LoRA adapter into its base model and save a plain HF model (safetensors).

Needed to run the fine-tuned model in Ollama: Ollama (0.40) no longer loads LoRA adapters,
but it imports a plain safetensors model and quantizes it (`ollama create --quantize`).

python scripts/merge_adapter.py adapters/llama3b-r16 merged/llama3b-r16
python scripts/merge_adapter.py adapters/dryrun merged/dryrun        # laptop test, 135M

Merging = W' = W + (alpha / r) * B @ A for every adapted layer, so the result is the same
size as the base model (fp16: ~6.4 GB for 3B) and needs no PEFT at inference. The base
model is read from adapter_config.json. Runs on CPU; for 3B use a machine with >12 GB RAM
(Kaggle), not the 8 GB laptop.
"""

import argparse
import json
from pathlib import Path


def add_legacy_rope_keys(config_path: Path) -> None:
    """transformers 5 writes RoPE settings as `rope_parameters`; Ollama's importer (0.40)
    still reads `rope_theta` / `rope_scaling` and silently falls back to theta 10,000 when
    they are missing -> wrong positions -> garbage output (seen on the dry run: theta should
    be 100,000). Llama 3.2 also needs its `llama3` rope_scaling. Write both forms."""
    cfg = json.loads(config_path.read_text())
    rope = cfg.get("rope_parameters") or {}
    if "rope_theta" in rope:
        cfg["rope_theta"] = rope["rope_theta"]
    if rope.get("rope_type", "default") != "default":
        cfg["rope_scaling"] = {k: v for k, v in rope.items() if k != "rope_theta"}
    cfg.setdefault("torch_dtype", cfg.get("dtype"))
    config_path.write_text(json.dumps(cfg, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("adapter", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = ap.parse_args()
    # heavy imports here, so the tests (and CI) can import add_legacy_rope_keys without torch
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_name = json.loads((args.adapter / "adapter_config.json").read_text())[
        "base_model_name_or_path"
    ]
    print(f"base {base_name} + adapter {args.adapter} -> {args.out} ({args.dtype})")
    base = AutoModelForCausalLM.from_pretrained(base_name, dtype=getattr(torch, args.dtype))
    merged = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()
    merged.save_pretrained(str(args.out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(args.adapter)).save_pretrained(str(args.out))
    add_legacy_rope_keys(args.out / "config.json")
    size = sum(f.stat().st_size for f in args.out.glob("*.safetensors")) / 1e9
    print(f"saved {size:.2f} GB of weights to {args.out}")


if __name__ == "__main__":
    main()
