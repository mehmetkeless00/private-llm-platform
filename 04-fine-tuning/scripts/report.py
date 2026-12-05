"""Markdown tables for the README from saved results (no model calls).

python scripts/report.py base-vllm base-rag-3shot-vllm base-rag-5shot-vllm finetuned-llama3b-r16 \\
    --train llama3b-r16

Prints: a summary table (one column per run), a per-field F1 table and, with --train, the
training run (time, memory, loss at start / lowest val loss / end).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.labels import FIELDS  # noqa: E402
from extraction.results import RESULTS  # noqa: E402

ROWS = [
    ("Micro precision", lambda s: f"{s['micro']['precision']:.2f}"),
    ("Micro recall", lambda s: f"{s['micro']['recall']:.2f}"),
    ("Micro F1", lambda s: f"{s['micro']['f1']:.3f}"),
    ("Hallucination rate", lambda s: f"{s['micro']['hallucination_rate']:.1%}"),
    ("All 7 fields correct", lambda s: f"{s['all_fields_correct']:.1%}"),
    ("JSON parseable / strict", lambda s: f"{s['json_valid']:.1%} / {s['json_strict']:.1%}"),
    ("Seconds per listing", lambda s: f"{s['s_per_example']:.2f}"),
]


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def run_tables(labels: list[str]) -> str:
    runs = {x: json.loads((RESULTS / f"{x}.json").read_text())["summary"] for x in labels}
    n = {s["examples"] for s in runs.values()}
    out = [f"{' / '.join(map(str, sorted(n)))} test listings\n"]
    out.append(table(["", *runs], [[name, *(get(s) for s in runs.values())] for name, get in ROWS]))
    out.append("")
    out.append(
        table(
            ["F1 per field", *FIELDS],
            [[x, *(f"{s['fields'][f]['f1']:.2f}" for f in FIELDS)] for x, s in runs.items()],
        )
    )
    return "\n".join(out)


def train_table(run: str) -> str:
    log = json.loads((RESULTS / f"train-{run}.json").read_text())
    hist = log["history"]
    train = [h for h in hist if "loss" in h]
    val = [h for h in hist if "eval_loss" in h]
    best = min(val, key=lambda h: h["eval_loss"]) if val else None
    rows = [
        ["Device / dtype", f"{log['device']} / {log['dtype'].replace('torch.', '')}"],
        ["Train / val examples", f"{log['train_examples']} / {log['val_examples']}"],
        ["Optimizer steps", str(train[-1]["step"]) if train else "-"],
        ["Training time", f"{log['minutes']:.1f} min"],
        ["Peak GPU memory", f"{log['peak_gpu_mem_gb']} GB" if log["peak_gpu_mem_gb"] else "-"],
        ["Tokens with loss", f"{log['loss_token_share']:.1%}"],
        ["Train loss first / last", f"{train[0]['loss']:.3f} / {train[-1]['loss']:.3f}"],
        ["Val loss first / lowest (step) / last",
         f"{val[0]['eval_loss']:.4f} / {best['eval_loss']:.4f} ({best['step']}) / "
         f"{val[-1]['eval_loss']:.4f}" if val else "-"],
    ]  # fmt: skip
    return table(["Training run", run], rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("labels", nargs="*", help="result names, e.g. base-vllm")
    ap.add_argument("--train", metavar="RUN", help="also the training table of this run")
    args = ap.parse_args()
    if args.train:
        print(train_table(args.train) + "\n")
    if args.labels:
        print(run_tables(args.labels))


if __name__ == "__main__":
    main()
