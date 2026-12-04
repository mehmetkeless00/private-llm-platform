"""Plots for the fine-tuning report -> results/plots/*.png.

python scripts/plot.py loss llama3b-r16            # train + val loss of results/train-<run>.json
python scripts/plot.py compare baseline base-rag-3shot finetuned-llama3b-r16
python scripts/plot.py loss --fake                 # made-up curve, to test before the GPU day
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window, just files
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.labels import FIELDS  # noqa: E402
from extraction.results import RESULTS  # noqa: E402

PLOTS = RESULTS / "plots"


def fake_history() -> list[dict]:
    """Train loss falls; val loss falls, then rises a little after step ~250 (overfitting)."""
    hist = []
    for step in range(5, 376, 5):
        hist.append({"step": step, "loss": 0.25 + 1.6 * math.exp(-step / 40) - step / 4000})
        if step % 25 == 0:
            hist.append({"step": step, "eval_loss": 0.3 + 1.5 * math.exp(-step / 45)
                         + max(0, step - 250) / 2500})  # fmt: skip
    return hist


def plot_loss(run: str, fake: bool) -> Path:
    if fake:
        hist, run = fake_history(), "fake"
    else:
        hist = json.loads((RESULTS / f"train-{run}.json").read_text())["history"]
    train = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    val = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*train, strict=True), label="train loss", color="#4C72B0", alpha=0.8)
    if val:
        ax.plot(*zip(*val, strict=True), "o-", label="val loss", color="#DD8452")
        best = min(val, key=lambda x: x[1])
        ax.axvline(best[0], ls="--", color="gray", lw=1)
        ax.annotate(f"lowest val loss\nstep {best[0]}: {best[1]:.3f}", (best[0], best[1]),
                    xytext=(10, 25), textcoords="offset points", fontsize=8)  # fmt: skip
    ax.set(xlabel="optimizer step", ylabel="loss (answer tokens only)", title=f"Training: {run}")
    ax.legend()
    ax.grid(alpha=0.3)
    PLOTS.mkdir(parents=True, exist_ok=True)
    out = PLOTS / f"loss-{run}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    return out


def plot_compare(labels: list[str]) -> Path:
    runs = {x: json.loads((RESULTS / f"{x}.json").read_text())["summary"] for x in labels}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1]})
    width = 0.8 / len(runs)
    for i, (label, s) in enumerate(runs.items()):
        xs = [j + i * width for j in range(len(FIELDS))]
        ax1.bar(xs, [s["fields"][f]["f1"] for f in FIELDS], width, label=label)
        ax2.bar(i, s["micro"]["hallucination_rate"], 0.6, label=label)
    ax1.set_xticks([j + width * (len(runs) - 1) / 2 for j in range(len(FIELDS))], FIELDS,
                   rotation=20)  # fmt: skip
    ax1.set(ylabel="F1", ylim=(0, 1), title="F1 per field (higher is better)")
    ax1.legend(fontsize=8)
    ax2.set_xticks(range(len(runs)), list(runs), rotation=20, fontsize=8)
    ax2.set(ylim=(0, 1), title="Hallucination rate (lower is better)")
    for a in (ax1, ax2):
        a.grid(axis="y", alpha=0.3)
    PLOTS.mkdir(parents=True, exist_ok=True)
    out = PLOTS / "compare.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("loss")
    lo.add_argument("run", nargs="?", default="")
    lo.add_argument("--fake", action="store_true")
    co = sub.add_parser("compare")
    co.add_argument("labels", nargs="+")
    args = ap.parse_args()
    if args.cmd == "loss":
        if not args.run and not args.fake:
            ap.error("give a run name or --fake")
        print(plot_loss(args.run, args.fake))
    else:
        print(plot_compare(args.labels))


if __name__ == "__main__":
    main()
