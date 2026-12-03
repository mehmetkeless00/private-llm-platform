"""Plots from results/summary.csv -> results/plots/*.png.

python plot.py                      # real results
python plot.py --fake               # fake data, to test the plots before the GPU day
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window, just files
import matplotlib.pyplot as plt  # noqa: E402

# 16-bit baseline is "bf16" on the 7B/L40S run and "fp16" on the 3B/T4 run (T4 has no bf16).
COLORS = {
    "bf16": "#4C72B0",
    "fp16": "#4C72B0",
    "awq": "#DD8452",
    "gptq": "#55A868",
    "fp8": "#C44E52",
}

LINE_PLOTS = [
    ("output_tok_s", "Total output tokens/s", "throughput.png", False),
    ("ttft_p95_ms", "TTFT p95 (ms)", "ttft_p95.png", True),
    ("tpot_p50_ms", "TPOT p50 (ms per token, per user)", "tpot_p50.png", False),
    ("itl_p95_ms", "ITL p95 (ms)", "itl_p95.png", False),
]


def fake_rows() -> list[dict]:
    rng = random.Random(0)
    rows = []
    for label, speed, acc in [
        ("bf16", 1.0, 0.86),
        ("awq", 1.6, 0.84),
        ("gptq", 1.55, 0.83),
    ]:
        for c in [1, 8, 32, 64]:
            tpot = 12 / speed * (1 + c / 40)
            rows.append(
                {
                    "label": label,
                    "concurrency": c,
                    "output_tok_s": c * 1000 / tpot * rng.uniform(0.95, 1.05),
                    "ttft_p95_ms": 40 + c * 6 / speed,
                    "tpot_p50_ms": tpot,
                    "itl_p95_ms": tpot * 1.8,
                    "gsm8k_accuracy": acc,
                }
            )
    return rows


def read_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def plot(rows: list[dict], out: Path, note: str = "") -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    written = []

    for metric, ylabel, filename, logy in LINE_PLOTS:
        fig, ax = plt.subplots(figsize=(6, 4))
        for label, rs in by_label.items():
            pts = sorted(
                (num(r["concurrency"]), num(r[metric]))
                for r in rs
                if num(r[metric]) is not None
            )
            if pts:
                xs, ys = zip(*pts, strict=True)
                ax.plot(xs, ys, marker="o", label=label, color=COLORS.get(label))
        ax.set_xscale("log", base=2)
        levels = sorted({num(r["concurrency"]) for r in rows})
        ax.set_xticks(levels, [f"{x:g}" for x in levels])  # 1, 8, 32, 64 instead of 2^n
        ax.minorticks_off()
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Concurrent requests")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs concurrency{note}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)
        written.append(out / filename)

    acc = {label: num(rs[0].get("gsm8k_accuracy")) for label, rs in by_label.items()}
    acc = {k: v for k, v in acc.items() if v is not None}
    if acc:
        fig, ax = plt.subplots(figsize=(5, 4))
        bars = ax.bar(list(acc), [v * 100 for v in acc.values()],
                      color=[COLORS.get(k, "gray") for k in acc])  # fmt: skip
        ax.bar_label(bars, fmt="%.1f%%")
        ax.set_ylabel("GSM8K accuracy (%), 200 questions")
        ax.set_ylim(0, 100)
        ax.set_title(f"Quality{note}")
        fig.tight_layout()
        fig.savefig(out / "gsm8k_accuracy.png", dpi=150)
        plt.close(fig)
        written.append(out / "gsm8k_accuracy.png")
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot benchmark results.")
    ap.add_argument("--results", default="results")
    ap.add_argument(
        "--fake", action="store_true", help="plot fake data to test the script"
    )
    args = ap.parse_args()
    results = Path(args.results)
    if args.fake:
        files = plot(fake_rows(), results / "plots-fake", note=" (FAKE DATA)")
    else:
        files = plot(read_rows(results / "summary.csv"), results / "plots")
    for f in files:
        print(f)


if __name__ == "__main__":
    main()
