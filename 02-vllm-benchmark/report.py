"""Markdown tables from results/summary.csv, ready to paste into README.md.

python report.py                         # real results  -> prints and writes results/report.md
python report.py --results results-dryrun
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(x, digits: int = 1) -> str:
    v = num(x)
    return "–" if v is None else f"{v:,.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def per_concurrency(rows: list[dict]) -> str:
    """One table per concurrency level: variants side by side."""
    by_c: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_c[int(num(r["concurrency"]))].append(r)
    parts = []
    for c in sorted(by_c):
        body = [
            [
                r["label"],
                fmt(r["output_tok_s"]),
                fmt(r["requests_per_s"], 2),
                fmt(r["ttft_p50_ms"], 0),
                fmt(r["ttft_p95_ms"], 0),
                fmt(r["tpot_p50_ms"]),
                fmt(r["itl_p95_ms"]),
                fmt(r["e2e_p95_s"], 2),
                r["errors"],
            ]
            for r in by_c[c]
        ]
        header = ["Variant", "Output tok/s", "Req/s", "TTFT p50 ms", "TTFT p95 ms",
                  "TPOT p50 ms", "ITL p95 ms", "E2E p95 s", "Errors"]  # fmt: skip
        parts.append(f"**Concurrency {c}**\n\n" + table(header, body))
    return "\n\n".join(parts)


def scaling(rows: list[dict]) -> str:
    """How throughput and per-user speed change from the lowest to the highest concurrency."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    body = []
    for label, rs in by_label.items():
        rs = sorted(rs, key=lambda r: num(r["concurrency"]))
        lo, hi = rs[0], rs[-1]
        tput = num(hi["output_tok_s"]) / num(lo["output_tok_s"])
        tpot = num(hi["tpot_p50_ms"]) / num(lo["tpot_p50_ms"])
        body.append([
            label,
            f"{fmt(lo['concurrency'], 0)} → {fmt(hi['concurrency'], 0)}",
            f"{tput:.1f}x",
            f"{fmt(lo['tpot_p50_ms'])} → {fmt(hi['tpot_p50_ms'])} ms ({tpot:.1f}x)",
        ])  # fmt: skip
    header = ["Variant", "Concurrency", "Throughput gain", "TPOT p50 (per-user slowdown)"]
    return table(header, body)


def quality_memory(rows: list[dict]) -> str:
    seen, body = set(), []
    for r in rows:
        if r["label"] in seen:
            continue
        seen.add(r["label"])
        acc = num(r.get("gsm8k_accuracy"))
        body.append([
            r["label"],
            r["model"],
            "–" if acc is None else f"{acc * 100:.1f}% (n={r.get('gsm8k_n')})",
            fmt(r.get("gpu_mem_mib_idle"), 0),
            fmt(r.get("kv_cache_tokens"), 0),
            fmt(r.get("max_concurrency_4k")),
        ])  # fmt: skip
    header = ["Variant", "Model", "GSM8K accuracy", "GPU MiB (idle)",
              "KV cache tokens", "Max concurrency @4k"]  # fmt: skip
    return table(header, body)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    results = Path(args.results)
    with (results / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    report = "\n\n".join([
        "### Quality and memory\n\n" + quality_memory(rows),
        "### Scaling (lowest → highest concurrency)\n\n" + scaling(rows),
        "### Latency and throughput per concurrency level\n\n" + per_concurrency(rows),
    ])  # fmt: skip
    (results / "report.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
