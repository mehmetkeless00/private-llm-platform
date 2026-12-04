"""Saving eval runs: results/<label>.json (summary + every answer) and one row per run in
results/summary.csv. Re-running a label replaces its row instead of adding a second one."""

import csv
import json
import os
from pathlib import Path

# RESULTS_DIR lets dry runs write elsewhere (results-dryrun/) without touching real results
RESULTS = Path(os.environ.get("RESULTS_DIR", Path(__file__).resolve().parents[1] / "results"))


def flat_row(summary: dict) -> dict:
    keys = ("label", "model", "split", "json_mode", "fewshot", "examples", "json_valid",
            "json_strict", "all_fields_correct", "s_per_example")  # fmt: skip
    row = {k: summary.get(k, "") for k in keys}
    row.update({f"micro_{k}": summary["micro"][k] for k in ("precision", "recall", "f1")})
    row["hallucination_rate"] = summary["micro"]["hallucination_rate"]
    row.update({f"f1_{f}": v["f1"] for f, v in summary["fields"].items()})
    return row


def save_run(summary: dict, rows: list[dict], out: Path = RESULTS) -> None:
    out.mkdir(exist_ok=True)
    (out / f"{summary['label']}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
    )
    new = flat_row(summary)
    table = out / "summary.csv"
    old = list(csv.DictReader(table.open(newline=""))) if table.exists() else []
    old = [r for r in old if r["label"] != new["label"]]
    fields = dict.fromkeys([*new, *(k for r in old for k in r)])  # columns may grow
    with table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), restval="")
        w.writeheader()
        w.writerows([*old, new])
