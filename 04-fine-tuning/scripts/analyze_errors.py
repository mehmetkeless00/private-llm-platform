"""Where does a model go wrong? Reads results/<label>.json written by eval_extraction.py.

python scripts/analyze_errors.py baseline                    # outcome table + examples
python scripts/analyze_errors.py baseline baseline-json-mode # compare runs side by side
python scripts/analyze_errors.py baseline --field state --examples 5

Prints, per run: outcome counts per field, the most common hallucinated values (value given
where the text states none) and, for one field, failure examples with the listing text.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.labels import FIELDS  # noqa: E402
from extraction.metrics import OUTCOMES  # noqa: E402
from extraction.results import RESULTS  # noqa: E402


def load(label: str) -> dict:
    return json.loads((RESULTS / f"{label}.json").read_text())


def outcome_table(run: dict) -> None:
    print(f"{'field':<16}" + "".join(f"{o:>14}" for o in OUTCOMES) + f"{'f1':>7}")
    for f in FIELDS:
        c = run["summary"]["fields"][f]
        print(f"{f:<16}" + "".join(f"{c[o]:>14}" for o in OUTCOMES) + f"{c['f1']:>7}")


def hallucinated_values(run: dict, top: int = 3) -> None:
    print("\nmost common hallucinated values (gold null):")
    for f in FIELDS:
        vals = Counter(
            json.dumps(r["prediction"].get(f))
            for r in run["rows"]
            if r["fields"][f] == "hallucinated" and r["prediction"]
        )
        if vals:
            shown = ", ".join(f"{v} x{n}" for v, n in vals.most_common(top))
            print(f"  {f:<16} {shown}")


def examples(run: dict, split: str, field: str, n: int) -> None:
    texts = {}
    for line in (ROOT / f"data/{split}.jsonl").read_text().splitlines():
        e = json.loads(line)
        texts[e["id"]] = e["messages"][1]["content"]
    bad = [r for r in run["rows"] if r["fields"][field] not in ("correct", "correct_null")]
    print(f"\n{field}: {len(bad)} failures, first {min(n, len(bad))}:")
    for r in bad[:n]:
        pred = (r["prediction"] or {}).get(field)
        print(f"\n--- id {r['id']}  {r['fields'][field]}: gold={r['gold'][field]!r} pred={pred!r}")
        print(texts[r["id"]][:600].replace("\n\n", "\n"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("labels", nargs="+", help="result names, e.g. baseline")
    ap.add_argument("--field", choices=FIELDS, help="show failure examples for this field")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    runs = {label: load(label) for label in args.labels}
    if len(runs) > 1:
        print(f"{'metric':<22}" + "".join(f"{x:>22}" for x in runs))
        rows = [("json_valid", lambda s: s["json_valid"]),
                ("json_strict", lambda s: s["json_strict"]),
                ("all_fields_correct", lambda s: s["all_fields_correct"]),
                ("micro precision", lambda s: s["micro"]["precision"]),
                ("micro recall", lambda s: s["micro"]["recall"]),
                ("micro f1", lambda s: s["micro"]["f1"]),
                ("hallucination_rate", lambda s: s["micro"]["hallucination_rate"]),
                ("s_per_example", lambda s: s["s_per_example"])]  # fmt: skip
        rows += [(f"f1 {f}", lambda s, f=f: s["fields"][f]["f1"]) for f in FIELDS]
        for name, get in rows:
            print(f"{name:<22}" + "".join(f"{get(r['summary']):>22}" for r in runs.values()))
        print()
    for label, run in runs.items():
        print(f"===== {label} ({run['summary']['model']}, {run['summary']['examples']} examples)")
        outcome_table(run)
        hallucinated_values(run)
        if args.field:
            examples(run, run["summary"]["split"], args.field, args.examples)
        print()


if __name__ == "__main__":
    main()
