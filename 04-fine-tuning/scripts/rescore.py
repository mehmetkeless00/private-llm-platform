"""Re-score saved runs against the CURRENT labels in data/<split>.jsonl, without calling
the model again (the answers are stored in results/<label>.json). Use after a label fix.

python scripts/rescore.py baseline baseline-json-mode
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.metrics import score_example, summarize  # noqa: E402
from extraction.results import RESULTS, save_run  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for label in sys.argv[1:]:
        run = json.loads((RESULTS / f"{label}.json").read_text())
        split = run["summary"]["split"]
        gold = {}
        for line in (ROOT / f"data/{split}.jsonl").read_text().splitlines():
            e = json.loads(line)
            gold[e["id"]] = e["label"]
        rows = [{**r, "gold": gold[r["id"]], **score_example(gold[r["id"]], r["answer"])}
                for r in run["rows"]]  # fmt: skip
        changed = sum(r["gold"] != o["gold"] for r, o in zip(rows, run["rows"], strict=True))
        summary = {**run["summary"], **summarize(rows)}
        save_run(summary, rows)
        before, after = run["summary"]["micro"], summary["micro"]
        h0, h1 = before["hallucination_rate"], after["hallucination_rate"]
        print(f"{label}: {changed} gold labels changed; "
              f"f1 {before['f1']} -> {after['f1']}, hallucination {h0} -> {h1}")  # fmt: skip


if __name__ == "__main__":
    main()
