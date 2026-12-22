"""Paired, model-free comparison. Synthetic expectations and reviewer decisions stay separate."""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.grounding import metrics, validate  # noqa: E402

DATA = ROOT / "data/eval/grounding_cases.jsonl"

# Frozen Phase 1.1 baseline: app/grounding.py and answer.py at 4b39ee6.
CITATION = re.compile(r"\[\d+\]")
# The model often repeats the source label "(uk_09_how_to_sell_a_home, page 4)": those
# numbers are not claims, so they are removed before checking.
SOURCE_LABEL = re.compile(r"\b[a-z]{2}_\d+_[a-z0-9_]+|\bpages? \d+", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers_in(text: str) -> set[str]:
    """'£50,000 within 24-48 hours [1]' -> {'50000', '24', '48'} (citations ignored)."""
    text = SOURCE_LABEL.sub(" ", CITATION.sub(" ", text))
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def ungrounded_numbers(answer: str, source_texts: list[str]) -> list[str]:
    """Numbers the answer states that appear in none of the texts. Blind to wrong claims
    without numbers."""
    return sorted(numbers_in(answer) - numbers_in(" ".join(source_texts)))


def legacy_warning(row):
    texts = row["sources"]
    ids = {int(n) for n in re.findall(r"\[(\d+)\]", row["answer"])}
    cited = [t for i, t in enumerate(texts, 1) if i in ids]
    return bool(ungrounded_numbers(row["answer"], [*(cited or texts), row["question"]]))


def load(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty dataset or duplicate case IDs")
    return rows


def blinded(row):
    return {k: row[k] for k in ("id", "question", "answer", "sources")}


def export(rows, path):
    rows = list(rows)
    random.SystemRandom().shuffle(rows)
    with path.open("x") as f:
        for row in rows:
            print(
                json.dumps(
                    {
                        **blinded(row),
                        "reviewer": "",
                        "decision": "unreviewed",
                        "reason": "",
                        "attested": False,
                    },
                    ensure_ascii=False,
                ),
                file=f,
            )


def require_attestation(r):
    if r.get("attested") is not True or not all(
        isinstance(r.get(k), str) and r[k].strip() for k in ("reviewer", "reason")
    ):
        raise ValueError("a decision requires reviewer, reason and explicit attestation")


def reviewed(rows, reviews):
    inputs = {r["id"]: r for r in rows}
    selected = []
    for r in reviews:
        if r["id"] not in inputs or blinded(r) != blinded(inputs[r["id"]]):
            raise ValueError("unknown ID or changed evidence, question or answer")
        if r["decision"] in ("unreviewed", "uncertain"):
            continue
        if r["decision"] not in ("supported", "needs_review"):
            raise ValueError("invalid decision")
        require_attestation(r)
        selected.append({**blinded(r), "expected": r["decision"]})
    return selected


def scores(expected, predicted):
    tp = sum(x and y for x, y in zip(expected, predicted, strict=True))
    fp = sum(predicted) - tp
    fn = sum(expected) - tp
    tn = len(expected) - tp - fp - fn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def compare(rows):
    if not rows:
        raise ValueError("no decisions available for comparison")
    if any(r["expected"] not in ("supported", "needs_review") for r in rows):
        raise ValueError("invalid expected decision")
    expected = [r["expected"] == "needs_review" for r in rows]
    reports = [validate(r["answer"], r["sources"]) for r in rows]
    old = [legacy_warning(r) for r in rows]
    new = [r["status"] == "needs_review" for r in reports]
    return {
        "cases": len(rows),
        "claims": sum(len(r["claims"]) for r in reports),
        "legacy": scores(expected, old),
        "current": scores(expected, new),
        "current_errors": [r["id"] for r, x, y in zip(rows, expected, new, strict=True) if x != y],
        "links": metrics([c for r in reports for c in r["claims"]]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--export", type=Path)
    group.add_argument("--reviews", type=Path)
    parser.add_argument(
        "--split",
        choices=["development", "additional"],
        help="Original Phase 2 group. Both groups are now development data.",
    )
    args = parser.parse_args()
    rows = load(DATA)
    subset = {r["id"] for r in rows if not args.split or r["split"] == args.split}
    if args.export:
        export([r for r in rows if r["id"] in subset], args.export)
        return
    label = "synthetic AI expectations"
    if args.reviews:
        rows = reviewed(rows, load(args.reviews))
        label = "reviewer-attested decisions (identity not verified)"
    rows = [r for r in rows if r["id"] in subset]
    if not rows:
        parser.error("no decisions available for this selection")
    print(
        json.dumps(
            {
                "basis": label,
                "usage": "development",
                "phase2_split": args.split or "all",
                **compare(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
