"""Offline, read-only replay of v2 saved answers against their exact ordered chunks."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.chunking import chunk_pages  # noqa: E402
from app.documents import read_pages  # noqa: E402
from app.grounding import metrics, validate  # noqa: E402


def replay(row, chunks):
    if "evidence" not in row:
        raise ValueError("No ordered evidence for this run. Page labels alone cannot be replayed.")
    texts = []
    for ref in row["evidence"]:
        text = chunks.get(ref["chunk_id"])
        if text is None or hashlib.sha256(text.encode()).hexdigest() != ref["sha256"]:
            raise ValueError(f"Missing or changed evidence for {row['id']}")
        texts.append(text)
    return validate(row["answer"], texts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    rows = json.loads(args.run.read_text())["rows"]
    if not rows or any("evidence" not in r for r in rows):
        parser.error("run lacks ordered evidence; cannot replay legacy page labels")
    chunks = {}
    for path in args.raw.iterdir():
        if path.suffix in {".html", ".pdf"}:
            for c in chunk_pages(path.stem, read_pages(path.name, path.read_bytes())):
                if c.chunk_id in chunks:
                    parser.error("ambiguous chunk ID")
                chunks[c.chunk_id] = c.text
    reports = [replay(r, chunks) for r in rows]
    print(
        json.dumps(
            {
                "rows": len(reports),
                "needs_review": sum(r["status"] == "needs_review" for r in reports),
                **metrics([c for r in reports for c in r["claims"]]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
