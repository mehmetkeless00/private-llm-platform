"""Retrieval evaluation: hit@k and MRR on data/eval/questions.jsonl.

python scripts/eval_retrieval.py --label baseline
python scripts/eval_retrieval.py --label size300 --size 300 --overlap 60

Ingests every file in data/raw/ into a fresh in-memory Qdrant (so settings never mix),
asks each answerable question, and checks where the first chunk from a gold page appears.
Raw per-question results -> results/retrieval_<label>.json, one summary row appended to
results/retrieval.csv.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE  # noqa: E402
from app.embeddings import Embedder  # noqa: E402
from app.ingest import ingest  # noqa: E402
from app.store import ChunkStore  # noqa: E402

KS = (1, 3, 5, 10)


def gold_refs(q: dict) -> list[dict]:
    """The main gold source plus optional alternatives: the same fact is often stated in
    several documents (e.g. a tenant guide and a landlord guide), and both are correct."""
    return [{"doc_id": q["doc_id"], "pages": q["pages"]}, *q.get("also", [])]


def is_gold(hit: dict, q: dict) -> bool:
    return any(hit["doc_id"] == g["doc_id"] and hit["page"] in g["pages"] for g in gold_refs(q))


def rank_of_gold(hits: list[dict], q: dict) -> int | None:
    """1-based position of the first gold chunk, None if not in the results."""
    return next((i for i, h in enumerate(hits, 1) if is_gold(h, q)), None)


def summarize(ranks: list[int | None]) -> dict:
    n = len(ranks)
    out = {f"hit@{k}": round(sum(1 for r in ranks if r and r <= k) / n, 3) for k in KS}
    out["mrr"] = round(sum(1 / r for r in ranks if r) / n, 3)  # MRR@10
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    ap.add_argument("--questions", type=Path, default=ROOT / "data/eval/questions.jsonl")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    args = ap.parse_args()

    questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line]
    answerable = [q for q in questions if q.get("answerable", True)]
    embedder = Embedder()
    store = ChunkStore(QdrantClient(":memory:"), collection="eval")

    t0, n_chunks = time.perf_counter(), 0
    files = sorted(p for p in args.raw.iterdir() if p.suffix in {".pdf", ".html"})
    for path in files:
        r = ingest(path.stem, path.name, path.read_bytes(), embedder, store,
                   size=args.size, overlap=args.overlap)  # fmt: skip
        n_chunks += r.chunks
    ingest_s = time.perf_counter() - t0
    print(f"ingested {len(files)} files -> {n_chunks} chunks in {ingest_s:.0f} s")

    per_question = []
    for q in answerable:
        hits = store.search(embedder.embed_one(q["question"]), k=max(KS))
        rank = rank_of_gold(hits, q)
        gold_docs = {g["doc_id"] for g in gold_refs(q)}
        per_question.append({
            "id": q["id"], "question": q["question"], "gold": f"{q['doc_id']} p{q['pages']}",
            "rank": rank, "top1": f"{hits[0]['doc_id']} p{hits[0]['page']}" if hits else None,
            "top1_same_doc": bool(hits) and hits[0]["doc_id"] in gold_docs,
        })  # fmt: skip
        print(f"{q['id']:>4} rank={rank!s:>4}  {q['question'][:70]}")

    summary = {
        "label": args.label, "embed_model": embedder.model, "size": args.size,
        "overlap": args.overlap, "files": len(files), "chunks": n_chunks,
        "questions": len(answerable), **summarize([p["rank"] for p in per_question]),
        "ingest_s": round(ingest_s, 1),
    }  # fmt: skip
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / f"retrieval_{args.label}.json").write_text(
        json.dumps({"summary": summary, "per_question": per_question}, indent=2)
    )
    table = results / "retrieval.csv"
    new = not table.exists()
    with table.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
