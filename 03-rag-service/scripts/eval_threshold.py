"""Can a retrieval score tell answerable from unanswerable questions?

python scripts/eval_threshold.py

Idea: if even the best chunk is a poor match, refuse ("I don't know") before calling the
LLM, instead of hoping the model refuses. Per eval question it records two "best match"
signals, both after the default region filter:
- dense : cosine similarity of the best chunk (embedding, question and chunk separately)
- rerank: cross-encoder score of the best of the top-20 hybrid candidates (reads question
          and chunk together; a logit, > 0 roughly means "relevant")
Then, for every possible threshold, how many unanswerable questions would be refused and
how many answerable ones would be blocked by mistake. -> results/threshold.json
"""

import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_retrieval import region_of_doc  # noqa: E402

from app.embeddings import Embedder  # noqa: E402
from app.ingest import ingest  # noqa: E402
from app.regions import detect_regions  # noqa: E402
from app.rerank import Reranker  # noqa: E402
from app.retrieval import RetrievalConfig, Retriever  # noqa: E402
from app.store import ChunkStore  # noqa: E402


def sweep(rows: list[dict], signal: str) -> list[dict]:
    """Threshold t = refuse when score < t. Candidate t: every observed score (+ a bit)."""
    scores = sorted({r[signal] for r in rows if r[signal] is not None})
    out = []
    for t in [s + 1e-6 for s in scores]:
        refused = [r for r in rows if r[signal] is None or r[signal] < t]
        out.append(
            {
                "threshold": round(t, 4),
                "unanswerable_refused": sum(not r["answerable"] for r in refused),
                "answerable_blocked": sum(r["answerable"] for r in refused),
            }
        )
    return out


def main() -> None:
    questions = [
        json.loads(line)
        for line in (ROOT / "data/eval/questions.jsonl").read_text().splitlines()
        if line
    ]
    embedder = Embedder()
    store = ChunkStore(QdrantClient(":memory:"), collection="eval")
    raw = ROOT / "data/raw"
    for path in sorted(p for p in raw.iterdir() if p.suffix in {".pdf", ".html"}):
        ingest(path.stem, path.name, path.read_bytes(), embedder, store,
               region=region_of_doc(path.stem))  # fmt: skip
    reranker = Reranker()
    hybrid = Retriever(embedder, store, RetrievalConfig("hybrid", region_filter=True))

    rows = []
    for q in questions:
        regions = detect_regions(q["question"])
        dense = store.search(embedder.embed_one(q["question"]), k=1, regions=regions)
        candidates = hybrid.search(q["question"], k=20)
        reranked = reranker.rerank(q["question"], candidates)
        row = {
            "id": q["id"],
            "answerable": q["answerable"],
            "question": q["question"],
            "regions": regions,
            "dense": round(dense[0]["score"], 4) if dense else None,
            "rerank": round(reranked[0]["score"], 3) if reranked else None,
            "rerank_top_doc": reranked[0]["doc_id"] if reranked else None,
        }
        rows.append(row)
        print(f"{q['id']:>4} {'ans ' if q['answerable'] else 'UNANS'} "
              f"dense={row['dense']}  rerank={row['rerank']}")  # fmt: skip

    result = {"rows": rows, "sweep": {s: sweep(rows, s) for s in ("dense", "rerank")}}
    out = ROOT / "results/threshold.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    for s in ("dense", "rerank"):
        ans = sorted(r[s] for r in rows if r["answerable"] and r[s] is not None)
        unans = [(r["id"], r[s]) for r in rows if not r["answerable"]]
        print(f"\n{s}: answerable min={ans[0]} p10={ans[len(ans) // 10]}  unanswerable={unans}")
        for p in result["sweep"][s]:
            if p["answerable_blocked"] <= 2:
                print("  ", p)


if __name__ == "__main__":
    main()
