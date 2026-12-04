"""Retrieval evaluation: hit@k and MRR on data/eval/questions.jsonl.

python scripts/eval_retrieval.py --label baseline --configs dense
python scripts/eval_retrieval.py --label main                     # all 12 retrieval configs
python scripts/eval_retrieval.py --label size300 --size 300 --overlap 60 --configs dense

Ingests every file in data/raw/ into a fresh in-memory Qdrant (so settings never mix), then
for each retrieval config asks every answerable question and checks where the first chunk
from a gold page appears. Per-question results -> results/retrieval_<label>.json, one
summary row per config appended to results/retrieval.csv.
"""

import argparse
import csv
import itertools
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
from app.retrieval import MODES, RetrievalConfig, Retriever  # noqa: E402
from app.store import ChunkStore  # noqa: E402

KS = (1, 3, 5, 10)
METRICS = [*(f"hit@{k}" for k in KS), "mrr"]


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


def region_of_doc(doc_id: str) -> str | None:
    """Corpus doc ids start with the jurisdiction (uk_, us_, nz_, au_); Australian rules
    differ by state, so the state comes from the title. In the API the uploader sets it."""
    country = doc_id.split("_", 1)[0]
    if country != "au":
        return country
    for state, words in {
        "au-nsw": ["nsw"],
        "au-qld": ["queensland"],
        "au-vic": ["victoria"],
    }.items():
        if any(w in doc_id for w in words):
            return state
    return None


ALL_CONFIGS = [
    RetrievalConfig(mode, region_filter=reg, rerank=rr)
    for rr, reg, mode in itertools.product([False, True], [False, True], MODES)
]


def parse_configs(text: str) -> list[RetrievalConfig]:
    if text == "all":
        return ALL_CONFIGS
    by_name = {c.name: c for c in ALL_CONFIGS}
    return [by_name[name] for name in text.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    ap.add_argument("--questions", type=Path, default=ROOT / "data/eval/questions.jsonl")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--configs", default="all", help="'all' or e.g. dense,hybrid+region")
    args = ap.parse_args()
    configs = parse_configs(args.configs)

    questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line]
    answerable = [q for q in questions if q.get("answerable", True)]
    embedder = Embedder()
    store = ChunkStore(QdrantClient(":memory:"), collection="eval")

    t0, n_chunks = time.perf_counter(), 0
    files = sorted(p for p in args.raw.iterdir() if p.suffix in {".pdf", ".html"})
    for path in files:
        r = ingest(
            path.stem,
            path.name,
            path.read_bytes(),
            embedder,
            store,
            size=args.size,
            overlap=args.overlap,
            region=region_of_doc(path.stem),
        )
        n_chunks += r.chunks
    ingest_s = time.perf_counter() - t0
    print(f"ingested {len(files)} files -> {n_chunks} chunks in {ingest_s:.0f} s")

    reranker = None
    if any(c.rerank for c in configs):
        from app.rerank import Reranker

        reranker = Reranker()

    summaries, details = [], {}
    for cfg in configs:
        retriever = Retriever(embedder, store, cfg, reranker if cfg.rerank else None)
        t1, per_question = time.perf_counter(), []
        for q in answerable:
            hits = retriever.search(q["question"], k=max(KS))
            rank = rank_of_gold(hits, q)
            gold_docs = {g["doc_id"] for g in gold_refs(q)}
            per_question.append({
                "id": q["id"], "question": q["question"], "rank": rank,
                "gold": f"{q['doc_id']} p{q['pages']}",
                "top1": f"{hits[0]['doc_id']} p{hits[0]['page']}" if hits else None,
                "top1_same_doc": bool(hits) and hits[0]["doc_id"] in gold_docs,
            })  # fmt: skip
        summary = {
            "label": args.label, "retrieval": cfg.name, "embed_model": embedder.model,
            "size": args.size, "overlap": args.overlap, "files": len(files),
            "chunks": n_chunks, "questions": len(answerable),
            **summarize([p["rank"] for p in per_question]),
            "ms_per_query": round((time.perf_counter() - t1) * 1000 / len(answerable)),
        }  # fmt: skip
        summaries.append(summary)
        details[cfg.name] = per_question
        print(f"{cfg.name:<22} " + "  ".join(f"{m}={summary[m]:.3f}" for m in METRICS)
              + f"  {summary['ms_per_query']} ms/q")  # fmt: skip

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / f"retrieval_{args.label}.json").write_text(
        json.dumps(
            {"ingest_s": round(ingest_s, 1), "summaries": summaries, "per_question": details},
            indent=2,
        )  # fmt: skip
    )
    table = results / "retrieval.csv"
    new = not table.exists()
    with table.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        if new:
            w.writeheader()
        w.writerows(summaries)


if __name__ == "__main__":
    main()
