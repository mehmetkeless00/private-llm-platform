"""Re-score saved answers with the current metric code, without asking the LLM again.

python scripts/rescore_answers.py dense-k4 hybrid-region-k4

Retrieval is deterministic, so the chunks the model saw are rebuilt from data/raw and the
number check runs again. If data/eval/manual_review.json lists the run, it also adds the
manual correctness and how often the LLM judge agreed with it. Rewrites
results/answers_<label>.json and rebuilds results/answers.csv from all saved runs.
"""

import csv
import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_answers import rate, ungrounded_numbers  # noqa: E402
from eval_retrieval import ALL_CONFIGS, region_of_doc  # noqa: E402

from app.embeddings import Embedder  # noqa: E402
from app.ingest import ingest  # noqa: E402
from app.retrieval import Retriever  # noqa: E402
from app.store import ChunkStore  # noqa: E402

RESULTS = ROOT / "results"


def manual_metrics(rows: list[dict], wrong: dict) -> dict:
    ans = [r for r in rows if r["answerable"]]
    for r in ans:
        r["manual_correct"] = r["id"] not in wrong
    agree = [r["judge_correct"] == r["manual_correct"] for r in ans]
    return {
        "manual_correct": rate(ans, "manual_correct"),
        "judge_agreement": round(sum(agree) / len(agree), 3),
        # the judge's two error types: calling a wrong answer right is the dangerous one
        "judge_false_pass": sum(r["judge_correct"] and not r["manual_correct"] for r in ans),
        "judge_false_fail": sum(r["manual_correct"] and not r["judge_correct"] for r in ans),
    }


def main() -> None:
    labels = sys.argv[1:]
    review_path = ROOT / "data/eval/manual_review.json"
    review = json.loads(review_path.read_text()) if review_path.exists() else {}
    embedder = Embedder()
    store = ChunkStore(QdrantClient(":memory:"), collection="eval")
    for path in sorted(p for p in (ROOT / "data/raw").iterdir() if p.suffix in {".pdf", ".html"}):
        ingest(path.stem, path.name, path.read_bytes(), embedder, store,
               region=region_of_doc(path.stem))  # fmt: skip
    configs = {c.name: c for c in ALL_CONFIGS}

    for label in labels:
        path = RESULTS / f"answers_{label}.json"
        data = json.loads(path.read_text())
        summary, rows = data["summary"], data["rows"]
        retriever = Retriever(embedder, store, configs[summary["retrieval"]])
        for r in rows:
            if not r["answerable"] or r["refused"]:
                continue
            hits = retriever.search(r["question"], k=summary["k"])
            # a cited "doc pN" may stand for several chunks of that page: keep them all
            texts = [h["text"] for h in hits if f"{h['doc_id']} p{h['page']}" in r["cited"]]
            texts = texts or [h["text"] for h in hits]
            r["ungrounded_numbers"] = ungrounded_numbers(r["answer"], texts)
            r["numbers_grounded"] = not r["ungrounded_numbers"]
        answered = [r for r in rows if r["answerable"] and not r["refused"]]
        summary["numbers_grounded"] = rate(answered, "numbers_grounded")
        if label in review:
            summary.update(manual_metrics(rows, review[label]))
        path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2,
                                   ensure_ascii=False))  # fmt: skip
        print(json.dumps(summary))

    summaries = [
        json.loads(p.read_text())["summary"] for p in sorted(RESULTS.glob("answers_*.json"))
    ]
    fields = list(dict.fromkeys(k for s in summaries for k in s))
    with (RESULTS / "answers.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summaries)


if __name__ == "__main__":
    main()
