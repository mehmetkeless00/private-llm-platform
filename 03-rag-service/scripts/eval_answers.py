"""Answer evaluation: run the full RAG pipeline on every eval question and score the answers.

python scripts/eval_answers.py --label dense-k4 --retrieval dense --k 4
python scripts/eval_answers.py --label best-k4 --retrieval hybrid+region+rerank --k 4

Per question it records the answer, the cited sources and:
- refused        : answer is "I don't know ..."
- cited_gold     : at least one cited [n] points to a gold page (citation correctness)
- gold_in_context: a gold page was among the k chunks given to the model (retrieval)
- judge_correct  : LLM judge: same key facts as the gold answer? (answerable questions)
- numbers_grounded: every number in the answer appears in the cited sources (faithfulness
                   proxy without an LLM)
Unanswerable questions are correct only if the model refuses.

The judge is the same small local model (llama3.2:3b). scripts/judge_calibration.py showed
it grades against a reference well but cannot judge faithfulness without one (it says
"unsupported" to everything), hence the rule-based number check. Judge verdicts are also
compared with a manual review (README). Raw output -> results/answers_<label>.json, one
summary row -> results/answers.csv.
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import httpx
from qdrant_client import QdrantClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_retrieval import ALL_CONFIGS, is_gold, region_of_doc  # noqa: E402

from app import answer as answer_mod  # noqa: E402
from app.embeddings import Embedder  # noqa: E402
from app.ingest import ingest  # noqa: E402
from app.retrieval import Retriever  # noqa: E402
from app.store import ChunkStore  # noqa: E402

REFUSAL = "i don't know"

CORRECTNESS_PROMPT = """You grade answers to questions about tenancy and property rules.
Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

Does the candidate answer state the same key facts as the reference (same numbers, periods,
amounts, yes/no)? Extra correct detail is fine. A missing or different key fact is wrong.
Reply with exactly one word: CORRECT or INCORRECT."""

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
    """Numbers the answer states that do not appear in the sources it cites. Numbers are
    the key facts in this domain (days, weeks, £, %), and an invented number is the most
    harmful hallucination here. Blind to wrong claims without numbers."""
    return sorted(numbers_in(answer) - numbers_in(" ".join(source_texts)))


def judge(client: httpx.Client, prompt: str, yes: str) -> bool:
    resp = client.post(
        "/api/chat",
        json={
            "model": answer_mod.CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 5},
        },
    )
    resp.raise_for_status()
    verdict = resp.json()["message"]["content"].strip().upper()
    return verdict.startswith(yes)


def evaluate(q: dict, result: dict, hits: list[dict], client: httpx.Client) -> dict:
    refused = REFUSAL in result["answer"].lower()
    cited = [s for s in result["sources"] if s["cited"]]
    row = {
        "id": q["id"],
        "answerable": q["answerable"],
        "question": q["question"],
        "gold_answer": q.get("answer"),
        "answer": result["answer"],
        "refused": refused,
        "cited": [f"{s['doc_id']} p{s['page']}" for s in cited],
    }
    if not q["answerable"]:
        row["correct"] = refused
        return row
    row["gold_in_context"] = any(is_gold(h, q) for h in hits)
    row["cited_gold"] = any(is_gold(s, q) for s in cited)
    if refused:
        row["judge_correct"] = row["correct"] = False
        return row
    row["judge_correct"] = row["correct"] = judge(
        client,
        CORRECTNESS_PROMPT.format(
            question=q["question"], reference=q["answer"], candidate=result["answer"]
        ),
        "CORRECT",
    )
    by_n = {i: h for i, h in enumerate(hits, 1)}
    cited_text = [by_n[s["n"]]["text"] for s in cited] or [h["text"] for h in hits]
    row["ungrounded_numbers"] = ungrounded_numbers(result["answer"], cited_text)
    row["numbers_grounded"] = not row["ungrounded_numbers"]
    return row


def rate(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if key in r]
    return round(sum(vals) / len(vals), 3) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--retrieval", default="dense", help="config name, e.g. hybrid+region")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--questions", type=Path, default=ROOT / "data/eval/questions.jsonl")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    ap.add_argument("--limit", type=int, default=0, help="first N questions only (smoke test)")
    args = ap.parse_args()
    cfg = {c.name: c for c in ALL_CONFIGS}[args.retrieval]

    questions = [json.loads(line) for line in args.questions.read_text().splitlines() if line]
    questions = questions[: args.limit] if args.limit else questions
    embedder = Embedder()
    store = ChunkStore(QdrantClient(":memory:"), collection="eval")
    for path in sorted(p for p in args.raw.iterdir() if p.suffix in {".pdf", ".html"}):
        ingest(path.stem, path.name, path.read_bytes(), embedder, store,
               region=region_of_doc(path.stem))  # fmt: skip
    reranker = None
    if cfg.rerank:
        from app.rerank import Reranker

        reranker = Reranker()
    retriever = Retriever(embedder, store, cfg, reranker)
    client = httpx.Client(base_url=answer_mod.OLLAMA_URL, timeout=httpx.Timeout(300, connect=2))

    rows, t0 = [], time.perf_counter()
    for q in questions:
        t1 = time.perf_counter()
        hits = retriever.search(q["question"], k=args.k)
        result = answer_mod.answer(q["question"], hits, client=client)
        row = evaluate(q, result, hits, client)
        row["seconds"] = round(time.perf_counter() - t1, 1)
        rows.append(row)
        print(f"{q['id']:>4} {'ok ' if row['correct'] else 'BAD'} {row['seconds']:>5}s  "
              f"{result['answer'][:90]!r}")  # fmt: skip

    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in ans if not r["refused"]]
    summary = {
        "label": args.label,
        "retrieval": cfg.name,
        "k": args.k,
        "model": answer_mod.CHAT_MODEL,
        "answerable": len(ans),
        "correct": rate(ans, "correct"),  # judge verdict; refusals count as wrong
        "over_refusal": rate(ans, "refused"),
        "gold_in_context": rate(ans, "gold_in_context"),
        "cited_gold": rate(ans, "cited_gold"),
        "numbers_grounded": rate(answered, "numbers_grounded"),
        "unanswerable": len(unans),
        "refused_unanswerable": rate(unans, "refused"),
        "s_per_question": round((time.perf_counter() - t0) / len(rows), 1),
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / f"answers_{args.label}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
    )
    table = results / "answers.csv"
    new = not table.exists()
    with table.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
