"""Evaluate any OpenAI-compatible endpoint on the extraction test set.

python scripts/eval_extraction.py --label baseline                       # Ollama, llama3.2:3b
python scripts/eval_extraction.py --label baseline-json --json-mode      # constrained JSON
python scripts/eval_extraction.py --label base-rag --fewshot 3           # + 3 similar train ads
python scripts/eval_extraction.py --label finetuned \\
    --base-url http://POD:8000/v1 --model listings-lora                  # vLLM + adapter

The model gets the same system prompt as in training (extraction/prompt.py), temperature 0.
Scores: JSON validity, per-field precision / recall / F1, hallucination rate (value given
where the text states none), all-fields-correct. -> results/<label>.json + a row in
results/summary.csv.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.fewshot import FewShotIndex, listing_of  # noqa: E402
from extraction.metrics import score_example, summarize  # noqa: E402
from extraction.prompt import messages  # noqa: E402
from extraction.results import RESULTS, save_run  # noqa: E402


def ask(client: httpx.Client, model: str, msgs: list[dict], json_mode: bool) -> str:
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 200}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    for attempt in range(4):  # a 500 / dropped connection mid-run should not cost the run
        try:
            r = client.post("/chat/completions", json=body)
            if r.status_code < 500:
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"] or ""
            error = f"HTTP {r.status_code}"
        except httpx.TransportError as exc:
            error = repr(exc)
        wait = 5 * 2**attempt
        print(f"     {error}, retry in {wait}s", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"server failed 4 times ({error}); rerun the same command to resume")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="name of this run, e.g. baseline")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="first N examples (smoke test)")
    ap.add_argument("--json-mode", action="store_true", help='response_format "json_object"')
    ap.add_argument("--fewshot", type=int, default=0, help="K similar train examples (base+RAG)")
    args = ap.parse_args()

    lines = (ROOT / f"data/{args.split}.jsonl").read_text().splitlines()
    examples = [json.loads(x) for x in lines if x]
    examples = examples[: args.limit] if args.limit else examples
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'none')}"}
    client = httpx.Client(base_url=args.base_url, headers=headers, timeout=120)

    index = None
    if args.fewshot:
        train = [json.loads(x) for x in (ROOT / "data/train.jsonl").read_text().splitlines()]
        index = FewShotIndex([(listing_of(t), t["label"]) for t in train])

    # every answer is appended to a partial file at once; rerunning the same --label resumes
    RESULTS.mkdir(parents=True, exist_ok=True)
    partial = RESULTS / f"{args.label}.partial.jsonl"
    rows = [json.loads(x) for x in partial.read_text().splitlines()] if partial.exists() else []
    done = {r["id"] for r in rows}
    if done:
        print(f"resuming {args.label}: {len(done)} answers already in {partial.name}")
    for i, e in enumerate(examples, 1):
        if e["id"] in done:
            continue
        prompt = e["messages"][:-1]  # system + user; the assistant turn is the gold answer
        if index:
            prompt = messages(listing_of(e), index.search(listing_of(e), args.fewshot))
        t1 = time.perf_counter()
        answer = ask(client, args.model, prompt, args.json_mode)
        s = score_example(e["label"], answer)
        rows.append({"id": e["id"], "gold": e["label"], "answer": answer,
                     "seconds": round(time.perf_counter() - t1, 2), **s})  # fmt: skip
        with partial.open("a") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        bad = [f for f, o in s["fields"].items() if o not in ("correct", "correct_null")]
        print(f"{i:>4}/{len(examples)} {'json' if s['json_valid'] else 'NOJSON'} "
              f"{rows[-1]['seconds']:>5}s  wrong: {','.join(bad) or '-'}", flush=True)  # fmt: skip

    summary = {
        "label": args.label,
        "model": args.model,
        "base_url": args.base_url,
        "split": args.split,
        "json_mode": args.json_mode,
        "fewshot": args.fewshot,
        "s_per_example": round(sum(r["seconds"] for r in rows) / len(rows), 2),
        **summarize(rows),
    }
    save_run(summary, rows)
    partial.unlink()
    print(json.dumps({k: v for k, v in summary.items() if k != "fields"}, indent=2))


if __name__ == "__main__":
    main()
