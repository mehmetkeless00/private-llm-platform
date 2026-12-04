"""Evaluate any OpenAI-compatible endpoint on the extraction test set.

python scripts/eval_extraction.py --label baseline                       # Ollama, llama3.2:3b
python scripts/eval_extraction.py --label baseline-json --json-mode      # constrained JSON
python scripts/eval_extraction.py --label finetuned \\
    --base-url http://POD:8000/v1 --model listings-lora                  # vLLM + adapter

The model gets the same system prompt as in training (extraction/prompt.py), temperature 0.
Scores: JSON validity, per-field precision / recall / F1, hallucination rate (value given
where the text states none), all-fields-correct. -> results/<label>.json + a row in
results/summary.csv.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.metrics import score_example, summarize  # noqa: E402


def ask(client: httpx.Client, model: str, msgs: list[dict], json_mode: bool) -> str:
    body = {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 200}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = client.post("/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="name of this run, e.g. baseline")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="first N examples (smoke test)")
    ap.add_argument("--json-mode", action="store_true", help='response_format "json_object"')
    args = ap.parse_args()

    lines = (ROOT / f"data/{args.split}.jsonl").read_text().splitlines()
    examples = [json.loads(x) for x in lines if x]
    examples = examples[: args.limit] if args.limit else examples
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'none')}"}
    client = httpx.Client(base_url=args.base_url, headers=headers, timeout=120)

    rows, t0 = [], time.perf_counter()
    for i, e in enumerate(examples, 1):
        prompt = e["messages"][:-1]  # system + user; the assistant turn is the gold answer
        t1 = time.perf_counter()
        answer = ask(client, args.model, prompt, args.json_mode)
        s = score_example(e["label"], answer)
        rows.append({"id": e["id"], "gold": e["label"], "answer": answer,
                     "seconds": round(time.perf_counter() - t1, 2), **s})  # fmt: skip
        bad = [f for f, o in s["fields"].items() if o not in ("correct", "correct_null")]
        print(f"{i:>4}/{len(examples)} {'json' if s['json_valid'] else 'NOJSON'} "
              f"{rows[-1]['seconds']:>5}s  wrong: {','.join(bad) or '-'}", flush=True)  # fmt: skip

    summary = {
        "label": args.label,
        "model": args.model,
        "base_url": args.base_url,
        "split": args.split,
        "json_mode": args.json_mode,
        "s_per_example": round((time.perf_counter() - t0) / len(rows), 2),
        **summarize(rows),
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.label}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
    )
    flat = {
        k: summary[k]
        for k in ("label", "model", "split", "json_mode", "examples", "json_valid",
                  "json_strict", "all_fields_correct", "s_per_example")
    }  # fmt: skip
    flat.update({f"micro_{k}": summary["micro"][k] for k in ("precision", "recall", "f1")})
    flat["hallucination_rate"] = summary["micro"]["hallucination_rate"]
    flat.update({f"f1_{f}": v["f1"] for f, v in summary["fields"].items()})
    table = out / "summary.csv"
    new = not table.exists()
    with table.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat))
        if new:
            w.writeheader()
        w.writerow(flat)
    print(json.dumps({k: v for k, v in summary.items() if k != "fields"}, indent=2))


if __name__ == "__main__":
    main()
