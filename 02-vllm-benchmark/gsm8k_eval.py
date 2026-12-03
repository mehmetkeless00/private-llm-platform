"""Small quality check: accuracy on the first 200 GSM8K test questions (grade-school math).

Same questions, prompt and settings for every variant, so differences come from the
weights (BF16 vs AWQ vs GPTQ). Zero-shot chain-of-thought, greedy decoding; the last
number in the answer is compared with the reference. This is NOT the standard 8-shot
lm-eval setup, so compare variants with each other, not with published GSM8K numbers.

Data: data/gsm8k_test_200.jsonl (openai/gsm8k, MIT license).

Usage (GPU day):  python gsm8k_eval.py --base-url http://localhost:8000 \
                      --model Qwen/Qwen2.5-7B-Instruct-AWQ --label awq --concurrency 16
Dry run (laptop): python gsm8k_eval.py --base-url http://localhost:11434 \
                      --model llama3.2:1b --label dryrun --limit 5 --concurrency 1
"""

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import httpx

DATA = Path(__file__).resolve().parent / "data" / "gsm8k_test_200.jsonl"
SYSTEM = "You are a careful math tutor."
INSTRUCTION = (
    "Solve the problem step by step. "
    "On the last line write only: The answer is <number>.\n\nProblem: {question}"
)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def to_number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").rstrip("."))
    except ValueError:
        return None


def gold_answer(answer: str) -> float | None:
    """GSM8K references end with '#### <number>'."""
    return to_number(answer.split("####")[-1].strip())


def predicted_answer(text: str) -> float | None:
    """Prefer 'The answer is X'; otherwise take the last number in the response."""
    m = re.search(r"answer is\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return to_number(m.group(1))
    numbers = NUMBER.findall(text)
    return to_number(numbers[-1]) if numbers else None


async def solve(client: httpx.AsyncClient, args, item: dict) -> dict:
    body = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": INSTRUCTION.format(question=item["question"])},
        ],
        "temperature": 0,
        "max_tokens": args.max_tokens,
    }
    try:
        r = await client.post("/v1/chat/completions", json=body)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        finish = data["choices"][0].get("finish_reason")
    except (httpx.HTTPError, KeyError) as exc:
        text, finish = f"ERROR: {type(exc).__name__}", "error"
    gold, pred = gold_answer(item["answer"]), predicted_answer(text)
    correct = pred is not None and gold is not None and abs(pred - gold) < 1e-6
    return {"id": item["id"], "gold": gold, "pred": pred, "correct": correct,
            "finish_reason": finish, "response": text}  # fmt: skip


async def main() -> None:
    ap = argparse.ArgumentParser(
        description="GSM8K accuracy against an OpenAI-compatible server"
    )
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    items = [json.loads(line) for line in DATA.read_text().splitlines()][: args.limit]
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    sem = asyncio.Semaphore(args.concurrency)

    async with httpx.AsyncClient(
        base_url=args.base_url, headers=headers, timeout=600
    ) as client:

        async def bounded(item):
            async with sem:
                return await solve(client, args, item)

        start = time.perf_counter()
        rows = await asyncio.gather(*(bounded(i) for i in items))
        wall = time.perf_counter() - start

    n_correct = sum(r["correct"] for r in rows)
    summary = {
        "label": args.label,
        "model": args.model,
        "n": len(rows),
        "correct": n_correct,
        "accuracy": round(n_correct / len(rows), 4),
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
        "errors": sum(r["finish_reason"] == "error" for r in rows),
        "wall_s": round(wall, 1),
    }
    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gsm8k.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2)
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    asyncio.run(main())
