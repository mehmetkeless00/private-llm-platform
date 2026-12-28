"""Latency/throughput benchmark for any OpenAI-compatible server (vLLM, Ollama).

For each concurrency level, N workers send streaming /v1/completions requests in a closed
loop. Prompts are random text cut to an exact number of tokens with the model's tokenizer,
each with a unique start so the prefix cache cannot help. Per request we record TTFT, every
inter-token gap (ITL) and the end-to-end time; per level we write raw rows and a summary.

Usage (GPU day):
    python bench.py --base-url http://localhost:8000 --model Qwen/Qwen2.5-7B-Instruct-AWQ \
        --label awq --concurrency 1,8,32,64
Dry run (laptop):
    python bench.py --base-url http://localhost:11434 --model llama3.2:1b --label dryrun \
        --concurrency 1,2 --input-len 128 --output-len 32 --requests 4
"""

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
from tokenizers import Tokenizer

WORDS = (
    "apartment balcony kitchen bedroom lease tenant landlord deposit garden heating window "
    "parking district metro school price square meter floor elevator renovated sunny quiet "
    "contract notice furniture bathroom storage neighbourhood market view terrace rent"
).split()


@dataclass
class Result:
    ok: bool
    ttft: float | None = None
    e2e: float = 0.0
    output_tokens: int = 0
    itls: list[float] = field(default_factory=list)
    error: str = ""


def make_prompts(tokenizer: Tokenizer, n: int, input_len: int, seed: int) -> list[str]:
    """n random prompts of exactly input_len tokens (per this tokenizer)."""
    rng = random.Random(seed)
    prompts = []
    for i in range(n):
        words = [f"Listing {i}-{rng.randint(0, 10**9)}:"]
        words += [rng.choice(WORDS) for _ in range(input_len * 2)]
        ids = tokenizer.encode(" ".join(words), add_special_tokens=False).ids[
            :input_len
        ]
        prompts.append(tokenizer.decode(ids))
    return prompts


async def one_request(client: httpx.AsyncClient, args, prompt: str) -> Result:
    body = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.output_len,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,  # vLLM: always generate exactly max_tokens (Ollama ignores it)
    }
    start = time.perf_counter()
    last = start
    res = Result(ok=False)
    chunks = 0
    try:
        async with client.stream("POST", "/v1/completions", json=body) as r:
            if r.status_code != 200:
                res.error = f"HTTP {r.status_code}"
                res.e2e = time.perf_counter() - start
                return res
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                if data.get("usage"):
                    res.output_tokens = data["usage"].get("completion_tokens", 0)
                choices = data.get("choices") or []
                if not choices or not choices[0].get("text"):
                    continue
                now = time.perf_counter()
                if res.ttft is None:
                    res.ttft = now - start
                else:
                    res.itls.append(now - last)
                last = now
                chunks += 1
        res.e2e = time.perf_counter() - start
        res.output_tokens = res.output_tokens or chunks  # fall back to chunk count
        res.ok = res.ttft is not None
    except httpx.HTTPError as exc:
        res.error = type(exc).__name__
        res.e2e = time.perf_counter() - start
    return res


async def run_level(
    args, prompts: list[str], concurrency: int
) -> tuple[list[Result], float]:
    queue: asyncio.Queue[str] = asyncio.Queue()
    for p in prompts:
        queue.put_nowait(p)
    results: list[Result] = []
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    async with httpx.AsyncClient(
        base_url=args.base_url,
        headers=headers,
        timeout=600,
        limits=httpx.Limits(max_connections=concurrency + 4),
    ) as client:

        async def worker():
            while not queue.empty():
                results.append(await one_request(client, args, queue.get_nowait()))

        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - start
    return results, wall


def pct(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def summarise(
    label: str, concurrency: int, results: list[Result], wall: float, args
) -> dict:
    ok = [r for r in results if r.ok]
    ttft = [r.ttft for r in ok]
    tpot = [(r.e2e - r.ttft) / (r.output_tokens - 1) for r in ok if r.output_tokens > 1]
    itl = [x for r in ok for x in r.itls]
    e2e = [r.e2e for r in ok]
    out_tokens = sum(r.output_tokens for r in ok)

    def ms(x):
        return None if x is None else round(x * 1000, 1)

    return {
        "label": label,
        "model": args.model,
        "concurrency": concurrency,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "requests": len(results),
        "errors": len(results) - len(ok),
        "mean_output_tokens": round(out_tokens / len(ok), 1) if ok else 0,
        "ttft_p50_ms": ms(pct(ttft, 50)),
        "ttft_p95_ms": ms(pct(ttft, 95)),
        "ttft_p99_ms": ms(pct(ttft, 99)),
        "tpot_p50_ms": ms(pct(tpot, 50)),
        "tpot_p95_ms": ms(pct(tpot, 95)),
        "itl_p95_ms": ms(pct(itl, 95)),
        "e2e_p50_s": None if not e2e else round(pct(e2e, 50), 2),
        "e2e_p95_s": None if not e2e else round(pct(e2e, 95), 2),
        "output_tok_s": round(out_tokens / wall, 1),
        "requests_per_s": round(len(ok) / wall, 3),
        "wall_s": round(wall, 1),
    }


async def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible server.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="model name as the server knows it")
    ap.add_argument(
        "--label", required=True, help="variant name, e.g. awq / gptq / bf16"
    )
    ap.add_argument("--api-key", default="")
    ap.add_argument("--tokenizer-revision", default="main")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--concurrency", default="1,8,32,64")
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument(
        "--requests", type=int, default=0, help="per level; default max(32, 8xC)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    tokenizer = Tokenizer.from_pretrained(
        args.tokenizer, revision=args.tokenizer_revision
    )
    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    # Warm-up: one short request so the first level does not include a cold start.
    warm = make_prompts(tokenizer, 1, 16, seed=-1)
    await run_level(argparse.Namespace(**{**vars(args), "output_len": 4}), warm, 1)

    for c in [int(x) for x in args.concurrency.split(",")]:
        n = args.requests or max(32, 8 * c)
        prompts = make_prompts(tokenizer, n, args.input_len, seed=args.seed * 1000 + c)
        results, wall = await run_level(args, prompts, c)
        summary = summarise(args.label, c, results, wall, args)
        errors = [r.error for r in results if not r.ok][:5]
        (out_dir / f"bench_c{c}.json").write_text(
            json.dumps(
                {
                    "summary": summary,
                    "errors_sample": errors,
                    "raw": [
                        {k: v for k, v in asdict(r).items() if k != "itls"}
                        for r in results
                    ],
                },
                indent=2,
            )
        )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
