"""Async load test for the OpenAI-compatible endpoint.

For each concurrency level, N workers send streaming requests in a closed loop (a worker
sends its next request as soon as the previous one finishes). Per request we measure
TTFT and total latency; per level we report p50/p95 and aggregate throughput.

Usage:
    API_KEY=dev-key python scripts/load_test.py --label parallel1
    python scripts/load_test.py --concurrency 1,4 --requests 8 --max-tokens 32

Raw per-request rows go to results/load_test_raw.csv, the summary to results/load_test.csv.
"""

import argparse
import asyncio
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

PROMPTS = [
    "List three things to check before renting a flat.",
    "Describe a two-bedroom apartment in a few sentences.",
    "What is the difference between a lease and a rental agreement?",
    "Give three tips for first-time home buyers.",
    "Explain what a security deposit is.",
    "What makes a neighbourhood good for families?",
    "Name three questions to ask a landlord.",
    "Summarise the pros and cons of buying versus renting.",
]

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass
class RequestResult:
    label: str
    concurrency: int
    request_id: int
    ok: bool
    status: int
    ttft_s: float | None
    latency_s: float
    output_chunks: int  # content chunks streamed ~= output tokens with Ollama
    error: str = ""


async def one_request(
    client: httpx.AsyncClient, args, label: str, concurrency: int, request_id: int
) -> RequestResult:
    body = {
        "messages": [{"role": "user", "content": PROMPTS[request_id % len(PROMPTS)]}],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": True,
    }
    start = time.perf_counter()
    ttft = None
    chunks = 0
    try:
        async with client.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                await r.aread()
                return RequestResult(
                    label, concurrency, request_id, False, r.status_code, None,
                    time.perf_counter() - start, 0, r.text[:200],
                )  # fmt: skip
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                delta = json.loads(line[6:])["choices"][0]["delta"]
                if delta.get("content"):
                    chunks += 1
                    if ttft is None:
                        ttft = time.perf_counter() - start
        return RequestResult(
            label, concurrency, request_id, True, 200, ttft, time.perf_counter() - start, chunks
        )
    except httpx.HTTPError as exc:
        return RequestResult(
            label, concurrency, request_id, False, 0, None,
            time.perf_counter() - start, chunks, type(exc).__name__,
        )  # fmt: skip


async def run_level(args, label: str, concurrency: int, n_requests: int):
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(n_requests):
        queue.put_nowait(i)
    results: list[RequestResult] = []

    headers = {"Authorization": f"Bearer {args.api_key}"}
    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(
        base_url=args.base_url, headers=headers, timeout=300, limits=limits
    ) as client:

        async def worker():
            while not queue.empty():
                i = queue.get_nowait()
                results.append(await one_request(client, args, label, concurrency, i))

        start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - start
    return results, wall


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile; fine for small samples and easy to explain."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summarise(label: str, concurrency: int, results: list[RequestResult], wall: float) -> dict:
    ok = [r for r in results if r.ok]
    lat = [r.latency_s for r in ok]
    ttft = [r.ttft_s for r in ok if r.ttft_s is not None]
    per_request_tps = [
        (r.output_chunks - 1) / (r.latency_s - r.ttft_s)
        for r in ok
        if r.ttft_s is not None and r.output_chunks > 1 and r.latency_s > r.ttft_s
    ]
    total_tokens = sum(r.output_chunks for r in ok)

    def r3(x):
        return None if x is None else round(x, 3)

    return {
        "label": label,
        "concurrency": concurrency,
        "requests": len(results),
        "errors": len(results) - len(ok),
        "latency_p50_s": r3(percentile(lat, 50)),
        "latency_p95_s": r3(percentile(lat, 95)),
        "ttft_p50_s": r3(percentile(ttft, 50)),
        "ttft_p95_s": r3(percentile(ttft, 95)),
        "per_request_tok_s_p50": r3(percentile(per_request_tps, 50)),
        "throughput_tok_s": r3(total_tokens / wall),
        "requests_per_s": r3(len(ok) / wall),
        "wall_s": r3(wall),
    }


def append_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument(
        "--requests", type=int, default=0, help="per level; default max(8, 2 x concurrency)"
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--label", default="run", help="name of the setup, e.g. parallel1")
    args = parser.parse_args()

    # Warm-up: load the model so the first level does not measure a cold start.
    print("warm-up...", flush=True)
    await run_level(args, "warmup", 1, 1)

    summaries = []
    for c in [int(x) for x in args.concurrency.split(",")]:
        n = args.requests or max(8, 2 * c)
        results, wall = await run_level(args, args.label, c, n)
        append_csv(RESULTS_DIR / "load_test_raw.csv", [asdict(r) for r in results])
        s = summarise(args.label, c, results, wall)
        summaries.append(s)
        print(json.dumps(s), flush=True)
    append_csv(RESULTS_DIR / "load_test.csv", summaries)


if __name__ == "__main__":
    asyncio.run(main())
