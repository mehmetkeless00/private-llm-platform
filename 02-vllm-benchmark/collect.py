"""Collect per-variant results into one table: results/summary.csv.

Reads results/<variant>/bench_c<N>.json, gsm8k.json, env.txt and (on the GPU) the vLLM
server.log for the KV cache size it allocated. One row per variant x concurrency.
"""

import argparse
import csv
import json
import re
from pathlib import Path

# vLLM startup log lines, e.g. "GPU KV cache size: 461,376 tokens" and
# "Maximum concurrency for 4,096 tokens per request: 112.64x". Wording can change
# between versions; missing values are left empty.
KV_TOKENS = re.compile(r"KV cache size:\s*([\d,]+)\s*tokens")
MAX_CONC = re.compile(
    r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.,]+)x"
)


def read_env(path: Path) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition(":")
            env[key.strip()] = value.strip()
    return env


def read_server_log(path: Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text(errors="replace")
    kv, conc = KV_TOKENS.findall(text), MAX_CONC.findall(text)
    return {
        "kv_cache_tokens": int(kv[-1].replace(",", "")) if kv else None,
        "max_concurrency_4k": float(conc[-1].replace(",", "")) if conc else None,
    }


def collect(results: Path) -> list[dict]:
    rows = []
    for variant in sorted(
        p for p in results.iterdir() if p.is_dir() and not p.name.startswith("plots")
    ):
        env = read_env(variant / "env.txt")
        server = read_server_log(variant / "server.log")
        gsm8k_file = variant / "gsm8k.json"
        gsm8k = (
            json.loads(gsm8k_file.read_text())["summary"] if gsm8k_file.exists() else {}
        )
        for bench_file in sorted(
            variant.glob("bench_c*.json"), key=lambda p: int(p.stem.split("_c")[1])
        ):
            s = json.loads(bench_file.read_text())["summary"]
            rows.append(
                {
                    **s,
                    "gsm8k_accuracy": gsm8k.get("accuracy"),
                    "gsm8k_n": gsm8k.get("n"),
                    "kv_cache_tokens": server.get("kv_cache_tokens"),
                    "max_concurrency_4k": server.get("max_concurrency_4k"),
                    "gpu_mem_mib_idle": env.get("gpu_memory_used_mib_idle"),
                    "gpu_mem_mib_after_bench": env.get(
                        "gpu_memory_used_mib_after_bench"
                    ),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    results = Path(args.results)
    rows = collect(results)
    if not rows:
        raise SystemExit(f"no bench_c*.json files under {results}/")
    out = results / "summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
