"""Day 2: compare quantization variants on local Ollama (decode tok/s, prefill, memory).

Each model is loaded alone (others unloaded), warmed up, then measured N times.
Two passes in opposite order reduce the effect of drifting system load on an 8 GB laptop.

Usage: python scripts/quant_bench.py   ->  results/local_quant.csv
"""

import csv
import statistics
from pathlib import Path

import httpx

OLLAMA = "http://127.0.0.1:11434"
MODELS = ["llama3.2:3b", "llama3.2:3b-instruct-q8_0", "llama3.2:1b"]
PROMPT = "Describe a two-bedroom apartment for a rental listing in about 120 words."
RUNS = 5
OPTIONS = {"num_predict": 128, "num_ctx": 2048, "temperature": 0}
OUT = Path(__file__).resolve().parent.parent / "results" / "local_quant.csv"


def generate(client: httpx.Client, model: str, **extra) -> dict:
    body = {"model": model, "prompt": PROMPT, "stream": False, "options": OPTIONS, **extra}
    r = client.post(f"{OLLAMA}/api/generate", json=body)
    r.raise_for_status()
    return r.json()


def unload_all(client: httpx.Client) -> None:
    for m in client.get(f"{OLLAMA}/api/ps").json()["models"]:
        client.post(f"{OLLAMA}/api/generate", json={"model": m["name"], "keep_alive": 0})


def loaded_size_gb(client: httpx.Client, model: str) -> float:
    for m in client.get(f"{OLLAMA}/api/ps").json()["models"]:
        if m["name"] == model:
            return m["size"] / 1e9
    return float("nan")


def bench(client: httpx.Client, model: str, pass_no: int) -> dict:
    unload_all(client)
    cold = generate(client, model)  # first call loads the model: measures cold start
    decode, prefill_ms = [], []
    for _ in range(RUNS):
        d = generate(client, model, raw=False, keep_alive="5m")
        decode.append(d["eval_count"] / (d["eval_duration"] / 1e9))
        prefill_ms.append(d["prompt_eval_duration"] / 1e6)
    info = client.post(f"{OLLAMA}/api/show", json={"model": model}).json()["details"]
    row = {
        "model": model,
        "pass": pass_no,
        "params": info.get("parameter_size"),
        "quantization": info.get("quantization_level"),
        "loaded_size_gb": round(loaded_size_gb(client, model), 2),
        "cold_load_s": round(cold["load_duration"] / 1e9, 2),
        "prefill_ms_median": round(statistics.median(prefill_ms), 1),
        "decode_tok_s_median": round(statistics.median(decode), 1),
        "decode_tok_s_min": round(min(decode), 1),
        "decode_tok_s_max": round(max(decode), 1),
    }
    print(row, flush=True)
    return row


def main() -> None:
    rows = []
    with httpx.Client(timeout=300) as client:
        for pass_no, order in enumerate([MODELS, list(reversed(MODELS))], start=1):
            for model in order:
                rows.append(bench(client, model, pass_no))
        unload_all(client)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
