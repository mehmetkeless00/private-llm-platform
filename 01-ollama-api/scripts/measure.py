import argparse
import json
import time

import httpx

URL = "http://127.0.0.1:11434/api/generate"

parser = argparse.ArgumentParser(description="Measure TTFT and tokens/s for an Ollama model.")
parser.add_argument("--model", default="llama3.2:3b")
parser.add_argument("--prompt", default="Name three rooms in a house.")
args = parser.parse_args()

payload = {
    "model": args.model,
    "prompt": args.prompt,
    "stream": True,
}

start = time.perf_counter()
ttft = None  # time to first token; None until the first non-empty token arrives
n_tokens = 0

with httpx.stream("POST", URL, json=payload, timeout=60) as response:
    for line in response.iter_lines():
        chunk = json.loads(line)
        if ttft is None and chunk["response"]:
            ttft = time.perf_counter() - start
        if chunk["response"]:
            n_tokens += 1
        print(chunk["response"], end="", flush=True)

decode_time = time.perf_counter() - start - ttft  # time spent generating after the first token
print(f"\nModel: {args.model}")
print(f"TTFT: {ttft:.3f} s")
print(f"Tokens: {n_tokens}")
print(f"Tokens/s: {n_tokens / decode_time:.1f}")
