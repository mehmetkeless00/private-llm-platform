import json

import httpx

URL = "http://127.0.0.1:11434/api/generate"

payload = {
    "model": "llama3.2:3b",
    "prompt": "Name three rooms in a house.",
    "stream": True,
}

with httpx.stream("POST", URL, json=payload, timeout=60) as response:
    for line in response.iter_lines():
        chunk = json.loads(line)
        print(chunk["response"], end="", flush=True)