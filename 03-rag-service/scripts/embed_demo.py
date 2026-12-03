"""First look at embeddings: turn sentences into vectors with a local Ollama model and
compare them with cosine similarity. Standard library only.

    ollama pull nomic-embed-text
    python3 scripts/embed_demo.py
"""

import json
import math
import os
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

SETS = {
    "English": [
        "2-bedroom apartment for sale in Kadikoy",
        "Flat for sale on the Asian side of Istanbul",
        "The weather is very nice today",
    ],
    "Turkish": [
        "Kadıköy'de satılık 2+1 daire",
        "İstanbul Anadolu yakasında satılık konut",
        "Bugün hava çok güzel",
    ],
}


def embed(texts: list[str]) -> list[list[float]]:
    body = json.dumps({"model": MODEL, "input": texts}).encode()
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)["embeddings"]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main() -> None:
    for name, sentences in SETS.items():
        vectors = embed(sentences)
        print(f"\n== {name} ({MODEL}, {len(vectors[0])} dimensions) ==")
        print("first 5 numbers of sentence 1:", [round(x, 3) for x in vectors[0][:5]])
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):
                score = cosine(vectors[i], vectors[j])
                print(f"{score:.3f}  {sentences[i]!r}  <->  {sentences[j]!r}")


if __name__ == "__main__":
    main()
