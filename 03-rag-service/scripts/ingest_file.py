"""Ingest local files into Qdrant and ask questions against them (no API server needed).

python scripts/ingest_file.py doc.pdf other.pdf -q "What is the deposit cap?" -q "..."
"""

import argparse
import os
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.embeddings import Embedder  # noqa: E402
from app.ingest import ingest  # noqa: E402
from app.store import ChunkStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("-q", "--question", action="append", default=[])
    ap.add_argument("-k", type=int, default=3)
    args = ap.parse_args()

    url = os.environ.get("QDRANT_URL")
    store = ChunkStore(QdrantClient(url=url) if url else QdrantClient(":memory:"))
    embedder = Embedder()

    for path in args.files:
        t0 = time.perf_counter()
        r = ingest(path.stem, path.name, path.read_bytes(), embedder, store)
        print(f"{path.name}: {r.pages} pages ({r.empty_pages} empty) -> {r.chunks} chunks "
              f"in {time.perf_counter() - t0:.1f} s")  # fmt: skip

    for q in args.question:
        print(f"\nQ: {q}")
        for h in store.search(embedder.embed_one(q), k=args.k):
            snippet = h["text"][:160].replace("\n", " ")
            print(f"  {h['score']:.3f}  {h['doc_id']} p{h['page']}: {snippet}...")


if __name__ == "__main__":
    main()
