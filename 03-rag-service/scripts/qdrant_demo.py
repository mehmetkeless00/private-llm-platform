"""Week 2 Day 5: embed 20 sentences, store them in Qdrant, run similarity queries.

Runs Qdrant in-process (qdrant-client local mode), so no Docker is needed yet:
    python scripts/qdrant_demo.py                   # in-memory
    QDRANT_URL=http://localhost:6333 python scripts/qdrant_demo.py   # a Qdrant server
"""

import os
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `app` importable
from app.embeddings import Embedder  # noqa: E402

COLLECTION = "demo_sentences"

# 20 short facts in 4 topics (5 each). A good embedding model should return same-topic
# sentences for each query, even when the query shares few words with them.
SENTENCES = [
    # renting
    "A tenant must receive the deposit protection certificate within 30 days.",
    "The landlord has to give written notice before increasing the rent.",
    "Renters can ask for repairs when the heating does not work.",
    "A holding deposit is capped at one week's rent.",
    "Tenants may keep a pet unless the landlord has a good reason to refuse.",
    # buying
    "First-time buyers should get a mortgage agreement in principle early.",
    "A conveyancer checks the legal title before you exchange contracts.",
    "Stamp duty is a tax paid when you buy a property above a price threshold.",
    "A home survey can reveal damp, subsidence or roof problems.",
    "Completion is the day the money is transferred and you get the keys.",
    # energy and safety
    "Rented homes need a smoke alarm on every floor used as living space.",
    "An energy performance certificate rates a building from A to G.",
    "Gas appliances must be checked every year by a registered engineer.",
    "Carbon monoxide alarms are required in rooms with a fixed combustion appliance.",
    "Better insulation lowers heating bills and improves the energy rating.",
    # unrelated (distractors)
    "The football match was postponed because of heavy rain.",
    "This pasta recipe needs garlic, olive oil and fresh basil.",
    "The museum opens at nine and closes at six on weekdays.",
    "Regular exercise improves sleep quality.",
    "The train to the airport leaves every fifteen minutes.",
]

QUERIES = [
    "How long does my landlord have to protect my deposit?",  # renting, few shared words
    "What happens on the day I move into the house I bought?",  # buying: completion
    "Is a CO detector mandatory?",  # safety: abbreviation, no shared words
    "How do I make my flat cheaper to heat?",  # energy
]


def main() -> None:
    embedder = Embedder()
    url = os.environ.get("QDRANT_URL")
    client = QdrantClient(url=url) if url else QdrantClient(":memory:")

    t0 = time.perf_counter()
    vectors = embedder.embed(SENTENCES)
    print(f"embedded {len(SENTENCES)} sentences with {embedder.model} "
          f"({len(vectors[0])} dims) in {time.perf_counter() - t0:.2f} s")  # fmt: skip

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    client.upsert(
        COLLECTION,
        points=[
            PointStruct(id=i, vector=v, payload={"text": s, "topic": i // 5})
            for i, (s, v) in enumerate(zip(SENTENCES, vectors, strict=True))
        ],
    )

    topics = ["renting", "buying", "energy/safety", "unrelated"]
    for q in QUERIES:
        hits = client.query_points(COLLECTION, query=embedder.embed_one(q), limit=3).points
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  {h.score:.3f}  [{topics[h.payload['topic']]}] {h.payload['text']}")


if __name__ == "__main__":
    main()
