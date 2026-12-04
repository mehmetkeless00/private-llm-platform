import hashlib

import pytest
from qdrant_client import QdrantClient

from app.store import ChunkStore


class FakeEmbedder:
    """Deterministic 8-dim vectors from word hashes: texts sharing words are close.
    Lets us test storage and search without Ollama."""

    model = "fake"
    dim = 8

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in text.lower().split():
            v[hashlib.md5(word.encode()).digest()[0] % self.dim] += 1.0
        return v if any(v) else [1.0] + [0.0] * (self.dim - 1)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store() -> ChunkStore:
    return ChunkStore(QdrantClient(":memory:"), collection="test")
