import hashlib
import uuid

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


def pytest_addoption(parser):
    parser.addoption(
        "--qdrant-docker",
        metavar="LOCAL_CONTEXT",
        help="Run storage tests in a fresh local Qdrant container",
    )
    parser.addoption(
        "--replay-corpus",
        action="store_true",
        help="Re-ingest the checked public corpus into disposable Qdrant",
    )


@pytest.fixture(scope="session")
def sandbox(request):
    context = request.config.getoption("--qdrant-docker")
    if not context:
        if request.config.getoption("--replay-corpus"):
            pytest.fail("--replay-corpus requires --qdrant-docker")
        yield None
        return
    from disposable_qdrant import Sandbox

    with Sandbox(context).running() as server:
        yield server


@pytest.fixture
def store(sandbox):
    if sandbox:
        client = QdrantClient(url=sandbox.url, trust_env=False, check_compatibility=False)
    else:
        client = QdrantClient(":memory:")
    store = ChunkStore(client, collection="test_" + uuid.uuid4().hex)
    try:
        yield store
    finally:
        try:
            if sandbox and store.client.collection_exists(store.collection):
                store.client.delete_collection(store.collection)
        finally:
            store.client.close()
