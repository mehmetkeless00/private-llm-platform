"""Text -> vectors with a local Ollama embedding model (/api/embed)."""

import os

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
BATCH_SIZE = 32  # texts per request: bigger batches are faster, but one slow request blocks more


class Embedder:
    def __init__(
        self,
        model: str = EMBED_MODEL,
        base_url: str = OLLAMA_URL,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.client = client or httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(120, connect=2),
            transport=httpx.HTTPTransport(retries=2),  # retries connect errors only
        )
        self._dim: int | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            resp = self.client.post("/api/embed", json={"model": self.model, "input": batch})
            resp.raise_for_status()
            got = resp.json()["embeddings"]
            if len(got) != len(batch):
                raise ValueError(f"asked for {len(batch)} embeddings, got {len(got)}")
            vectors.extend(got)
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    @property
    def dim(self) -> int:
        """Vector size of the model (768 for nomic-embed-text, 1024 for bge-m3)."""
        if self._dim is None:
            self._dim = len(self.embed_one("dimension probe"))
        return self._dim
