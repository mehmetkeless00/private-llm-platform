"""Text -> vectors with a local embedding model: Ollama's /api/embed, or /v1/embeddings
through an OpenAI-compatible gateway (see app/llm_backend.py)."""

import os

import httpx

from app.llm_backend import LLM_API, LLM_API_KEY, LLM_BASE_URL, make_client

EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
BATCH_SIZE = 32  # texts per request: bigger batches are faster, but one slow request blocks more


class Embedder:
    def __init__(
        self,
        model: str = EMBED_MODEL,
        base_url: str = LLM_BASE_URL,
        client: httpx.Client | None = None,
        api: str = LLM_API,
        api_key: str = LLM_API_KEY,
    ) -> None:
        self.model = model
        self.api = api
        self.client = client or make_client(120, base_url, api_key)
        self._dim: int | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            got = self._embed_batch(batch)
            if len(got) != len(batch):
                raise ValueError(f"asked for {len(batch)} embeddings, got {len(got)}")
            vectors.extend(got)
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        if self.api == "openai":
            resp = self.client.post("/v1/embeddings", json={"model": self.model, "input": batch})
            resp.raise_for_status()
            # OpenAI format: {"data": [{"index": i, "embedding": [...]}, ...]}; sort by index
            # instead of trusting the order.
            return [d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])]
        resp = self.client.post("/api/embed", json={"model": self.model, "input": batch})
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    @property
    def dim(self) -> int:
        """Vector size of the model (768 for nomic-embed-text, 1024 for bge-m3)."""
        if self._dim is None:
            self._dim = len(self.embed_one("dimension probe"))
        return self._dim
