"""Question -> ranked chunks. One place for every retrieval option, used by both the API
and the eval scripts, so what is measured is exactly what is served.

dense   : embedding similarity in Qdrant (baseline)
bm25    : keyword match (app/bm25.py)
hybrid  : both lists merged with Reciprocal Rank Fusion
+ region_filter : only chunks of the place named in the question (app/regions.py)
+ rerank        : cross-encoder re-scores the top candidates (app/rerank.py)
"""

from dataclasses import dataclass

from app.bm25 import BM25
from app.regions import detect_regions
from app.store import ChunkStore

MODES = ("dense", "bm25", "hybrid")


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str = "dense"
    region_filter: bool = False
    rerank: bool = False
    candidates: int = 20  # per list, before fusion / reranking

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

    @property
    def name(self) -> str:
        return "+".join([self.mode] + ["region"] * self.region_filter + ["rerank"] * self.rerank)


def rrf(lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over the lists. Uses only
    ranks, so cosine scores (0-1) and BM25 scores (0-30) need no common scale."""
    fused: dict[str, float] = {}
    first: dict[str, dict] = {}
    for hits in lists:
        for rank, h in enumerate(hits, 1):
            fused[h["chunk_id"]] = fused.get(h["chunk_id"], 0.0) + 1 / (k + rank)
            first.setdefault(h["chunk_id"], h)
    order = sorted(fused, key=fused.get, reverse=True)
    return [{**first[c], "score": fused[c]} for c in order]


class Retriever:
    def __init__(self, embedder, store: ChunkStore, config: RetrievalConfig, reranker=None):
        if config.rerank and reranker is None:
            raise ValueError("config.rerank needs a reranker")
        self.embedder, self.store, self.config, self.reranker = embedder, store, config, reranker
        self._bm25: BM25 | None = None
        self._versions: set[str] = set()

    def invalidate(self) -> None:
        """Call after an upload or delete: the BM25 index is rebuilt on the next search."""
        self._bm25 = None

    @property
    def bm25(self) -> BM25:
        versions = {m["active"] for m in self.store.manifests()}
        if self._bm25 is None or versions != self._versions:
            self._bm25 = BM25(self.store.all_chunks())
            self._versions = versions
        return self._bm25

    def search(self, question: str, k: int, doc_id: str | None = None) -> list[dict]:
        cfg = self.config
        regions = detect_regions(question) if cfg.region_filter else None
        n = max(k, cfg.candidates) if (cfg.rerank or cfg.mode == "hybrid") else k
        vector = self.embedder.embed_one(question) if cfg.mode in ("dense", "hybrid") else None
        lists = []
        with self.store.lock:
            if vector is not None:
                lists.append(self.store.search(vector, k=n, doc_id=doc_id, regions=regions))
            if cfg.mode in ("bm25", "hybrid"):
                lists.append(self.bm25.search(question, k=n, doc_id=doc_id, regions=regions))
        hits = rrf(lists) if len(lists) > 1 else lists[0]
        if cfg.rerank:
            hits = self.reranker.rerank(question, hits)
        return hits[:k]
