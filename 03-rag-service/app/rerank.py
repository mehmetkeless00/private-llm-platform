"""Cross-encoder reranker: reads question and chunk *together* and scores the pair.

Embeddings encode question and chunk separately (fast, but the two never "see" each
other); a cross-encoder is too slow for the whole corpus but fine for the top ~20
candidates. ms-marco-MiniLM-L-6-v2: 80 MB ONNX model on CPU via fastembed (no PyTorch).
"""

import os

RERANK_MODEL = os.environ.get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")


class Reranker:
    def __init__(self, model: str = RERANK_MODEL, cache_dir: str = "model_cache") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # heavy import, lazy

        self.model = model
        self.encoder = TextCrossEncoder(model, cache_dir=cache_dir)

    def rerank(self, question: str, hits: list[dict]) -> list[dict]:
        if not hits:
            return []
        scores = list(self.encoder.rerank(question, [h["text"] for h in hits]))
        ranked = sorted(zip(scores, hits, strict=True), key=lambda p: p[0], reverse=True)
        return [{**h, "score": float(s)} for s, h in ranked]
