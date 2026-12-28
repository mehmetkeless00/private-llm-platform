"""BM25 keyword search over chunk texts, in memory.

Dense embeddings match meaning; BM25 matches exact words. Rare words (a place name like
"Queensland", "Form 4A", "pCi/L") get a high IDF weight, which is what embeddings miss.
Pure Python: ~1,300 chunks index in well under a second. A big corpus would use Qdrant
sparse vectors instead of rebuilding this in every process.
"""

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its me my of on or "
    "the their there this to under what when which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        """chunks: payload dicts with at least "text" (as returned by ChunkStore)."""
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(c["text"])) for c in chunks]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / len(chunks) if chunks else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(chunks)
        # Lucene's IDF: rare terms weigh much more, never negative
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query_terms: list[str], i: int) -> float:
        tf, norm = self.tfs[i], self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
        return sum(
            self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in query_terms if t in tf
        )

    def search(
        self,
        query: str,
        k: int,
        doc_id: str | None = None,
        regions: list[str] | None = None,
    ) -> list[dict]:
        if not self.avg_len:
            return []
        terms = tokenize(query)
        scored = []
        for i, c in enumerate(self.chunks):
            if doc_id and c["doc_id"] != doc_id:
                continue
            if regions is not None and c.get("region") not in (*regions, None):
                continue
            if (s := self.score(terms, i)) > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        return [{"score": s, **self.chunks[i]} for s, i in scored[:k]]
