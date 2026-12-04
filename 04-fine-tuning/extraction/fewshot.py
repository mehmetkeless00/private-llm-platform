"""Base + RAG: retrieve the most similar labelled TRAINING listings as few-shot examples.

Similarity is BM25 over words (digits removed): listings from the same site template and
the same kind of wording ("Pet OK!", "More units available") are found, so the examples show
how that kind of text is labelled, including which fields stay null.
Only the train split is indexed; the group split guarantees no test listing has a
near-copy there, so this is retrieval, not leakage.
"""

import math
import re
from collections import Counter

WORD = re.compile(r"[a-z]+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


class FewShotIndex:
    def __init__(self, examples: list[tuple[str, dict]], k1: float = 1.5, b: float = 0.75):
        """examples: (listing text, label) pairs from the train split."""
        self.examples = examples
        self.k1, self.b = k1, b
        self.docs = [Counter(words(text)) for text, _ in examples]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def score(self, query: Counter, i: int) -> float:
        d, norm = self.docs[i], self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
        return sum(self.idf[w] * d[w] * (self.k1 + 1) / (d[w] + norm) for w in query if w in d)

    def search(self, text: str, k: int = 3) -> list[tuple[str, dict]]:
        """The k most similar train examples, most similar LAST (closest to the question,
        where small models pay the most attention)."""
        q = Counter(words(text))
        scores = [(self.score(q, i), i) for i in range(len(self.docs))]
        top = sorted(scores, reverse=True)[:k]
        return [self.examples[i] for _, i in reversed(top)]


def listing_of(example: dict) -> str:
    """The listing text inside a data/*.jsonl example (user turn without 'Listing:\\n')."""
    return example["messages"][-2]["content"].removeprefix("Listing:\n")
