"""Which jurisdiction a question is about, from place names in it.

Tenancy rules differ by country and by state (NSW: 60 days' notice for a rent increase,
Victoria: 90), and embeddings match the topic much more strongly than the place name. So
when a question names a place, retrieval is limited to that place's documents.

Rules, not a model: transparent, instant, and easy to test. Unknown places -> no filter.
"""

import re

# Longest / most specific names first: "New South Wales" must not also count as "Wales".
# Each pattern maps to the regions it allows (a country allows all of its states).
_PATTERNS: list[tuple[str, list[str]]] = [
    (r"new south wales|\bnsw\b", ["au-nsw"]),
    (r"queensland|\bqld\b", ["au-qld"]),
    (r"victoria(n)?\b|\bvic\b", ["au-vic"]),
    (r"australia(n)?\b", ["au-nsw", "au-qld", "au-vic"]),
    (r"new zealand|\bnz\b|aotearoa", ["nz"]),
    (r"scotland|scottish", ["scot"]),
    (r"england|english|wales|welsh|united kingdom|britain|british|\buk\b", ["uk"]),
    (r"united states|\bamerica(n)?\b|\busa\b", ["us"]),
]
# "US" only in capitals: lowercase "us" is a pronoun ("can my landlord evict us?").
_US_CAPS = re.compile(r"\bU\.?S\.?A?\b")


def detect_regions(question: str) -> list[str] | None:
    """Allowed regions for the question, or None if it names no known place."""
    text = question.lower()
    found: list[str] = []
    for pattern, regions in _PATTERNS:
        if re.search(pattern, text):
            found += [r for r in regions if r not in found]
            text = re.sub(pattern, " ", text)  # consumed: "new south wales" is not "wales"
    if _US_CAPS.search(question) and "us" not in found:
        found.append("us")
    return found or None
