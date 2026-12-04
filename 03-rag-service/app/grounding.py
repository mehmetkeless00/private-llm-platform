"""Number grounding: numbers in an answer that its cited sources do not contain.

In this domain the key facts are numbers (days, weeks, £, %), and an invented number is
the most harmful hallucination. The eval showed a retrieval-score threshold cannot catch
an answer like "the rate is 12%, £240,000" (the topic is in the corpus, the figure is not),
but this check can. It is cheap (no model) and is returned as a warning, not a refusal:
it also flags harmless numbers such as a law's year ("Act 2019"), ~2 of 48 correct answers.
"""

import re

CITATION = re.compile(r"\[\d+\]")
# The model often repeats the source label "(uk_09_how_to_sell_a_home, page 4)": those
# numbers are not claims, so they are removed before checking.
SOURCE_LABEL = re.compile(r"\b[a-z]{2}_\d+_[a-z0-9_]+|\bpages? \d+", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers_in(text: str) -> set[str]:
    """'£50,000 within 24-48 hours [1]' -> {'50000', '24', '48'} (citations ignored)."""
    text = SOURCE_LABEL.sub(" ", CITATION.sub(" ", text))
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def ungrounded_numbers(answer: str, source_texts: list[str]) -> list[str]:
    """Numbers the answer states that appear in none of the texts. Blind to wrong claims
    without numbers."""
    return sorted(numbers_in(answer) - numbers_in(" ".join(source_texts)))
