"""Conservative English citation checks over ordered, authorized source texts.

A supported link is a lexical match, not a determination of truth. Never add the
question or another source to the evidence for a link.
"""

import re
from dataclasses import dataclass
from decimal import Decimal

REFUSAL = "I don't know based on the documents."
REFERENCE = re.compile(r"\[[^\[\]\n]*(?:\]|$)|[\[\]]", re.MULTILINE)
VALID = re.compile(r"\[([1-9][0-9]{0,5})\]")
SOURCE_LABEL = re.compile(r"\b[a-z]{2}_\d+_[a-z0-9_]+|\bpages? \d+", re.I)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
QUANTITY = re.compile(
    r"(?:(?P<currency>[£$€])\s*)?(?P<value>(?<!\d)-?\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?P<scale>million|billion|thousand)\b)?"
    r"(?:\s*(?P<unit>%|(?:percent|days?|weeks?|months?|years?|hours?|minutes?|"
    r"pounds?|dollars?|euros?|usd|gbp|eur|sq\.? ft|square feet)\b))?"
    r"(?:\s*(?:per\s+|/)\s*(?P<period>day|week|month|year)\b)?",
    re.I,
)
UNITS = {
    "£": "gbp",
    "pound": "gbp",
    "$": "usd",
    "dollar": "usd",
    "€": "eur",
    "euro": "eur",
    "percent": "%",
    "sq. ft": "sq ft",
    "square feet": "sq ft",
}
STOP = set(
    "a an the be by for to in of at it its on per with is are was were can must will"
    " should has have do does within according from this that as and or".split()
)
NEGATIVE = {"no", "not", "never", "cannot", "prohibited", "forbidden", "without"}
SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+|\s+(?:but|whereas|while)\s+")
COORD = re.compile(r",\s+|\s+and\s+")
QUALIFIERS = re.compile(
    r"\b(?:only|except|unless|if|subject to|up to|at (?:least|most)|more than|less than|"
    r"maximum|minimum|provided that|excluding|until|before|after|respectively)\b"
)


def references(text: str, count: int) -> tuple[list[int], list[str]]:
    valid, invalid = [], []
    for m in REFERENCE.finditer(text):
        token = m[0]
        match = VALID.fullmatch(token)
        if match and int(match[1]) <= count:
            n = int(match[1])
            if n not in valid:
                valid.append(n)
        elif token not in invalid:
            invalid.append(token)
    return valid, invalid


def split_claims(text: str) -> list[str]:
    # "Rent is £500. [1]" belongs to the preceding sentence. A source label at
    # the start of a new sentence ("[2] states ...") stays with that sentence.
    text = re.sub(r"([.!?])[ \t]+((?:\[\d+\][ \t]*)+)(?=$|[.!?]|[A-Z])", r" \2\1 ", text)
    claims = []
    for sentence in SPLIT.split(text.strip()):
        parts = COORD.split(sentence)
        if len(parts) > 1 and all(
            NUMBER.search(plain)
            or ("[" in p and any(term not in STOP for term in re.findall(r"\w+", plain.lower())))
            or re.search(r"\b(?:is|are|must|can|has|requires)\b", plain, re.I)
            for p in parts
            for plain in [REFERENCE.sub("", p)]
        ):
            # A trailing citation can cover coordinated quantities in one sentence.
            tail = re.search(r"(?:\[\d+\]\s*)+[.!?]?$", sentence)
            for p in parts[:-1]:
                claims.append(p + " " + tail[0] if tail and "[" not in p else p)
            sentence = parts[-1]
        if sentence.strip(" .;!?\n"):
            claims.append(sentence.strip())
    return claims


@dataclass(frozen=True)
class Fact:
    terms: frozenset[str]
    order: tuple[str, ...]
    negative: bool
    qualifiers: tuple[str, ...]
    amounts: tuple[tuple[str, str, str, str], ...]


def fact(text: str) -> Fact:
    text = SOURCE_LABEL.sub(" ", REFERENCE.sub(" ", text)).lower().replace("n't", " not")
    amounts = []
    for m in QUANTITY.finditer(text):
        unit = (m["unit"] or "").rstrip("s") if m["unit"] != "usd" else "usd"
        unit = UNITS.get(unit, unit)
        currency = m["currency"]
        if currency:
            unit = UNITS[currency] + unit
        value = m["value"].rstrip(",").replace(",", "")
        amounts.append((value, unit, m["scale"] or "", m["period"] or ""))
    words = re.findall(r"[^\W\d_]+", QUANTITY.sub(" ", text))
    ordered = tuple(w for w in words if w not in STOP and w not in NEGATIVE)
    return Fact(
        frozenset(ordered),
        ordered,
        bool(set(words) & NEGATIVE),
        tuple(QUALIFIERS.findall(text)),
        tuple(amounts),
    )


def matches(a, b):
    return Decimal(a[0]) == Decimal(b[0]) and a[1:] == b[1:]


def supports(claim: Fact, evidence: Fact) -> bool:
    if not claim.terms and not claim.amounts:
        return False
    if not claim.terms <= evidence.terms or claim.negative != evidence.negative:
        return False
    # Dropping a condition or a bound can turn a limited rule into a universal one.
    if claim.qualifiers != evidence.qualifiers:
        return False
    # Retain word order to distinguish e.g. payer and payee.
    sequence = iter(evidence.order)
    if not all(term in sequence for term in claim.order):
        return False
    # Matching the ordered list avoids swapping two amounts within the same clause.
    if claim.amounts:
        return len(claim.amounts) == len(evidence.amounts) and all(
            matches(a, b) for a, b in zip(claim.amounts, evidence.amounts, strict=True)
        )
    return True


def conflicts(claim: Fact, evidence: Fact) -> bool:
    if not claim.terms or claim.terms != evidence.terms:
        return False
    if claim.negative != evidence.negative:
        return True
    return len(claim.amounts) == len(evidence.amounts) == 1 and not matches(
        claim.amounts[0], evidence.amounts[0]
    )


def metrics(claims: list[dict]) -> dict:
    links = sum(len(c["citations"]) + len(c["invalid_citations"]) for c in claims)
    return {
        "citation_precision": sum(len(c["supported_by"]) for c in claims) / links
        if links
        else None,
        "citation_recall": sum(bool(c["supported_by"]) for c in claims) / len(claims)
        if claims
        else None,
        "citation_coverage": sum(bool(c["citations"]) for c in claims) / len(claims)
        if claims
        else None,
    }


def validate(answer: str, source_texts: list[str]) -> dict:
    abstained = answer.strip() == REFUSAL
    evidence = [[fact(s) for s in split_claims(text)] for text in source_texts]
    claims = []
    unsupported = set()
    for sentence in [] if abstained else split_claims(answer):
        refs, invalid = references(sentence, len(evidence))
        claim = fact(sentence)
        supported = [n for n in refs if any(supports(claim, f) for f in evidence[n - 1])]
        conflicting = [
            n for n, items in enumerate(evidence, 1) if any(conflicts(claim, f) for f in items)
        ]
        numbers = sorted({a[0] for a in claim.amounts}) if not supported else []
        unsupported.update(numbers)
        claims.append(
            {
                "text": sentence,
                "citations": refs,
                "invalid_citations": invalid,
                "missing_citation": not refs,
                "supported_by": supported,
                "conflicting_sources": conflicting,
                "unverified_numbers": numbers,
            }
        )
    ok = bool(claims) and all(
        c["supported_by"]
        and c["supported_by"] == c["citations"]
        and not c["invalid_citations"]
        and not c["conflicting_sources"]
        for c in claims
    )
    return {
        "status": "abstained" if abstained else "supported" if ok else "needs_review",
        "claims": claims,
        "unverified_numbers": sorted(unsupported),
        "metrics": metrics(claims),
    }
