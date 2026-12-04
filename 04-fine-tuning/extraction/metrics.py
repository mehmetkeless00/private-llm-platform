"""Scoring model answers against silver labels, field by field.

Per field, each prediction is one of:
  correct      : gold value, predicted the same value
  wrong        : gold value, predicted a different value
  missed       : gold value, predicted null
  hallucinated : gold null, predicted a value   <- the failure we care most about
  correct_null : gold null, predicted null
precision = correct / predicted non-null, recall = correct / gold non-null, F1 from both.
"""

import json
import re

from extraction.labels import FIELDS

OUTCOMES = ("correct", "wrong", "missed", "hallucinated", "correct_null")


def parse_answer(text: str) -> tuple[dict | None, bool]:
    """(parsed object, strict). strict = the whole answer is JSON. Otherwise the first
    {...} block is tried (models like to add 'Here is the JSON:' or ``` fences)."""
    try:
        obj = json.loads(text)
        return (obj, True) if isinstance(obj, dict) else (None, False)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return (obj, False) if isinstance(obj, dict) else (None, False)
        except json.JSONDecodeError:
            pass
    return None, False


def normalize(field: str, value):
    """Compare meaning, not formatting: "874" == 874, "seattle " == "Seattle",
    "wa" == "WA", "" / "null" / "none" / "N/A" == null."""
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        if v.lower() in ("", "null", "none", "n/a", "unknown", "not stated"):
            return None
        value = v
    if field in ("bedrooms", "bathrooms", "square_feet", "price_usd_month"):
        if isinstance(value, bool):
            return None
        if isinstance(value, str):
            value = value.replace(",", "").replace("$", "")
            m = re.fullmatch(r"\d+(\.\d+)?", value)
            if not m:
                return ("unparsed", value)
        return float(value)
    if field == "pets_allowed":
        return str(value).lower().replace(" ", "_")
    if field == "state":
        return str(value).upper()
    return str(value).lower().replace("-", " ")


def outcome(field: str, gold, pred) -> str:
    g, p = normalize(field, gold), normalize(field, pred)
    if g is None:
        return "correct_null" if p is None else "hallucinated"
    if p is None:
        return "missed"
    return "correct" if g == p else "wrong"


def score_example(gold: dict, answer: str) -> dict:
    """One model answer -> parse result + outcome per field. Unparseable JSON counts as
    null for every field (missed where gold has a value)."""
    obj, strict = parse_answer(answer)
    pred = obj or {}
    return {
        "json_valid": obj is not None,
        "json_strict": strict,
        "extra_keys": sorted(set(pred) - set(FIELDS)),
        "fields": {f: outcome(f, gold[f], pred.get(f)) for f in FIELDS},
        "prediction": obj,
    }


def _prf(c: dict) -> dict:
    predicted = c["correct"] + c["wrong"] + c["hallucinated"]
    gold = c["correct"] + c["wrong"] + c["missed"]
    p = c["correct"] / predicted if predicted else 0.0
    r = c["correct"] / gold if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    nulls = c["hallucinated"] + c["correct_null"]
    total = sum(c.values())
    return {
        "precision": round(p, 3),
        "recall": round(r, 3),
        "f1": round(f1, 3),
        "accuracy": round((c["correct"] + c["correct_null"]) / total, 3) if total else 0.0,
        "hallucination_rate": round(c["hallucinated"] / nulls, 3) if nulls else 0.0,
        **c,
    }


def summarize(scored: list[dict]) -> dict:
    per_field = {f: dict.fromkeys(OUTCOMES, 0) for f in FIELDS}
    for s in scored:
        for f, o in s["fields"].items():
            per_field[f][o] += 1
    micro = dict.fromkeys(OUTCOMES, 0)
    for c in per_field.values():
        for o in OUTCOMES:
            micro[o] += c[o]
    n = len(scored)
    return {
        "examples": n,
        "json_valid": round(sum(s["json_valid"] for s in scored) / n, 3),
        "json_strict": round(sum(s["json_strict"] for s in scored) / n, 3),
        "all_fields_correct": round(
            sum(all(o in ("correct", "correct_null") for o in s["fields"].values()) for s in scored)
            / n,
            3,
        ),
        "micro": _prf(micro),
        "fields": {f: _prf(c) for f, c in per_field.items()},
    }
