import json

from extraction.labels import FIELDS
from extraction.metrics import outcome, parse_answer, score_example, summarize

GOLD = {"bedrooms": 2, "bathrooms": None, "square_feet": 874, "price_usd_month": None,
        "pets_allowed": None, "city": "Winston Salem", "state": "NC"}  # fmt: skip


def test_parse_strict_fenced_and_garbage():
    assert parse_answer('{"a": 1}') == ({"a": 1}, True)
    assert parse_answer('Here it is:\n```json\n{"a": 1}\n```') == ({"a": 1}, False)
    assert parse_answer("I cannot help") == (None, False)
    assert parse_answer("[1, 2]") == (None, False)


def test_outcomes_and_normalization():
    assert outcome("square_feet", 874, "874") == "correct"
    assert outcome("price_usd_month", 1390, "$1,390") == "correct"
    assert outcome("city", "Winston Salem", "winston-salem") == "correct"
    assert outcome("state", "NC", "nc") == "correct"
    assert outcome("bedrooms", 2, 3) == "wrong"
    assert outcome("bedrooms", 2, None) == "missed"
    assert outcome("price_usd_month", None, 1885) == "hallucinated"
    assert outcome("price_usd_month", None, "N/A") == "correct_null"
    assert outcome("square_feet", 874, "874 sq ft") == "wrong"  # value must be a number


def test_score_and_summary():
    perfect = score_example(GOLD, json.dumps(GOLD))
    invented = score_example(GOLD, json.dumps({**GOLD, "price_usd_month": 1500, "extra": 1}))
    broken = score_example(GOLD, "not json")
    assert perfect["json_strict"] and all(
        o in ("correct", "correct_null") for o in perfect["fields"].values()
    )
    assert invented["fields"]["price_usd_month"] == "hallucinated"
    assert invented["extra_keys"] == ["extra"]
    assert not broken["json_valid"] and broken["fields"]["bedrooms"] == "missed"

    s = summarize([perfect, invented, broken])
    assert s["json_valid"] == round(2 / 3, 3) and s["all_fields_correct"] == round(1 / 3, 3)
    price = s["fields"]["price_usd_month"]
    assert (price["hallucinated"], price["correct_null"]) == (1, 2)
    assert price["hallucination_rate"] == round(1 / 3, 3)
    assert set(s["fields"]) == set(FIELDS)
