import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "eval_retrieval", Path(__file__).parents[1] / "scripts" / "eval_retrieval.py"
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

Q = {"doc_id": "a", "pages": [2, 3]}


def test_rank_of_gold():
    hits = [{"doc_id": "b", "page": 2}, {"doc_id": "a", "page": 1}, {"doc_id": "a", "page": 3}]
    assert ev.rank_of_gold(hits, Q) == 3
    assert ev.rank_of_gold(hits[:2], Q) is None


def test_rank_of_gold_alternative_source():
    q = {**Q, "also": [{"doc_id": "b", "pages": [2]}]}
    hits = [{"doc_id": "c", "page": 1}, {"doc_id": "b", "page": 2}]
    assert ev.rank_of_gold(hits, q) == 2


def test_summarize():
    s = ev.summarize([1, 2, None, 4])
    assert s["hit@1"] == 0.25 and s["hit@3"] == 0.5 and s["hit@5"] == 0.75
    assert s["mrr"] == round((1 + 0.5 + 0.25) / 4, 3)


def test_numbers_grounded():
    spec2 = importlib.util.spec_from_file_location(
        "eval_answers", Path(__file__).parents[1] / "scripts" / "eval_answers.py"
    )
    ea = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ea)
    assert ea.numbers_in("£50,000 within 24-48 hours [1][3]") == {"50000", "24", "48"}
    assert ea.numbers_in("Valid 10 years [3] (uk_09_how_to_sell_a_home, page 4).") == {"10"}
    assert ea.ungrounded_numbers("Within 7 days [1].", ["must give it back within 7 days"]) == []
    assert ea.ungrounded_numbers("Within 14 days [1].", ["within 7 days"]) == ["14"]
    assert ea.ungrounded_numbers("No, only once a year [2].", ["once per year"]) == []
