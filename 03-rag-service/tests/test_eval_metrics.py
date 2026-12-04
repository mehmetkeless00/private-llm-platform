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
