import json

import httpx
import pytest

from app.grounding import validate
from scripts import eval_answers, grounding_eval, rescore_answers


def test_shared_eval_and_preserved_evidence_order():
    q = {"id": "negative", "question": "Is the price £5?", "answerable": False}
    hits = [
        dict(chunk_id="doc:p1:c0", text="The price is £3."),
        dict(chunk_id="doc:p1:c1", text="The price is £5."),
    ]
    text = "The price is £5 [1]."
    result = {"answer": text, "sources": [dict(cited=True, doc_id="doc", page=1)]}
    with httpx.Client() as client:
        row = eval_answers.evaluate(q, result, hits, client)
    assert row["grounding"] == validate(text, [h["text"] for h in hits])
    assert row["ungrounded_numbers"] == ["5"]
    chunks = {h["chunk_id"]: h["text"] for h in reversed(hits)}
    assert rescore_answers.replay(row, chunks) == row["grounding"]
    chunks["doc:p1:c0"] = "different"
    with pytest.raises(ValueError, match="changed"):
        rescore_answers.replay(row, chunks)


def test_no_reconstructed_legacy_context():
    with pytest.raises(ValueError, match="evidence"):
        rescore_answers.replay({"answer": "42 [1].", "cited": ["doc p1"]}, {})


def test_review_blinded_unreviewed_excluded_and_content_bound(tmp_path):
    rows = grounding_eval.load(grounding_eval.DATA)
    path = tmp_path / "review.jsonl"
    grounding_eval.export(rows, path)
    with pytest.raises(FileExistsError):
        grounding_eval.export(rows, path)
    review = grounding_eval.load(path)
    assert all("expected" not in r and r["decision"] == "unreviewed" for r in review)
    assert grounding_eval.reviewed(rows, review) == []
    review[0]["decision"] = "supported"
    with pytest.raises(ValueError):
        grounding_eval.reviewed(rows, review)
    review[0].update(reviewer="test-reviewer", reason="Test only", attested=True)
    assert len(grounding_eval.reviewed(rows, review)) == 1
    review[0]["answer"] = "changed"
    with pytest.raises(ValueError):
        grounding_eval.reviewed(rows, review)


def test_reject_duplicate_labels(tmp_path):
    path = tmp_path / "duplicates.jsonl"
    path.write_text((json.dumps({"id": "duplicate"}) + "\n") * 2)
    with pytest.raises(ValueError):
        grounding_eval.load(path)


def test_legacy_baseline_fallback_and_shared_numbers():
    r = {"question": "Is rent £500?", "answer": "Rent is £500 [9].", "sources": ["Rent is £100."]}
    assert not grounding_eval.legacy_warning(r)
    assert validate(r["answer"], r["sources"])["status"] == "needs_review"
    r.update(question="How much?", answer="Rent is £100.")
    assert not grounding_eval.legacy_warning(r)


def test_paired_comparison_keeps_synthetic_and_reviewed_sets_separate():
    rows = grounding_eval.load(grounding_eval.DATA)
    assert all(r["origin"] == "ai_synthetic" for r in rows)
    assert {r["split"] for r in rows} == {"development", "additional"}
    report = grounding_eval.compare(rows)
    for key in ("legacy", "current"):
        assert sum(report[key][k] for k in ("tp", "fp", "fn", "tn")) == len(rows)
    assert report["claims"] >= len(rows)
    with pytest.raises(ValueError, match="no decisions"):
        grounding_eval.compare([])
