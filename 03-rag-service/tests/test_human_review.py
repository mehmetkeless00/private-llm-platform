"""Use toy inputs only. Never inspect holdout answers while tuning rules."""

import pytest

from scripts import human_review as review


def case():
    return dict(id="sample", question="Sample?", answer="Sample [1]", sources=["Sample."])


def vote(name="test"):
    return dict(
        id="sample",
        digest=review.digest(case()),
        reviewer=name,
        reason="Test only",
        decision="supported",
        attested=True,
        ratings=dict.fromkeys(review.FIELDS, "ok"),
    )


def test_no_labels_or_predictions_for_blank_form():
    row = review.blank(case())
    assert row["decision"] is None
    assert set(row["ratings"].values()) == {None}
    assert not ({"expected", "prediction", "gold_answer"} & row.keys())
    assert review.summarize([case()], [])["reviewed"] == 0


def test_reject_tampered_or_unattested_review():
    for change in (
        dict(attested=False),
        dict(reason=" "),
        dict(digest="changed"),
        dict(ratings={}),
        dict(decision="wrong"),
        dict(reviewer=""),
    ):
        with pytest.raises(ValueError):
            review.check(case(), vote() | change)
    with pytest.raises(ValueError):
        review.check(case() | {"sources": ["altered"]}, vote())


def test_disagreement_is_not_consensus():
    other = vote("second")
    other["ratings"]["numerical_accuracy"] = "issue"
    other["decision"] = "needs_review"
    result = review.summarize([case()], [vote(), other])
    assert result["disagreements"] == {"sample": ["decision", "numerical_accuracy"]}
    assert result["consensus"] == 0
    with pytest.raises(ValueError):
        review.summarize([case()], [vote(), vote()])


def test_uncertain_votes_and_single_reviews_are_not_consensus():
    assert review.summarize([case()], [vote()])["consensus"] == 0
    assert review.summarize([case()], [vote(), vote("two")])["consensus"] == 1
    result = review.summarize([case()], [vote() | {"decision": "uncertain"}])
    assert result["uncertain"] == 1 and result["consensus"] == 0


def test_review_resumes_without_overwriting(monkeypatch, tmp_path):
    answers = iter(["o"] * len(review.FIELDS) + ["s", "Test only", "yes"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    path = tmp_path / "review.jsonl"
    review.collect([case()], "sample", path)
    review.collect([case()], "sample", path)
    assert len(review.load(path)) == 1
    with pytest.raises(ValueError):
        review.collect([case()], "someone-else", path)


def test_metrics_only_consider_agreed_reviews():
    a = vote()
    b = vote("second")
    assert review.summarize([case()], [a])["agreed_scores"] is None
    assert review.summarize([case()], [a, b])["agreed_scores"]["tn"] == 1
    b["decision"] = "needs_review"
    assert review.summarize([case()], [a, b])["agreed_scores"] is None
    with pytest.raises(ValueError):
        review.check(case(), a | {"decision": "uncertain", "attested": False})


def test_manifest_rejects_hidden_labels_and_reused_questions():
    row = dict(
        id="toy",
        question="Topic?",
        answer="Answer",
        pages=["public p1"],
        digest="hash",
        origin="public_prompt_ai",
    )
    review.check_input(row, set(), set())
    for change, questions, pages in [
        ({"expected": "supported"}, set(), set()),
        ({"decision": "supported"}, set(), set()),
        ({}, {"topic?"}, set()),
        ({}, set(), {"public p1"}),
    ]:
        with pytest.raises(ValueError):
            review.check_input(row | change, questions, pages)


def test_no_prediction_during_review(monkeypatch, tmp_path):
    monkeypatch.setattr(review, "validate", lambda *_: pytest.fail("leaked prediction"))
    monkeypatch.setattr("builtins.input", lambda _: "q")
    with pytest.raises(SystemExit):
        review.collect([case()], "toy", tmp_path / "unused.jsonl")
    assert not (tmp_path / "unused.jsonl").exists()
