"""Grounding decisions use only the numbered evidence supplied with this answer."""

import pytest

from app import grounding
from app.answer import answer


def validate(text, *sources):
    return grounding.validate(text, list(sources))


def test_question_cannot_validate_an_unsupported_figure(monkeypatch):
    monkeypatch.setattr("app.answer.generate", lambda *args: "The fee is 999 [7].")
    hits = [{"doc_id": "x", "page": 1, "text": "The fee is 5.", "score": 1}]
    result = answer("Is the fee 999?", hits)
    assert result["unverified_numbers"] == ["999"]
    assert result["grounding"]["claims"][0]["invalid_citations"] == ["[7]"]


@pytest.mark.parametrize("ref", ["[0]", "[2]", "[-1]", "[A]", "[1,2]", "[1", "[1.5]"])
def test_invalid_reference(ref):
    r = validate(f"Rent is £500 {ref}.", "Rent is £500.")
    assert r["status"] == "needs_review"
    assert r["claims"][0]["invalid_citations"]
    assert r["unverified_numbers"] == ["500"]


def test_claim_scope_and_metrics():
    r = validate(
        "Rent is £500 [1][1][2]. Pets are allowed. The fee is £20 [1].",
        "Rent is £500.",
        "Pets are allowed. The fee is £20.",
    )
    assert len(r["claims"]) == 3
    assert r["claims"][0]["supported_by"] == [1]
    assert r["claims"][1]["missing_citation"]
    assert r["unverified_numbers"] == ["20"]
    assert r["metrics"] == pytest.approx(
        {"citation_precision": 1 / 3, "citation_recall": 1 / 3, "citation_coverage": 2 / 3}
    )
    assert r["status"] == "needs_review"


@pytest.mark.parametrize(
    "claim,source",
    [
        ("Alice pays £500", "Bob pays £500. Alice pays £200."),
        ("The deposit is £500", "Rent is £500 and the deposit is £200."),
        ("The deposit is £500", "The deposit is $500."),
        ("Return within 7 days", "Return within 7 weeks."),
        ("Interest is 5%", "Interest is £5."),
        ("Notice is 7 days", "Notice is 7 weeks and repairs take 3 days."),
        ("Rent is £500 per month", "Rent is £500 per week."),
        ("Victoria requires 60 days", "NSW requires 60 days. Victoria requires 90 days."),
        ("The maximum fee is £5", "The minimum fee is £5."),
        ("Pets are allowed", "Pets are not allowed."),
        ("Repairs are free", "Pets are allowed."),
    ],
)
def test_wrong_association(claim, source):
    r = validate(claim + " [1].", source)
    assert r["status"] == "needs_review"
    assert not r["claims"][0]["supported_by"]
    if any(c.isdigit() for c in claim):
        assert r["unverified_numbers"]


def test_no_cross_sentence_or_cross_source_evidence():
    r = validate("Rent is £20 [1]. Deposit is £10 [2].", "Rent is £10.", "Deposit is £20.")
    assert r["unverified_numbers"] == ["10", "20"]
    assert r["metrics"]["citation_recall"] == 0


def test_conflicting_uncited_chunk_is_warning_only():
    r = validate("The deposit is £50 [1].", "The deposit is £50.", "The deposit is £90.")
    claim = r["claims"][0]
    assert claim["supported_by"] == [1] and claim["conflicting_sources"] == [2]
    assert r["status"] == "needs_review"


def test_unrelated_entities_are_not_a_conflict():
    r = validate("Alice pays £1,200.50. [1]", "Alice pays £1200.50.", "Bob pays £500.")
    assert r["status"] == "supported"
    assert r["unverified_numbers"] == []


def test_negated_conflict():
    r = validate("Pets are allowed [1][2].", "Pets are allowed.", "Pets are not allowed.")
    assert r["claims"][0]["conflicting_sources"] == [2]
    assert r["metrics"]["citation_precision"] == 0.5


def test_missing_reference_cannot_borrow_evidence():
    r = validate("The deposit is £50.", "The deposit is £50.")
    assert r["unverified_numbers"] == ["50"]
    assert r["metrics"]["citation_coverage"] == 0


def test_abstention_is_not_perfect_support():
    r = validate("I don't know based on the documents.")
    assert r["status"] == "abstained"
    assert not r["claims"] and all(v is None for v in r["metrics"].values())
    assert validate("", "Rent is £500.")["status"] == "needs_review"


def test_quantities_keep_binding_inside_one_sentence():
    r = validate(
        "Rent is £400 and the deposit is £900 [1].", "Rent is £900 and the deposit is £400."
    )
    assert len(r["claims"]) == 2 and r["unverified_numbers"] == ["400", "900"]


def test_two_independent_links_in_same_sentence():
    r = validate("Rent is £400 [1] and pets are allowed [2].", "Rent is £400.", "Pets are allowed.")
    assert r["status"] == "supported" and len(r["claims"]) == 2


def test_wrong_entity_role():
    r = validate("Alice pays Bob £400 [1].", "Bob pays Alice £400.")
    assert r["status"] == "needs_review"


def test_no_citation_inheritance_across_statements():
    r = validate("Rent is £400. Pets are allowed [1].", "Rent is £400. Pets are allowed.")
    assert r["claims"][0]["missing_citation"] and r["unverified_numbers"] == ["400"]


def test_duplicate_amount_swapped_between_topics():
    r = validate("Rent is £900 [1].", "The deposit is £900, with rent of £500.")
    assert r["status"] == "needs_review"


def test_unknown_claim_with_number_does_not_validate_another_claim():
    r = validate("Rent is £400 [1]. A cat costs £40 [1].", "Rent is £400.")
    assert r["unverified_numbers"] == ["40"]
    assert r["metrics"]["citation_recall"] == 0.5


def test_long_reference_and_refusal_with_extra_text():
    assert (
        validate("Pets are allowed [" + "9" * 5000 + "].", "Pets are allowed.")["status"]
        == "needs_review"
    )
    assert validate("I don't know based on the documents. Rent is £20.")["status"] == "needs_review"


def test_context_free_match_must_not_combine_citations():
    r = validate("The garage costs £90 [1][2].", "The garage costs £20.", "Parking costs £90.")
    assert r["unverified_numbers"] == ["90"]
    assert r["metrics"]["citation_precision"] == 0


@pytest.mark.parametrize(
    "claim,source",
    [
        ("The fee is £500", "Rent is £500 with a fee of £25."),
        ("Ana pays £250", "Ana and Bob pay £100 and £250 respectively. Ana pays £100."),
        ("Parking is free", "Parking is free only on weekends."),
        ("Pets are allowed", "Pets are allowed except in studios."),
        ("The fee is £10", "The fee is £10 if paid online."),
        ("The deposit is £20", "The deposit is up to £20."),
        ("Rent is £200", "Rent is £200 and £300 for Sam and Ali respectively."),
    ],
)
def test_incomplete_binding_or_missing_qualification(claim, source):
    assert validate(claim + " [1].", source)["status"] == "needs_review"


def test_clause_prefix_and_separated_source_list():
    r = validate("According to [1], rent is £400.", "Rent is £400.")
    assert r["status"] == "supported"
    r = validate("Rent is £400 [1], [2].", "Rent is £400.", "Rent is £400.")
    assert r["status"] == "supported"
    assert r["claims"][0]["supported_by"] == [1, 2]


def test_paragraph_break_does_not_assign_next_citation_to_previous_sentence():
    r = validate("Rent is £400.\n[1] Pets are allowed.", "Rent is £400. Pets are allowed.")
    assert r["claims"][0]["missing_citation"]
    assert r["claims"][1]["supported_by"] == [1]
