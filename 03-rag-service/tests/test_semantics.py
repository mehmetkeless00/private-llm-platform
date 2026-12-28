"""Development regressions. Independent human review data must never be loaded here."""

import pytest

from app.grounding import validate


@pytest.mark.parametrize(
    "claim,source",
    [
        pytest.param("Rent is due on Friday", "Rent is due on Friday for new leases", id="g53"),
        pytest.param("The landlord must enter", "The landlord can enter", id="g58"),
        ("The owner can object", "The owner must object"),
        ("The owner must object", "The owner may object"),
        ("Pets are allowed", "Pets are allowed for registered residents"),
        ("Rent is due on Friday", "Rent is due on Friday during summer"),
        ("Rent is due on Friday", "Rent is due on Friday from June"),
        ("Access is permitted", "Access is permitted when accompanied"),
        ("Entry is allowed", "If rent is overdue, entry is allowed"),
        ("Pets are allowed", "Pets are allowed except when repairs are ongoing"),
        ("Rent is due", "Rent is due only if keys have been delivered"),
        ("Access is allowed if approved", "Access is allowed if approved in writing"),
        ("The landlord may enter", "The landlord may not enter"),
        ("The landlord must not enter", "The landlord need not enter"),
        ("Notice is 2 months", "Notice is 60 days"),
        ("Notice is 7 days", "Notice is 7 working days"),
        ("The minimum is 10 days", "The maximum is 10 days"),
        ("The fee is at most £500", "The fee is less than £500"),
        ("The fee is £500", "The fee is at least £500"),
        ("Rent is £100 per week", "Rent is £100 per month"),
        ("Bob pays £40", "Ana pays £40 and Bob pays £50"),
        ("Bob pays £40", "Ana and Bob pay £40 and £50 respectively"),
        ("Ana pays £50", "Ana and Bob pay £40 and £50 respectively"),
        ("The rent is £400", "The rent is £400 until June"),
        ("Entry is permitted", "Entry is permitted without consent"),
        ("Rent is £500", "Rent is £500 in 2025"),
        ("The tenant can leave", "The tenant should leave"),
    ],
)
def test_missing_scope_or_wrong_relationship(claim, source):
    assert validate(claim + " [1].", [source + "."])["status"] == "needs_review"


@pytest.mark.parametrize(
    "claim,source",
    [
        ("The landlord may enter", "The landlord can enter"),
        ("The landlord cannot enter", "The landlord may not enter"),
        ("The landlord must provide notice", "The landlord is required to provide notice"),
        ("Rent is due on Friday for new leases", "Rent is due on Friday for new leases"),
        ("Notice is 14 days", "Notice is two weeks"),
        ("Notice is 48 hours", "Notice is 2 days"),
        ("Notice is 120 minutes", "Notice is two hours"),
        ("The price is £2 million", "The price is 2,000,000 pounds"),
        ("The fee is at most £50", "The fee is no more than £50"),
        ("The fee is at least £50", "The fee is a minimum of £50"),
        ("The fee is up to £50", "The fee is a maximum of £50"),
        ("The fee is at least £50", "The fee is no less than £50"),
        ("Bob pays £50", "Ana and Bob pay £40 and £50 respectively"),
        ("Ana pays £40", "Ana and Bob pay £40 and £50 respectively"),
        ("Bob pays £50", "Ana pays £40 and Bob pays £50"),
        ("Ana pays £40 and Bob pays £50", "Ana pays £40 and Bob pays £50"),
        ("The lease lasts 12 months", "The lease lasts one year"),
    ],
)
def test_equivalent_phrasing(claim, source):
    assert validate(claim + " [1].", [source + "."])["status"] == "supported"


def test_equal_duration_is_not_conflicting_evidence():
    r = validate("Notice is 14 days [1].", ["Notice is 2 weeks.", "Notice is 14 days."])
    assert r["claims"][0]["conflicting_sources"] == []
    assert r["status"] == "supported"


def test_modal_conflict_triggers_review():
    r = validate("A tenant can leave [1].", ["A tenant may leave.", "A tenant must leave."])
    assert r["claims"][0]["conflicting_sources"] == [2]
    assert r["status"] == "needs_review"


@pytest.mark.parametrize(
    "answer,source",
    [
        ("Yes, the tenant can appeal", "The tenant may appeal"),
        ("The rent is at most £400", "The rent is ≤ £400"),
        ("Tenants must sign", "Tenants have to sign"),
        ("A tenant must sign", "A tenant has to sign"),
        ("Tenants may not enter", "Tenants cannot enter"),
        ("Deposits are at least £900", "Deposits are ≥ £900"),
        ("Within 7 days", "Return the form within 7 days"),
    ],
)
def test_equivalent_rules(answer, source):
    assert validate(answer + " [1].", [source + "."])["status"] == "supported"


@pytest.mark.parametrize(
    "answer,source",
    [
        ("The fee is £50", "The fee is ≤ £50"),
        ("The fee is at least £50", "The fee is > £50"),
        ("The fee is £50", "The fee is > £50"),
        ("The notice expires", "The notice expires on 1 May"),
        ("Access is allowed", "Access is allowed in winter"),
        ("Parking is free", "Parking is free in June"),
        ("A tenant must sign", "A tenant is not required to sign"),
        ("The fee is due", "The fee is due in 3 weeks"),
        ("The cap is 10 days", "The cap is 10 business days"),
        ("The tenant may enter", "The tenant may enter unless consent is withdrawn"),
        ("Ana pays £20 and Bob pays £40", "Ana pays £40 and Bob pays £20"),
    ],
)
def test_lost_limits(answer, source):
    assert validate(answer + " [1].", [source + "."])["status"] == "needs_review"


@pytest.mark.parametrize(
    "claim,evidence",
    [
        ("Pets are not allowed if rent is paid", "Pets are allowed if rent is not paid"),
        ("The tenant may enter", "The tenant may enter but only with consent"),
        ("The tenant may enter", "The tenant may enter but not during repairs"),
        ("Smoking is not allowed", "Smoking is not prohibited"),
        ("Visitors may enter on Monday", "Visitors may enter on Monday 12 June"),
        ("Parking is available", "Parking is available between 8 and 10"),
        ("Access is free", "Access is free on Monday and Tuesday"),
        ("Access is free on Monday", "Access is free on Monday 5"),
    ],
)
def test_conditions_must_apply_to_the_same_action(claim, evidence):
    assert validate(claim + " [1].", [evidence + "."])["status"] == "needs_review"
