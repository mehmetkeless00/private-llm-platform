import pytest

from extraction.labels import counts_in, label, listing_text, this_unit


def row(title="Apartment", body="Nice place.", **cols):
    base = {"title": title, "body": body, "bedrooms": "null", "bathrooms": "null",
            "square_feet": "null", "price": "null", "currency": "USD", "price_type": "Monthly",
            "pets_allowed": "null", "cityname": "null", "state": "null"}  # fmt: skip
    return {**base, **cols}


def test_counts_in_reads_digits_words_and_studio():
    assert counts_in("Two BR, One BA", r"br\b") == {2.0}
    assert counts_in("2-bd apartment, studio also available", r"bd\b|bed") == {2.0, 0.0}


def test_bedrooms_from_title_even_if_body_lists_options():
    r = row("Attractive One BR, One BA", "Our one-, two- and 3 beds homes.", bedrooms="1")
    assert label(r)["bedrooms"] == 1


def test_bedrooms_ambiguous_body_is_null():
    # The building offers several sizes: the text does not say which one this unit is.
    r = row("Apartment", "Our community of one, 2 and 3 beds apartments.", bedrooms="3")
    assert label(r)["bedrooms"] is None


def test_other_units_are_ignored():
    body = ("Square footage: 1180 square ft. "
            "More units available: two Bd / 2 Bedrooms 1,165 sq. feet for $1,551/mo")  # fmt: skip
    r = row(body=body, bedrooms="2", square_feet="1180", price="1551")
    lab = label(r)
    assert (lab["bedrooms"], lab["square_feet"], lab["price_usd_month"]) == (None, 1180, None)
    assert "1,551" not in this_unit(body)


def test_column_value_not_in_text_is_null():
    # The site says 1885 but the text never states a price: training on 1885 = guessing.
    r = row("Two BR", "Great location.", price="1885", bedrooms="2")
    assert label(r) == {**label(row()), "bedrooms": 2}
    assert label(r)["price_usd_month"] is None


@pytest.mark.parametrize(
    "body,price,expected",
    [
        ("Rent is $1,390/mo", "1390", 1390),
        ("Monthly rental rates range from $1600We have 1 beds", "1600", 1600),  # glued template
        ("Rent is $13,900", "1390", None),  # a different number that starts the same
        ("Price from: 1,469.", "1469", None),  # no $: building's starting price, not stated
    ],
)
def test_price(body, price, expected):
    assert label(row(body=body, price=price))["price_usd_month"] == expected


def test_square_feet_needs_a_size_word():
    assert label(row(body="unit number: 874", square_feet="874"))["square_feet"] is None
    assert label(row(body="874 sq-ft", square_feet="874"))["square_feet"] == 874
    assert (
        label(row(body="Square footage: 1,126 square ft", square_feet="1126"))["square_feet"]
        == 1126
    )


@pytest.mark.parametrize(
    "text,col,expected",
    [
        ("Cats allowed, smaller dogs allowed", "Cats,Dogs", "cats_and_dogs"),
        ("Pet OK!", "Cats,Dogs", None),  # pets, but which ones is not stated
        ("We have a dog park", "Cats,Dogs", None),  # text says dogs only, column says both
        ("NO PETS.", "None", "no"),
    ],
)
def test_pets(text, col, expected):
    assert label(row(body=text, pets_allowed=col))["pets_allowed"] == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("located at 1717 12th Ave, Seattle, 98122, WA", "WA"),
        ("in Seattle, Washington", "WA"),
        ("Pet OK! wa wa", None),  # lower-case 'wa' or a stray code is not an address
    ],
)
def test_state(text, expected):
    assert label(row(body=text, state="WA"))["state"] == expected


def test_city_hyphen_and_html_entities():
    r = row(body="Apartments in Winston-Salem &amp; Clemmons", cityname="Winston Salem")
    assert label(r)["city"] == "Winston Salem"
    assert "&amp;" not in listing_text(r)


def test_bathroom_decimals_and_halves():
    from extraction.labels import BATH_NOUNS, counts_in

    assert counts_in("Two BR, 2.50 BA, safe", BATH_NOUNS) == {2.5}
    assert counts_in("Four BR 2 1/Two BA.", BATH_NOUNS) == {2.5}
    assert counts_in("2 1/2 baths", BATH_NOUNS) == {2.5}
