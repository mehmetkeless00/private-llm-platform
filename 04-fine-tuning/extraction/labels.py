"""Silver labels for listing text -> JSON.

The CSV columns come from the listing site, not from the text. Rule: a field gets the
column value only if the text states it, otherwise null (see DATASET.md). Each check
below answers "does the text state this value?" for one field.
"""

import html
import re

FIELDS = (
    "bedrooms",
    "bathrooms",
    "square_feet",
    "price_usd_month",
    "pets_allowed",
    "city",
    "state",
)
PETS = ("cats", "dogs", "cats_and_dogs", "no")


STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
    "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey",
    "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota",
    "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee",
    "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
    "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}  # fmt: skip


def clean_text(s: str) -> str:
    """HTML entities ('&amp;', '&#39;') -> characters; collapse whitespace."""
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def fix_template(body: str) -> str:
    """The 'This unit is located at' template glues sentences together:
    '..., 10538, NYMonthly rental rates range from $1600We have 1 beds ...'."""
    body = re.sub(r"(?<=\S)(Monthly rental rates)", r". \1", body)
    return re.sub(r"(?<=\S)(We have )", r". \1", body)


def listing_text(row: dict) -> str:
    """What the model sees: title + body, cleaned the same way for every use."""
    return f"Title: {clean_text(row['title'])}\n\n{fix_template(clean_text(row['body']))}"


MORE_UNITS = re.compile(r"more units available:.*", re.IGNORECASE | re.DOTALL)


def this_unit(text: str) -> str:
    """Drop the 'More units available: two Bd / 2 Bedrooms 1,165 sq. feet for $1,551/mo'
    tail: those are other units, and the prompt tells the model to ignore them."""
    return MORE_UNITS.sub("", text)


def _number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _digits(v: float) -> str:
    """874.0 -> '874'; with an optional thousands comma: 1390 -> '1,?390'."""
    s = str(int(v))
    return s if len(s) <= 3 else f"{s[:-3]},?{s[-3:]}"


WORD_VALUE = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
BED_NOUNS = r"bed|br\b|bd\b|bdrm"
BATH_NOUNS = r"bath|ba\b"


def counts_in(text: str, nouns: str) -> set[float]:
    """All counts the text gives for a noun, including lists and ranges:
    'Two BR' -> {2}; 'one, 2 and 3 beds' -> {1, 2, 3}; 'one - three beds' -> {1, 3};
    'studio' -> {0} for bedrooms; '2.50 BA' and '2 1/2 BA' -> {2.5}."""
    low = re.sub(r"\b(\d+) 1/(?:2|two)\b", r"\1.5", text.lower())  # '2 1/2 BA', '2 1/Two BA'
    num = rf"\d+(?:\.\d+)?|{'|'.join(WORD_VALUE)}"  # '2.50 BA' is 2.5, not 50
    sep = r"\s*-?\s*(?:,|and|or|&|to|-)?\s*"
    found = set()
    for m in re.finditer(rf"((?:\b(?:{num})\b{sep})+)\s?-?\s?({nouns})", low):
        for n in re.findall(rf"\b({num})\b", m.group(1)):
            found.add(float(WORD_VALUE.get(n, n)))
    if "bed" in nouns and "studio" in low:
        found.add(0.0)
    return found


def _count(value: str, nouns: str, row: dict) -> int | float | None:
    """The unit's own count, if the text makes it clear:
    1. stated in the title ('Two BR Apartment') -> trusted;
    2. else the body must mention exactly one count for this noun. A body listing the
       building's options ('studio, 1 and 2 beds') does not say which one this unit is."""
    v = _number(value)
    if v is None:
        return None
    title = clean_text(row["title"])
    body = this_unit(fix_template(clean_text(row["body"])))
    if v in counts_in(title, nouns) or counts_in(body, nouns) == {v}:
        return int(v) if v == int(v) else v
    return None


def bedrooms(row: dict, text: str) -> int | None:
    return _count(row["bedrooms"], BED_NOUNS, row)


def bathrooms(row: dict, text: str) -> int | float | None:
    return _count(row["bathrooms"], BATH_NOUNS, row)


def square_feet(row: dict, text: str) -> int | None:
    """Number next to a size word: '874 sq-ft', '701 square feet', 'Square footage: 874'."""
    v = _number(row["square_feet"])
    if not v:
        return None
    n = _digits(v)
    low = text.lower()
    after = re.search(rf"\b{n}\s?(sq|square|sf\b|ft)", low)
    before = re.search(rf"(square footage|sq\.? ?ft\.?|size):?\s*{n}\b", low)
    return int(v) if after or before else None


def price_usd_month(row: dict, text: str) -> int | None:
    """A dollar amount: '$1,390', '$1390/mo'. Only monthly USD rows have a price."""
    if row["currency"] != "USD" or row["price_type"] != "Monthly":
        return None
    v = _number(row["price"])
    if not v:
        return None
    return int(v) if re.search(rf"\$\s?{_digits(v)}(?!,?\d)", text) else None


def pets_allowed(row: dict, text: str) -> str | None:
    """Column 'Cats,Dogs' / 'Cats' / 'Dogs' / 'None', kept only if the text says the same."""
    col = {"Cats,Dogs": "cats_and_dogs", "Cats": "cats", "Dogs": "dogs", "None": "no"}.get(
        row["pets_allowed"]
    )
    if col is None:
        return None
    low = text.lower()
    if col == "no":
        said = re.search(r"no pets|pets? (are )?not allowed|no animals|pets? not permitted", low)
        return "no" if said else None
    cats = re.search(r"\bcats?\b", low) is not None
    dogs = re.search(r"\bdogs?\b", low) is not None
    stated = {(True, True): "cats_and_dogs", (True, False): "cats", (False, True): "dogs"}
    return col if stated.get((cats, dogs)) == col else None


def city(row: dict, text: str) -> str | None:
    c = clean_text(row["cityname"])
    if c in ("", "null"):
        return None
    # 'Winston Salem' in the column, 'Winston-Salem' in the text
    pattern = r"[\s-]".join(re.escape(w) for w in c.lower().split())
    return c if re.search(rf"\b{pattern}\b", text.lower()) else None


def state(row: dict, text: str) -> str | None:
    """Code in address form (', WA', 'WA 98122') or the full name. Case-sensitive code
    check: 'Pet OK!' is not Oklahoma, 'in' is not Indiana."""
    code = row["state"].strip()
    if code not in STATES:
        return None
    as_code = re.search(rf",\s*{code}\b|\b{code},?\s+\d{{5}}\b", text)
    as_name = re.search(rf"\b{STATES[code]}\b", text, re.IGNORECASE)
    return code if as_code or as_name else None


CHECKS = {f: globals()[f] for f in FIELDS}


def label(row: dict) -> dict:
    text = this_unit(listing_text(row))
    return {f: CHECKS[f](row, text) for f in FIELDS}
