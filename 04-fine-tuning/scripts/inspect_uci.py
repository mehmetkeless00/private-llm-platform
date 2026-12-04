"""Inspect the UCI "Apartment for Rent Classified" CSV: is it usable for
listing text -> structured JSON?

python -I scripts/inspect_uci.py path/to/apartments_for_rent_classified_100K.csv

The key question: is each label actually *stated in the text*? A field that is not in
the text cannot be extracted, only guessed; training on it teaches the model to invent.
"""

import collections
import csv
import re
import statistics
import sys

csv.field_size_limit(10**7)


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def num_in(value: str, text: str) -> bool:
    """1,390 / 1390 / 1390.0 all match '1390'."""
    v = value.split(".")[0]
    return v in re.sub(r"(?<=\d),(?=\d{3})", "", text)


NUM = {"0": "0|zero", "1": "1|one", "2": "2|two", "3": "3|three", "4": "4|four", "5": "5|five"}


def count_stated(value: str, nouns: str, text: str) -> bool:
    """'2' bedrooms: '2 bed', 'two br', '2-bd', 'Two BR'; 0 bedrooms = 'studio'.
    1.5 bathrooms: '1.5 ba'."""
    if value in ("", "null"):
        return False
    whole = value.removesuffix(".0")
    if whole == "0" and "bed" in nouns:
        return "studio" in text
    words = NUM.get(whole, re.escape(whole))
    return re.search(rf"\b({words})[- ]?({nouns})", text) is not None


def main() -> None:
    rows = load(sys.argv[1])
    n = len(rows)
    print(f"rows: {n}")
    for col in ("category", "source", "currency", "price_type", "fee", "pets_allowed"):
        print(col, collections.Counter(r[col] for r in rows).most_common(6))

    lengths = [len(r["body"].split()) for r in rows]
    q = statistics.quantiles(lengths, n=10)
    print(f"body words: p10={q[0]:.0f} median={statistics.median(lengths):.0f} p90={q[-1]:.0f}")
    print(f"duplicate bodies: {n - len({r['body'] for r in rows})}")
    templ = sum(r["body"].startswith("This unit is located at") for r in rows)
    print(f"template 'This unit is located at...': {templ} ({templ / n:.0%})")

    def rate(name, pred, have):
        sub = [r for r in rows if have(r)]
        ok = sum(pred(r) for r in sub)
        present, stated = len(sub) / n, ok / max(len(sub), 1)
        print(f"  {name:<12} label present {present:6.1%}   stated in text {stated:6.1%}")

    print("label stated in title+body (exact-ish match):")
    t = lambda r: (r["title"] + " " + r["body"]).lower()  # noqa: E731
    rate("price", lambda r: num_in(r["price"], t(r)), lambda r: r["price"] not in ("", "null"))
    rate(
        "square_feet",
        lambda r: num_in(r["square_feet"], t(r)),
        lambda r: r["square_feet"] not in ("", "null"),
    )
    rate(
        "bedrooms",
        lambda r: count_stated(r["bedrooms"], "bed|br|bd", t(r)),
        lambda r: r["bedrooms"] not in ("", "null"),
    )
    rate(
        "bathrooms",
        lambda r: count_stated(r["bathrooms"], "bath|ba", t(r)),
        lambda r: r["bathrooms"] not in ("", "null"),
    )
    rate(
        "cityname",
        lambda r: r["cityname"].lower() in t(r),
        lambda r: r["cityname"] not in ("", "null"),
    )
    rate(
        "state",
        lambda r: re.search(r"\b" + r["state"].lower() + r"\b", t(r)) is not None,
        lambda r: r["state"] not in ("", "null"),
    )
    rate(
        "pets",
        lambda r: bool(re.search(r"\b(cat|dog|pet)", t(r))),
        lambda r: r["pets_allowed"] not in ("", "null", "None"),
    )
    rate(
        "amenities",
        lambda r: any(a.lower().split()[0] in t(r) for a in r["amenities"].split(",") if a.strip()),
        lambda r: r["amenities"] not in ("", "null"),
    )

    # Near-duplicates: same community text with a different unit number / size / price.
    # Normalised body = digits removed. Big groups must stay on one side of the split.
    groups = collections.Counter(re.sub(r"\d+", "#", r["body"]) for r in rows)
    sizes = sorted(groups.values(), reverse=True)
    print(
        f"\nnear-duplicate groups (digits ignored): {len(groups)} distinct bodies for {n} rows;"
        f" largest groups {sizes[:5]}; rows in groups of >=10: {sum(x for x in sizes if x >= 10)}"
    )

    non_template = [r for r in rows if not r["body"].startswith("This unit is located at")]
    print(f"\nexamples (non-template, {len(non_template)} rows):")
    for r in non_template[1000:1003]:
        keep = (
            "title",
            "body",
            "bedrooms",
            "bathrooms",
            "square_feet",
            "price",
            "pets_allowed",
            "amenities",
            "cityname",
            "state",
        )
        print({k: r[k][:500] for k in keep}, "\n")


if __name__ == "__main__":
    main()
