from extraction.fewshot import FewShotIndex, listing_of, words
from extraction.prompt import messages


def test_words_drop_digits_and_case():
    assert words("2 BR Apartment, $1,200!") == ["br", "apartment"]


def test_search_finds_similar_template_most_similar_last():
    idx = FewShotIndex(
        [
            ("Cozy studio, Pet OK! More units available", {"id": "pets"}),
            ("Square footage: 700 sq ft, unit number: 12, garage", {"id": "sqft"}),
            ("Monthly rental rates range from $900", {"id": "template"}),
        ]
    )
    hits = idx.search("Square footage: 950 sq. ft, unit number: 7", k=2)
    assert hits[-1][1]["id"] == "sqft"
    assert len(hits) == 2


def test_fewshot_examples_become_chat_turns():
    msgs = messages("new ad", [("old ad", {"bedrooms": 2})])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[2]["content"] == '{"bedrooms": 2}'


def test_listing_of_strips_prefix():
    e = {"messages": messages("Title: x") + [{"role": "assistant", "content": "{}"}]}
    assert listing_of(e) == "Title: x"
