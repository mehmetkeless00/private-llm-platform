import httpx
import respx

from app.answer import answer, build_messages, cited_numbers

HITS = [
    {"doc_id": "guide", "page": 2, "text": "Rent can rise once per year.", "score": 0.8},
    {"doc_id": "guide", "page": 3, "text": "Pets need permission.", "score": 0.5},
]


def test_sources_are_numbered_with_doc_and_page():
    user = build_messages("How often?", HITS)[1]["content"]
    assert "[1] (guide, page 2)\nRent can rise once per year." in user
    assert "[2] (guide, page 3)" in user
    assert user.endswith("Question: How often?")


def test_cited_numbers_dedup_and_drop_invalid():
    assert cited_numbers("Yes [2]. Also [1][2]. See [7].", n_sources=3) == [2, 1]


@respx.mock
def test_answer_marks_cited_sources():
    respx.post("http://ollama/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": "Once a year [1]."}})
    )
    out = answer("How often?", HITS, client=httpx.Client(base_url="http://ollama"))
    assert out["answer"] == "Once a year [1]."
    assert [s["cited"] for s in out["sources"]] == [True, False]


def test_no_hits_means_no_llm_call():
    assert answer("Anything?", []) == {
        "answer": "I don't know based on the documents.",
        "sources": [],
    }
