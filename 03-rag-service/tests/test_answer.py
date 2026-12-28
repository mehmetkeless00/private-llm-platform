import json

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
    result = answer("Anything?", [])
    assert result.pop("grounding")["status"] == "abstained"
    assert result == {
        "answer": "I don't know based on the documents.",
        "sources": [],
        "unverified_numbers": [],
    }


@respx.mock
def test_answer_flags_invented_numbers():
    # The stamp-duty hallucination from the eval: topic in the sources, figures invented.
    hits = [{"doc_id": "g", "page": 21, "score": 0.8,
             "text": "Stamp Duty is paid on homes costing more than £125,000."}]  # fmt: skip
    respx.post("http://ollama/api/chat").mock(
        return_value=httpx.Response(
            200, json={"message": {"content": "On £2 million the rate is 12%, £240,000 [1]."}}
        )
    )
    out = answer(
        "Stamp duty on a £2 million home?", hits, client=httpx.Client(base_url="http://ollama")
    )
    # The question is never a source of evidence.
    assert out["unverified_numbers"] == ["12", "2", "240000"]


@respx.mock
def test_grounded_numbers_are_not_flagged():
    respx.post("http://ollama/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": "Within 7 days [1]."}})
    )
    hits = [{"doc_id": "g", "page": 1, "score": 0.8, "text": "Return it within 7 days."}]
    out = answer("When?", hits, client=httpx.Client(base_url="http://ollama"))
    assert out["unverified_numbers"] == []


@respx.mock
def test_openai_api_goes_through_chat_completions():
    # LLM_API=openai: the gateway (LiteLLM) path, OpenAI request and response format
    route = respx.post("http://gw/v1/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": " Yes [2]. "}}]}
        )
    )
    out = answer("Pets?", HITS, client=httpx.Client(base_url="http://gw"), api="openai")
    assert out["answer"] == "Yes [2]."
    sent = json.loads(route.calls.last.request.content)
    assert sent["temperature"] == 0 and sent["max_tokens"] == 400
    assert "options" not in sent  # Ollama-only field
