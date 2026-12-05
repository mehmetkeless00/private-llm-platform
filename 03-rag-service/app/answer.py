"""Generation step of RAG: retrieved chunks -> numbered sources -> LLM answer with [n] citations."""

import os
import re

import httpx

from app.grounding import ungrounded_numbers
from app.llm_backend import LLM_API, OLLAMA_URL, make_client  # noqa: F401 (scripts import OLLAMA_URL)

CHAT_MODEL = os.environ.get("CHAT_MODEL", "llama3.2:3b")
NUM_CTX = 4096  # room for ~5 chunks of ~260 tokens + instructions + answer
MAX_ANSWER_TOKENS = 400

SYSTEM_PROMPT = """You answer questions about real-estate documents.
Rules:
- Use ONLY the numbered sources below. Do not use outside knowledge.
- After every sentence that uses a source, cite it like [1] or [1][3].
- The answer may need a simple inference from the sources, for example a yes/no from a
  stated limit, rule or deadline. Give that answer and cite the source.
- Only if the sources are about something else, reply exactly: I don't know based on the documents.
- Be short: 1-4 sentences."""

CITATION = re.compile(r"\[(\d+)\]")


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    """hits: results of ChunkStore.search (doc_id, page, text). Number = position + 1."""
    sources = "\n\n".join(
        f"[{i}] ({h['doc_id']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )
    user = f"Sources:\n\n{sources}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    """Citation numbers used in the answer, in order, without duplicates. Numbers that point
    to no source (the model invented [7] when there were 3) are dropped."""
    seen: list[int] = []
    for m in CITATION.finditer(answer):
        n = int(m.group(1))
        if 1 <= n <= n_sources and n not in seen:
            seen.append(n)
    return seen


def generate(messages: list[dict], client: httpx.Client | None = None, api: str = LLM_API) -> str:
    client = client or make_client(180)
    if api == "openai":
        # temperature 0: same question + same sources -> same answer (easier to evaluate).
        # The context size (num_ctx) is not an OpenAI parameter: the gateway sets it per model.
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": CHAT_MODEL,
                "messages": messages,
                "temperature": 0,
                "max_tokens": MAX_ANSWER_TOKENS,
            },
        )
        resp.raise_for_status()
        return (resp.json()["choices"][0]["message"]["content"] or "").strip()
    resp = client.post(
        "/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": MAX_ANSWER_TOKENS},
        },
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def answer(
    question: str, hits: list[dict], client: httpx.Client | None = None, api: str = LLM_API
) -> dict:
    if not hits:
        return {
            "answer": "I don't know based on the documents.",
            "sources": [],
            "unverified_numbers": [],
        }
    text = generate(build_messages(question, hits), client, api)
    used = cited_numbers(text, len(hits))
    sources = [
        {
            "n": i,
            "doc_id": h["doc_id"],
            "page": h["page"],
            "score": round(h["score"], 3),
            "snippet": h["text"][:200],
            "cited": i in used,
        }
        for i, h in enumerate(hits, 1)
    ]
    # Numbers the user typed ("a £2 million home") are not claims of the model.
    checked = [h["text"] for i, h in enumerate(hits, 1) if i in used] or [h["text"] for h in hits]
    return {
        "answer": text,
        "sources": sources,
        "unverified_numbers": ungrounded_numbers(text, [*checked, question]),
    }
