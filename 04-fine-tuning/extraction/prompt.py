"""The one prompt used everywhere: training data, baseline, base+RAG and fine-tuned eval.
Comparing models is only fair if they all get the same instructions."""

import json

SYSTEM_PROMPT = """You extract facts from US apartment rental listings.
Return only a JSON object with exactly these keys:
- "bedrooms": integer (0 for a studio) or null
- "bathrooms": number (1.5 allowed) or null
- "square_feet": integer or null
- "price_usd_month": integer monthly rent in US dollars or null
- "pets_allowed": "cats", "dogs", "cats_and_dogs", "no" or null
- "city": string or null
- "state": two-letter US state code or null
Rules:
- Use only what the listing states about THIS unit. If a fact is not stated, or the listing
  only lists options for the whole building (e.g. "1, 2 and 3 bedroom homes"), use null.
- Ignore other units ("More units available: ...").
- No explanations, no markdown, only the JSON object."""


def user_message(listing: str) -> str:
    return f"Listing:\n{listing}"


def messages(listing: str, examples: list[tuple[str, dict]] = ()) -> list[dict]:
    """Chat messages for one listing. `examples` (listing, answer) pairs become earlier
    user/assistant turns: the few-shot "base + RAG" variant (Day 3)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for text, answer in examples:
        msgs.append({"role": "user", "content": user_message(text)})
        msgs.append({"role": "assistant", "content": target(answer)})
    msgs.append({"role": "user", "content": user_message(listing)})
    return msgs


def target(label: dict) -> str:
    """The assistant answer the model is trained on: compact JSON, fixed key order."""
    return json.dumps(label, ensure_ascii=False)
