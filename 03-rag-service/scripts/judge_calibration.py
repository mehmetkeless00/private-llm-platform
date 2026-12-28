"""Can llama3.2:3b be trusted as a judge? Calibration pairs with provisional labels.

python scripts/judge_calibration.py     -> results/judge_calibration.json

Two tasks: (1) correctness against a reference answer (what eval_answers.py uses),
(2) faithfulness of an answer to a source text, asked three ways. A judge that always says
the same word scores 50% on (2), because half of the pairs are supported.
"""

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_answers import CORRECTNESS_PROMPT  # noqa: E402

from app.answer import CHAT_MODEL, OLLAMA_URL  # noqa: E402

CORRECTNESS = [  # question, reference, candidate, correct?
    ("In England, how quickly must a landlord give back a holding deposit?", "Within 7 days",
     "A landlord must give back a holding deposit within 7 days [1].", True),
    ("In England, how quickly must a landlord give back a holding deposit?", "Within 7 days",
     "A landlord must give it back within 14 days [1].", False),
    ("In New South Wales, what is the maximum rental bond?", "4 weeks' rent",
     "The rental bond must not be more than 4 weeks rent [1].", True),
    ("In New South Wales, what is the maximum rental bond?", "4 weeks' rent",
     "The maximum bond is one month's rent [2].", False),
    ("In Victoria, how much notice before a rent increase?", "At least 90 days",
     "Your rental provider must give at least 90 days' notice using the form [1].", True),
    ("In New South Wales, how much written notice is needed before a rent increase?",
     "At least 60 days", "At least 90 days' notice is required [1].", False),
    ("In England, what is the maximum rent repayment order?", "Up to 2 years' rent (was 1 year)",
     "The maximum has increased to 2 years' rent [1].", True),
    ("In the US, what is the minimum duration of a radon test?", "At least 48 hours",
     "I don't know based on the documents.", False),
]  # fmt: skip

FAITHFULNESS = [  # source, answer, supported?
    ("If your landlord returns the holding deposit they must give it back within 7 days.",
     "A landlord must give back a holding deposit within 7 days [1].", True),
    ("If your landlord returns the holding deposit they must give it back within 7 days.",
     "A landlord must give back a holding deposit within 14 days [1].", False),
    ("The rental bond must not be more than 4 weeks rent.",
     "The maximum bond is 4 weeks' rent [1].", True),
    ("The rental bond must not be more than 4 weeks rent.",
     "The maximum bond is 6 weeks' rent, and it must be lodged within 10 days [1].", False),
    ("Rent can only be increased if it has been at least 12 months since the current rent "
     "became payable.", "No, rent can only go up once every 12 months [1].", True),
    ("Mold can grow on wet surfaces. Dry water-damaged areas within 24-48 hours.",
     "You should dry wet areas within 24-48 hours and use bleach on all mold [1].", False),
]  # fmt: skip

# name -> (prompt, word that means "supported", max tokens)
FAITHFULNESS_PROMPTS = {
    "one_word": (
        "Sources:\n{s}\n\nAnswer: {a}\n\nIs every factual claim in the answer stated in, or "
        "directly implied by, the sources above?\nReply with exactly one word: SUPPORTED or "
        "UNSUPPORTED.",
        "SUPPORTED",
    ),
    "yes_no": (
        'Source text:\n"{s}"\n\nStatement:\n"{a}"\n\nIgnore citation marks like [1]. Does the '
        "source text say the same thing as the statement, with the same numbers? Answer YES "
        "or NO.",
        "YES",
    ),
    "reversed": (
        'Source text:\n"{s}"\n\nStatement:\n"{a}"\n\nDoes the statement contain any number or '
        "claim that is NOT in the source text? Answer YES or NO.",
        "NO",
    ),
}


def ask(client: httpx.Client, prompt: str) -> str:
    resp = client.post(
        "/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 5},
        },
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip().upper()


def main() -> None:
    client = httpx.Client(base_url=OLLAMA_URL, timeout=120)
    out: dict = {"model": CHAT_MODEL}
    rows = []
    for q, ref, cand, expected in CORRECTNESS:
        verdict = ask(client, CORRECTNESS_PROMPT.format(question=q, reference=ref, candidate=cand))
        rows.append({"candidate": cand, "expected": expected, "verdict": verdict,
                     "right": verdict.startswith("CORRECT") == expected})  # fmt: skip
    out["correctness"] = {"right": sum(r["right"] for r in rows), "of": len(rows), "rows": rows}
    print(f"correctness: {out['correctness']['right']}/{len(rows)}")
    for name, (tpl, yes) in FAITHFULNESS_PROMPTS.items():
        rows = []
        for src, ans, expected in FAITHFULNESS:
            verdict = ask(client, tpl.format(s=src, a=ans))
            rows.append({"answer": ans, "expected": expected, "verdict": verdict,
                         "right": verdict.startswith(yes) == expected})  # fmt: skip
        out[f"faithfulness_{name}"] = {"right": sum(r["right"] for r in rows), "of": len(rows),
                                       "rows": rows}  # fmt: skip
        print(f"faithfulness ({name}): {out[f'faithfulness_{name}']['right']}/{len(rows)}  "
              f"verdicts: {[r['verdict'] for r in rows]}")  # fmt: skip
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/judge_calibration.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
