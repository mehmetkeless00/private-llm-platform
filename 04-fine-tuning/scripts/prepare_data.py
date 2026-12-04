"""Raw UCI CSV -> data/{train,val,test}.jsonl in chat format + stats.

python scripts/prepare_data.py                      # 3000 / 300 / 200, seed 42
python scripts/prepare_data.py --no-tokens          # skip the tokenizer download

Steps: keep monthly-USD apartment rows -> drop exact duplicates -> silver labels
(extraction/labels.py) -> group near-duplicates (body without digits) and keep one row per
group -> random split by group, so no listing in test has a near-copy in train.
Each output line: {"id", "label", "messages": [system, user, assistant]}.
"""

import argparse
import csv
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extraction.labels import FIELDS, clean_text, label, listing_text  # noqa: E402
from extraction.prompt import messages, target  # noqa: E402

csv.field_size_limit(10**7)
TOKENIZER = "unsloth/Llama-3.2-3B-Instruct"  # same tokenizer as meta-llama, not gated


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", errors="replace", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def keep(row: dict) -> bool:
    return (
        row["category"] == "housing/rent/apartment"
        and row["currency"] == "USD"
        and row["price_type"] == "Monthly"
        and len(row["body"].split()) >= 5
    )


def group_key(row: dict) -> str:
    """Same building text with another unit number / size / price -> same key."""
    return re.sub(r"\d+", "#", clean_text(row["body"]).lower())


def example(row: dict) -> dict:
    lab = label(row)
    chat = messages(listing_text(row))
    chat.append({"role": "assistant", "content": target(lab)})
    return {"id": row["id"], "label": lab, "messages": chat}


def coverage(examples: list[dict]) -> dict:
    n = len(examples)
    return {f: round(sum(e["label"][f] is not None for e in examples) / n, 3) for f in FIELDS}


def llama3_chat(msgs: list[dict]) -> tuple[str, str]:
    """Llama 3.x chat template as text -> (prompt incl. assistant header, answer).
    Used only to count tokens; the trainer applies the real template."""
    head = "<|begin_of_text|>"
    for m in msgs[:-1]:
        head += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
    head += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return head, msgs[-1]["content"] + "<|eot_id|>"


def token_stats(splits: dict[str, list[dict]]) -> dict:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(TOKENIZER)
    out = {}
    for name, examples in splits.items():
        prompt, answer = [], []
        for e in examples:
            p, a = llama3_chat(e["messages"])
            prompt.append(len(tok.encode(p, add_special_tokens=False).ids))
            answer.append(len(tok.encode(a, add_special_tokens=False).ids))
        total = [p + a for p, a in zip(prompt, answer, strict=True)]

        def stats(xs):
            q = statistics.quantiles(xs, n=20)
            return {"p50": int(statistics.median(xs)), "p95": int(q[-1]), "max": max(xs)}

        out[name] = {
            "prompt": stats(prompt),
            "answer": stats(answer),
            "total": stats(total),
            "tokens": sum(total),
            "answer_share": round(sum(answer) / sum(total), 3),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--csv", type=Path, default=ROOT / "data/raw/apartments_for_rent_classified_100K.csv"
    )
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-tokens", action="store_true")
    args = ap.parse_args()

    raw = load(args.csv)
    funnel = {"raw rows": len(raw)}
    rows = [r for r in raw if keep(r)]
    funnel["monthly USD apartments"] = len(rows)
    seen, unique = set(), []
    for r in rows:
        key = (r["title"], r["body"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    funnel["after exact-duplicate removal"] = len(unique)

    groups: dict[str, list[dict]] = {}
    for r in unique:
        groups.setdefault(group_key(r), []).append(r)
    funnel["near-duplicate groups"] = len(groups)

    rng = random.Random(args.seed)
    keys = sorted(groups)  # sorted first: same seed -> same split on every machine
    rng.shuffle(keys)
    picked = [rng.choice(groups[k]) for k in keys[: args.test + args.val + args.train]]
    splits = {
        "test": [example(r) for r in picked[: args.test]],
        "val": [example(r) for r in picked[args.test : args.test + args.val]],
        "train": [example(r) for r in picked[args.test + args.val :]],
    }

    data = ROOT / "data"
    for name, examples in splits.items():
        with (data / f"{name}.jsonl").open("w") as f:
            for e in examples:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    stats = {
        "seed": args.seed,
        "funnel": funnel,
        "sizes": {k: len(v) for k, v in splits.items()},
        "field_coverage": {k: coverage(v) for k, v in splits.items()},
        "all_null_share": {
            k: round(sum(all(x is None for x in e["label"].values()) for e in v) / len(v), 3)
            for k, v in splits.items()
        },
        "pets_values": dict(Counter(e["label"]["pets_allowed"] for e in splits["train"])),
    }
    if not args.no_tokens:
        stats["tokens"] = token_stats(splits)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
