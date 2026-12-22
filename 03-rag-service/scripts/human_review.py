"""Offline review of public pages. Only consensus reports run the heuristic."""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.documents import read_pages  # noqa: E402
from app.grounding import validate  # noqa: E402
from scripts.grounding_eval import DATA, blinded, load, require_attestation, scores  # noqa: E402

CASES = ROOT / "data/review/cases.jsonl"
OUT = ROOT / "outputs"
FIELDS = {
    "citation_correctness": "Atıflar doğru sayfayı gösteriyor mu?",
    "unsupported_claims": "Her iddia kaynakta destekleniyor mu?",
    "numerical_accuracy": "Sayı, kişi, birim ve zaman doğru mu?",
    "missing_evidence": "Kanıt ve gerekli atıflar eksiksiz mi?",
    "contradictory_evidence": "Yanıt ve kanıt çelişkiden uzak mı?",
}
RATINGS = {"o": "ok", "i": "issue", "n": "na", "u": "uncertain"}
DECISIONS = {"s": "supported", "r": "needs_review", "u": "uncertain"}


def digest(case):
    return hashlib.sha256(json.dumps(blinded(case), sort_keys=True).encode()).hexdigest()


def blank(case):
    return dict(
        id=case["id"],
        digest=digest(case),
        reviewer=None,
        reason=None,
        decision=None,
        ratings=dict.fromkeys(FIELDS),
        attested=False,
    )


def materialize(rows):
    raw = ROOT / "data/raw"
    required = {p.split()[0] for r in rows for p in r["pages"]}
    pages = {}
    for entry in json.loads((raw / "manifest.json").read_text()):
        if entry["doc_id"] not in required:
            continue
        path = raw / entry["file"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"changed corpus document: {path.name}")
        for i, text in enumerate(read_pages(path.name, data), 1):
            pages[f"{path.stem} p{i}"] = " ".join(text.split())
    return pages


def check_input(row, forbidden, forbidden_pages):
    if set(row) != {"id", "question", "answer", "pages", "origin", "digest"}:
        raise ValueError("unexpected fields in unlabeled manifest")
    if row["origin"] == "public_prompt_ai" and (
        row["question"].casefold() in forbidden or forbidden_pages.intersection(row["pages"])
    ):
        raise ValueError("review overlap with development or historical evidence")


def cases():
    rows = load(CASES)
    history = json.loads((ROOT / "results/answers_hybrid-region-k4.json").read_text())
    original = {"hybrid-region-k4/" + r["id"]: r for r in history["rows"]}
    questions = load(ROOT / "data/eval/questions.jsonl")
    forbidden = {r["question"].casefold() for r in load(DATA) + questions}
    forbidden_pages = set()
    for run in (ROOT / "results").glob("answers_*.json"):
        if not run.name.startswith("answers_v2_"):
            for r in json.loads(run.read_text())["rows"]:
                forbidden_pages.update(r["cited"])
    for q in questions:
        for source in [q, *q.get("also", [])]:
            forbidden_pages.update(f"{source['doc_id']} p{p}" for p in source.get("pages", []))
    pages = materialize(rows)
    for row in rows:
        check_input(row, forbidden, forbidden_pages)
        if row["origin"] != "public_prompt_ai":
            model = original[row["origin"]]
            if (
                any(row[k] != model[k] for k in ("question", "answer"))
                or row["pages"] != model["cited"]
                or len(row["pages"]) != 1
                or set(re.findall(r"\[(\d+)\]", row["answer"])) != {"1"}
            ):
                raise ValueError("ambiguous or changed historical record")
    seen = set()
    used_pages = set()
    for row in rows:
        question = row["question"].casefold()
        if question in seen or used_pages.intersection(row["pages"]):
            raise ValueError("duplicate review question or page")
        seen.add(question)
        used_pages.update(row["pages"])
        row["sources"] = [pages[p] for p in row["pages"]]
        if digest(row) != row["digest"]:
            raise ValueError(f"changed review input {row['id']}")
    return rows


def check(case, vote):
    if vote["id"] != case["id"] or vote["digest"] != digest(case):
        raise ValueError("changed evidence or case")
    if (
        set(vote["ratings"]) != set(FIELDS)
        or any(v not in RATINGS.values() for v in vote["ratings"].values())
        or vote["decision"] not in DECISIONS.values()
    ):
        raise ValueError("invalid decision or ratings")
    if vote["decision"] == "supported" and {"issue", "uncertain"} & set(vote["ratings"].values()):
        raise ValueError("resolve flagged issues before marking supported")
    require_attestation(vote)


def group_votes(rows, votes):
    index = {r["id"]: r for r in rows}
    grouped = defaultdict(dict)
    for v in votes:
        if v["id"] not in index:
            raise ValueError("unknown case")
        check(index[v["id"]], v)
        group = grouped[v["id"]]
        if v["reviewer"] in group:
            raise ValueError("duplicate reviewer and case")
        group[v["reviewer"]] = v
    return grouped


def summarize(rows, votes):
    grouped = group_votes(rows, votes)
    disagreements = {}
    agreed = {}
    overlap = 0
    for key, group in grouped.items():
        if len(group) < 2:
            continue
        overlap += 1
        fields = [{"decision": v["decision"], **v["ratings"]} for v in group.values()]
        differences = [k for k in ("decision", *FIELDS) if len({r[k] for r in fields}) > 1]
        if differences:
            disagreements[key] = differences
        elif "uncertain" not in fields[0].values():
            agreed[key] = fields[0]["decision"]
    selected = [r for r in rows if r["id"] in agreed]
    observed = [agreed[r["id"]] == "needs_review" for r in selected]
    predicted = [validate(r["answer"], r["sources"])["status"] == "needs_review" for r in selected]
    return dict(
        cases=len(rows),
        reviewed=len(grouped),
        votes=len(votes),
        overlap=overlap,
        uncertain=sum(v["decision"] == "uncertain" for v in votes),
        decisions=Counter(v["decision"] for v in votes),
        ratings={k: Counter(v["ratings"][k] for v in votes) for k in FIELDS},
        disagreements=disagreements,
        consensus=len(agreed),
        agreed_scores=scores(observed, predicted) if agreed else None,
    )


def choose(prompt, choices):
    while True:
        key = input(prompt + " ").strip().lower()
        if key == "q":
            raise SystemExit
        if key in choices:
            return choices[key]


def collect(rows, name, path):
    existing = load(path) if path.exists() else []
    group_votes(rows, existing)
    if any(v["reviewer"] != name for v in existing):
        raise ValueError("reviewer mismatch")
    done = {v["id"] for v in existing}
    pending = [r for r in rows if r["id"] not in done]
    random.SystemRandom().shuffle(pending)
    for n, row in enumerate(pending, len(done) + 1):
        print(f"\n{n}/{len(rows)}  {row['id']}")
        for i, s in enumerate(row["sources"], 1):
            print(f"\n[{i}] {s}\n")
        print(f"Soru: {row['question']}\nYanıt: {row['answer']}")
        print("o doğru / i sorun / n uygulanamaz / u belirsiz / q çık")
        v = blank(row)
        v["reviewer"] = name
        v["ratings"] = {k: choose(prompt, RATINGS) for k, prompt in FIELDS.items()}
        while True:
            decision = choose("s destekli / r inceleme gerekli / u belirsiz", DECISIONS)
            if decision != "supported" or not {"issue", "uncertain"} & set(v["ratings"].values()):
                break
            print("İşaretlenen sorunu değerlendirin.")
        v["decision"] = decision
        while not v["reason"]:
            v["reason"] = input("Gerekçe ve kanıt (q çık): ").strip()
            if v["reason"] == "q":
                return
        if input("Kendiniz incelediyseniz kaydetmek için yes yazın: ").strip() != "yes":
            return
        v["attested"] = True
        check(row, v)
        with path.open("a") as out:
            print(json.dumps(v, ensure_ascii=False), file=out)
    print("İnceleme tamamlandı.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "review", "report"])
    parser.add_argument("aliases", nargs="*")
    args = parser.parse_args()
    if (
        any(not re.fullmatch("[a-z0-9_-]{1,32}", s) for s in args.aliases)
        or (args.action == "review" and len(args.aliases) != 1)
        or (args.action == "report" and not args.aliases)
    ):
        parser.error("use lowercase reviewer aliases, one for review, one or more for report")
    rows = cases()
    paths = [OUT / f"review-{alias}.jsonl" for alias in args.aliases]
    if args.action == "review":
        OUT.mkdir(exist_ok=True)
        collect(rows, args.aliases[0], paths[0])
        return
    votes = []
    if args.action == "report":
        for name, path in zip(args.aliases, paths, strict=True):
            items = load(path)
            if any(v["reviewer"] != name for v in items):
                raise ValueError("reviewer mismatch")
            votes.extend(items)
    group_votes(rows, votes)
    report = {"basis": "Self-attested reviews only. Identity not verified."}
    for group in ("public_prompt_ai", "historical_pages"):
        subset = [
            r for r in rows if (r["origin"] == "public_prompt_ai") == (group == "public_prompt_ai")
        ]
        ids = {r["id"] for r in subset}
        report[group] = summarize(subset, [v for v in votes if v["id"] in ids])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
