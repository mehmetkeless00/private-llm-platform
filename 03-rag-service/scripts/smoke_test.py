"""End-to-end smoke test against a running service (docker compose or uvicorn).

python scripts/smoke_test.py                 # http://localhost:8001
python scripts/smoke_test.py --url http://localhost:8001 --keep

Works from a clean checkout: it uploads two tiny made-up documents (no corpus needed),
asks a question that only one of them answers, checks the answer and its citation, then
deletes the documents again. Exit code 0 = pass. Needs Ollama with the chat and embedding
models on the host.
"""

import argparse
import os
import sys
import time
import uuid

import httpx

DOCS = {
    # Same topic, different numbers per region: the region filter must pick the right one.
    "smoke_nsw": (
        "au-nsw",
        "In New South Wales a landlord must give 60 days written notice before a rent increase.",
    ),
    "smoke_vic": (
        "au-vic",
        "In Victoria a landlord must give 90 days written notice before a rent increase.",
    ),
}
QUESTION = "How many days notice does a landlord need for a rent increase in New South Wales?"


def wait_healthy(client: httpx.Client, seconds: int) -> dict:
    deadline = time.monotonic() + seconds
    while True:
        try:
            r = client.get("/health")
            if r.status_code == 200:
                return r.json()
        except httpx.TransportError:
            pass  # not listening yet
        if time.monotonic() > deadline:
            sys.exit(f"FAIL: /health not OK after {seconds}s")
        time.sleep(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:8001")
    ap.add_argument("--wait", type=int, default=60, help="seconds to wait for /health")
    ap.add_argument("--keep", action="store_true", help="do not delete the test documents")
    args = ap.parse_args()
    key = os.environ.get("RAG_API_KEY")
    if not key:
        sys.exit("Set RAG_API_KEY for a dedicated smoke-test user")
    client = httpx.Client(
        base_url=args.url, timeout=180, headers={"Authorization": f"Bearer {key}"}
    )
    suffix = uuid.uuid4().hex
    docs = {f"{name}_{suffix}": spec for name, spec in DOCS.items()}

    print("health:", wait_healthy(client, args.wait))
    for doc_id, (region, text) in docs.items():
        r = client.post(
            "/documents",
            files={"file": (f"{doc_id}.txt", text.encode(), "text/plain")},
            data={"doc_id": doc_id, "region": region},
        )
        r.raise_for_status()
        print("uploaded:", r.json())

    t0 = time.perf_counter()
    r = client.post("/ask", json={"question": QUESTION})
    r.raise_for_status()
    body = r.json()
    print(f"ask: {time.perf_counter() - t0:.1f}s  answer: {body['answer']!r}")
    cited = [s["doc_id"] for s in body["sources"] if s["cited"]]
    print("sources:", [(s["doc_id"], s["cited"]) for s in body["sources"]])

    if not args.keep:
        for doc_id in docs:
            client.delete(f"/documents/{doc_id}").raise_for_status()

    problems = []
    if "60" not in body["answer"]:
        problems.append("answer does not say 60 days")
    if cited != [f"smoke_nsw_{suffix}"]:
        problems.append(f"expected only smoke_nsw cited, got {cited}")
    if any(s["doc_id"] == f"smoke_vic_{suffix}" for s in body["sources"]):
        problems.append("Victoria document retrieved for a NSW question (region filter)")
    if problems:
        sys.exit("FAIL: " + "; ".join(problems))
    print("PASS")


if __name__ == "__main__":
    main()
