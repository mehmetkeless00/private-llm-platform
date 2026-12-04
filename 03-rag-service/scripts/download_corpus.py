"""Download the documents listed in CORPUS.md into data/raw/ (git-ignored).

python scripts/download_corpus.py            # skips files that already exist
python scripts/download_corpus.py --only 4 8 # some documents only

Writes data/raw/manifest.json: number, doc_id, jurisdiction, title, url, file, bytes,
sha256, status. The files themselves are never committed (see "Licenses" in CORPUS.md).
"""

import argparse
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "CORPUS.md"
OUT = ROOT / "data" / "raw"
JURISDICTION = {
    "England": "uk",
    "Scotland": "scot",
    "United States": "us",
    "Australia": "au",
    "New Zealand": "nz",
}
# A normal browser User-Agent: some government sites reject unknown clients.
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) corpus-downloader"}


def slug(text: str, max_len: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:max_len].rstrip("_")


def parse_corpus() -> list[dict]:
    docs, jurisdiction = [], None
    for line in CORPUS.read_text().splitlines():
        if m := re.match(r"^### (.+?) \(\d+\)", line):
            jurisdiction = JURISDICTION[m.group(1)]
        elif m := re.match(r"^\| (\d+) \|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            number, title = int(cells[0]), cells[1]
            url = re.search(r"\((https?://[^)]+)\)", cells[2]).group(1)
            kind = "pdf" if cells[3].upper().startswith("PDF") else "html"
            doc_id = f"{jurisdiction}_{number:02d}_{slug(title)}"
            docs.append(
                {
                    "number": number,
                    "doc_id": doc_id,
                    "jurisdiction": jurisdiction,
                    "title": title,
                    "url": url,
                    "file": f"{doc_id}.{kind}",
                }  # fmt: skip
            )
    return docs


def download(doc: dict) -> dict:
    path = OUT / doc["file"]
    if path.exists() and path.stat().st_size > 0:
        data, status = path.read_bytes(), "cached"
    else:
        req = urllib.request.Request(doc["url"], headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
        except Exception as e:  # noqa: BLE001 - record any failure and continue
            return {**doc, "status": f"error: {e}"[:200]}
        if doc["file"].endswith(".pdf") and not data.startswith(b"%PDF"):
            return {**doc, "status": "error: not a PDF (probably an error or login page)"}
        path.write_bytes(data)
        status = "downloaded"
    return {**doc, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "status": status}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", type=int, nargs="*", help="document numbers from CORPUS.md")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    docs = [d for d in parse_corpus() if not args.only or d["number"] in args.only]
    results = []
    for doc in docs:
        t0 = time.perf_counter()
        r = download(doc)
        print(f"{r['number']:>2} {r['status'][:60]:<60} {r.get('bytes', 0) / 1e6:6.2f} MB "
              f"{time.perf_counter() - t0:5.1f} s  {r['file']}", flush=True)  # fmt: skip
        results.append(r)
    manifest = OUT / "manifest.json"
    old = {d["number"]: d for d in json.loads(manifest.read_text())} if manifest.exists() else {}
    old.update({r["number"]: r for r in results})
    manifest.write_text(json.dumps(sorted(old.values(), key=lambda d: d["number"]), indent=2))
    ok = sum(1 for r in results if not r["status"].startswith("error"))
    print(f"{ok}/{len(results)} ok -> {OUT}")


if __name__ == "__main__":
    main()
