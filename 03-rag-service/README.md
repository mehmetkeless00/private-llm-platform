# 03 — RAG Service

Retrieval-augmented generation over real-estate documents with Qdrant: document upload,
answers with citations, and retrieval/answer evaluation.

Status: working API (upload, list, delete, ask with cited answers), tested end to end on a
real corpus document. Retrieval baseline measured on a 48-question eval set over 27
documents (below). Improvements: Week 3 Day 4.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/documents` | Multipart upload (`file`, optional `doc_id`): .pdf/.txt/.md → chunks → Qdrant. Re-upload replaces. 415 bad type, 413 > 20 MB |
| `GET` | `/documents` | `[{doc_id, chunks}]` |
| `DELETE` | `/documents/{doc_id}` | 204, or 404 if unknown |
| `POST` | `/ask` | `{question, k=4, doc_id?}` → `{answer, sources: [{n, doc_id, page, score, snippet, cited}]}`; 409 if no documents |
| `GET` | `/health` | `{status, chunks}` |

LLM/embedding backend errors map like in `01-ollama-api`: 503 unreachable, 504 timeout,
502 bad response.

```bash
uvicorn app.main:app --port 8001          # Qdrant on disk in ./qdrant_data (git-ignored)
curl -F file=@guide.pdf localhost:8001/documents
curl -X POST localhost:8001/ask -H 'Content-Type: application/json' \
     -d '{"question": "Can my landlord increase the rent twice a year?"}'
```

Example answer (llama3.2:3b, Renters' Rights Act Information Sheet 2026):
`"No, according to source [1], landlords can only increase the rent once per year."`
with source [1] = page 2, score 0.752, `cited: true`. The service itself
is Week 3 in [`PLAN.md`](../PLAN.md). Candidate documents: [`CORPUS.md`](CORPUS.md).

## Files

| File | What it does |
|---|---|
| `app/chunking.py` | Pages → overlapping word-window chunks that keep `doc_id` + page (for citations) |
| `app/documents.py` | Uploaded file → list of "pages": .pdf via pypdf, .html split at `<h2>` (nav/header/footer dropped), .txt/.md as one page |
| `app/store.py` | Qdrant wrapper: stable point id per chunk, replace-on-reupload, search with doc filter |
| `app/ingest.py` | Pipeline: file → pages → chunks → vectors → Qdrant |
| `app/answer.py` | Numbered sources → prompt → llama3.2:3b → answer with `[n]` citations |
| `app/main.py` | FastAPI app (endpoints above) |
| `app/embeddings.py` | Texts → vectors via Ollama `/api/embed` (default `nomic-embed-text`), batched |
| `scripts/embed_demo.py` | Cosine similarity of a few sentences, English vs Turkish |
| `scripts/qdrant_demo.py` | 20 sentences → Qdrant → nearest neighbours for 4 questions |
| `scripts/ingest_file.py` | Ingest local PDFs, print top-k chunks for questions (`-q`), `--answer` for a cited answer |
| `scripts/download_corpus.py` | Download the documents listed in `../CORPUS.md` into `data/raw/` (git-ignored) + `manifest.json` |
| `scripts/eval_retrieval.py` | Ingest `data/raw/` into a fresh in-memory Qdrant, run the eval set → hit@k, MRR → `results/` |
| `data/eval/questions.jsonl` | Eval set: 48 answerable + 6 unanswerable questions with gold document + pages |

## Run

```bash
cd 03-rag-service
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ollama pull nomic-embed-text
python scripts/qdrant_demo.py      # Qdrant in-process, no Docker needed
pytest && ruff check .            # 37 tests, no Ollama needed (fake embedder, mocked LLM)
```

`QDRANT_URL=http://localhost:6333` uses a Qdrant server instead of the in-process store.
`EMBED_MODEL=bge-m3` switches the embedding model (multilingual, 1024 dims).

## Retrieval evaluation

```bash
python scripts/download_corpus.py                      # 27 of 38 documents download (see below)
python scripts/eval_retrieval.py --label baseline      # ~2 min on the laptop
```

**Eval set** (`data/eval/questions.jsonl`): 48 answerable questions written by hand from
the downloaded documents (England 20, US 8, Australia 11, New Zealand 9),
each naming its jurisdiction and with a gold `doc_id` + page list. When the
same fact is stated in several documents (e.g. the tenant and the landlord guide to the
Renters' Rights Act), `also` lists the other correct sources. Questions are phrased the way
a user would ask, not copied from the text. 6 unanswerable questions (Scotland, Germany,
Ontario, live mortgage rates, stamp duty, Airbnb) are kept for the "I don't know" work.

**Metrics:** a question is a hit at *k* if a chunk from a gold page is among the top *k*
results; MRR averages 1/rank of the first gold chunk (0 if not in the top 10).

**Corpus:** 27 documents, 1,290 chunks (200 words, 40 overlap). 11 of the 38 listed in
CORPUS.md did not download: CFPB/HUD block scripts (403, need a browser), 3 FTC pages
moved (404), the Scottish link returns a web page instead of the PDF.

| Run | Embeddings | Chunk | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|---|
| baseline | nomic-embed-text | 200 / 40 | 0.604 | 0.812 | 0.896 | 0.958 | 0.726 |

Baseline findings:

- With the default `k=4` for `/ask`, about 85-90% of questions get a gold chunk into the
  prompt; 2 of 48 (NSW rent increase notice, NSW notice before showing buyers) never reach
  the top 10.
- **Wrong jurisdiction is the main failure.** In 7 of 48 questions (15%) the top result
  comes from another country or state: NSW → Victoria (2), Queensland → Victoria / England,
  New Zealand → Queensland (2), England → Queensland. The embedding captures "rent increase
  notice" much more strongly than "New South Wales", and the rules differ (60 vs 90 days),
  so a wrong-jurisdiction chunk is a confident wrong answer. Candidate fixes for Day 4: a
  jurisdiction metadata filter, hybrid (BM25) search so place names count, a reranker.
- Long legal forms rank low: the NSW standard tenancy agreement (10k words of clauses) loses
  to the shorter, plain-language Victoria guide.
- One gold label was too narrow (the radon "4 pCi/L" rule is on 5 pages, not 1) and was
  fixed before the final baseline: eval sets need checking too.

## Findings so far

- `nomic-embed-text` separates related from unrelated sentences well in English
  (cosine gap ~0.25) but poorly in Turkish (~0.07). The corpus is English, so it fits.
- Qdrant demo: top-1 correct for 4/4 questions with few shared words ("CO detector" →
  "carbon monoxide alarms"), but margins are small (0.592 vs 0.576), so answers should use
  top-k chunks and retrieval is evaluated with hit@k.
- Prompt strictness matters: a strict "only answer from sources" prompt made the 3B model
  refuse a question that needed one inference step ("once per year" → "no"). Allowing simple
  inference fixed it while the out-of-document question was still refused.
