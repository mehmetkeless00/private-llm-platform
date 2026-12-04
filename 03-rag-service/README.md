# 03 — RAG Service

Retrieval-augmented generation over real-estate documents with Qdrant: document upload,
answers with citations, and retrieval/answer evaluation.

Status: foundations and ingestion pipeline done (chunking, embeddings, Qdrant, PDF ingest);
no HTTP API yet. The service itself
is Week 3 in [`PLAN.md`](../PLAN.md). Candidate documents: [`CORPUS.md`](CORPUS.md).

## Files

| File | What it does |
|---|---|
| `app/chunking.py` | Pages → overlapping word-window chunks that keep `doc_id` + page (for citations) |
| `app/documents.py` | Uploaded file (.pdf via pypdf, .txt, .md) → list of page texts |
| `app/store.py` | Qdrant wrapper: stable point id per chunk, replace-on-reupload, search with doc filter |
| `app/ingest.py` | Pipeline: file → pages → chunks → vectors → Qdrant |
| `app/embeddings.py` | Texts → vectors via Ollama `/api/embed` (default `nomic-embed-text`), batched |
| `scripts/embed_demo.py` | Cosine similarity of a few sentences, English vs Turkish |
| `scripts/qdrant_demo.py` | 20 sentences → Qdrant → nearest neighbours for 4 questions |
| `scripts/ingest_file.py` | Ingest local PDFs and print the top-k chunks for questions (`-q`) |

## Run

```bash
cd 03-rag-service
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ollama pull nomic-embed-text
python scripts/qdrant_demo.py      # Qdrant in-process, no Docker needed
pytest && ruff check .
```

`QDRANT_URL=http://localhost:6333` uses a Qdrant server instead of the in-process store.
`EMBED_MODEL=bge-m3` switches the embedding model (multilingual, 1024 dims).

## Findings so far

- `nomic-embed-text` separates related from unrelated sentences well in English
  (cosine gap ~0.25) but poorly in Turkish (~0.07). The corpus is English, so it fits.
- Qdrant demo: top-1 correct for 4/4 questions with few shared words ("CO detector" →
  "carbon monoxide alarms"), but margins are small (0.592 vs 0.576), so answers should use
  top-k chunks and retrieval is evaluated with hit@k.
