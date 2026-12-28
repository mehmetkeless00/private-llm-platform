# 03 — RAG Service

Retrieval-augmented generation over real-estate documents with Qdrant: document upload,
answers with citations, and retrieval/answer evaluation.

Status: working API (upload, list, delete, ask with cited answers). Measured on an eval
set of 54 questions (48 answerable, 6 unanswerable) over 27 documents: hybrid search + a
jurisdiction filter raised retrieval hit@5 from 0.90 to 1.00 and Claude-assessed answer
accuracy from 87.5% to 93.8% at the default k=4 (95.8% with k=8, below). Set up an API key before starting Compose (Ollama stays on the host).

## Architecture

```
                 ┌──────────────────── docker compose ────────────────────┐
                 │                                                        │
 POST /documents │  rag (FastAPI :8001)                  qdrant (:6333)   │
 file + region ──┼─► parse ─► chunk ─► embed ───upsert───► vectors +      │
                 │   pdf/html  200/40 words   │            payload        │
                 │                            │            (doc, page,    │
 POST /ask       │                            │             region)       │
 question ───────┼─► region from question     │               │           │
                 │   dense search ◄───────────┼───────────────┘           │
                 │   + BM25 (in memory) ─► RRF ─► [rerank] ─► top k       │
                 │   numbered sources ─► prompt ─► answer with [n]        │
                 │                            │                           │
                 └────────────────────────────┼───────────────────────────┘
                                              │ host.docker.internal:11434
                                   Ollama on the Mac (Metal GPU)
                                   nomic-embed-text · llama3.2:3b
```

- **Models stay outside the containers.** Docker on macOS has no GPU access, so the
  container calls Ollama on the host. On Kubernetes/GPU this becomes a vLLM service URL.
- **Qdrant is the only state.** The BM25 index is rebuilt in memory from Qdrant payloads
  on the first question after a start or an upload.
- **Region filter:** documents carry an optional `region` (`uk`, `au-nsw`, ...); place names
  in the question limit the search to those regions plus documents without a region.

## Private documents

Every document belongs to one **tenant and owner**. Upload, replace, list, ask and delete
require an `Authorization: Bearer` header. The server reads `RAG_API_KEYS` at startup as
comma-separated `tenant:owner:token` bindings. Use stable IDs (1–64 letters, digits, underscores
or hyphens) and an independent random 32-byte hex token per client. Never reuse an identity
for a different person. Multiple tokens can map to the same identity during rotation.
Restart the process after changing bindings. Duplicate tokens or malformed bindings stop
startup. Missing configuration disables private requests. Keep the outbound `LLM_API_KEY`
separate. Use TLS outside a trusted local network.

Generate a local binding in the shell before either quickstart. Preserve the same owner
when rotating a key. Only give the client its own token.

```bash
export RAG_API_KEY="$(openssl rand -hex 32)"
export RAG_API_KEYS="local:operator:$RAG_API_KEY"
rag_curl() { printf 'Authorization: Bearer %s\n' "$RAG_API_KEY" | curl -H @- "$@"; }
```

Client-supplied tenant and owner fields have no authority. Different owners can reuse the
same document ID independently, including within a tenant. An unknown or inaccessible
document returns 404 on targeted ask/delete. An unscoped question with no documents returns
409. Invalid credentials return 401. Probes and aggregate metrics remain internal and public
to their network. Keep direct Qdrant access restricted to trusted operators.

### Storage and recovery

The API uses a new Qdrant collection, `rag_private_v1`. Legacy `chunks` data remains
untouched. Back it up, determine ownership and re-upload originals with the intended
owner's key. Never assign unlabelled records to the first caller. Offline evaluation
and the direct ingestion CLI have a separate scope and cannot populate API users.

Run **one process and one replica** with Qdrant 1.20.3 and the locked client.
Ingestion writes an invisible version in batches of 32 and checks the exact count.
One conditional manifest write publishes the complete version. Dense search and BM25
only use active versions in the authenticated namespace. The two most recently used
identities can keep BM25 indexes in RAM. A manifest change triggers a rebuild.
A delete removes the manifest before cleaning up vectors.

If a write returns 503, a lost acknowledgement may mean publication already succeeded.
Check the document and retry the same content under the same ID. The next successful
replacement removes inactive versions for that ID. A crash or failed cleanup can leave
unreachable chunks or pending markers on disk. Monitor storage and retain backups.
Deletion removes API access immediately on success, without guaranteeing physical erasure.

### Resource limits

One concurrent upload per process (429 while busy), one file per request, four form
fields up to 1 KiB each. The request budget is 20 MiB plus 64 KiB of multipart overhead.
Files are limited to 20 MiB, with a 2,000,000-byte limit for text and HTML.
Each document can contain up to 300 pages/sections, 500,000 extracted characters,
512 chunks and 8,192 characters per chunk. Each owner can have 4,096 active chunks.
Exceeding size or chunk budgets returns 413. Unreadable PDFs and documents without text
return 422. These limits do not sandbox the PDF parser. Use trusted uploads only.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/documents` | Multipart upload (`file`, optional `doc_id`, optional `region` like `uk`, `nz`, `au-nsw`): .pdf/.html/.txt/.md → chunks → Qdrant. Re-upload replaces. 415 bad type, 413 > 20 MB |
| `GET` | `/documents` | `[{doc_id, chunks}]` |
| `DELETE` | `/documents/{doc_id}` | 204, or 404 if unknown |
| `POST` | `/ask` | `{question, k=4, doc_id?}` → `{answer, sources: [{n, doc_id, page, score, snippet, cited}], unverified_numbers, grounding}`; 409 if no documents |
| `GET` | `/health` | `{status}`; 503 if Qdrant does not answer (used by the Docker health check) |

`grounding.status` is `supported`, `needs_review` or `abstained`. Treat this as an
English heuristic warning. The service returns the original generated answer.
`sources[].cited` means the answer references that index, even if it fails validation.
`unverified_numbers` collects the normalized digit values from claims with no supporting
link. A conflict or an invalid extra reference may need review even when this list is empty.
See [citation checks and review](#citation-checks-and-review).

LLM/embedding backend errors map like in `01-ollama-api`: 503 unreachable, 504 timeout,
502 bad response. Qdrant errors give 503 `vector store unavailable` instead of a 500.

Retrieval is set with `RETRIEVAL` (default `hybrid+region`): `dense` | `bm25` | `hybrid`,
plus `+region` (search only the documents of the place named in the question; documents
uploaded without a region always match) and `+rerank` (cross-encoder, needs
`pip install -e ".[rerank]"`, ~80 MB model download on first start).

```bash
uvicorn app.main:app --port 8001          # run curl in a second configured shell
rag_curl -F file=@guide.pdf localhost:8001/documents
rag_curl -X POST localhost:8001/ask -H 'Content-Type: application/json' \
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
| `app/grounding.py` | Claim segmentation, citation checks, quantities, conflicts and metrics |
| `app/retrieval.py` | `Retriever`: question → chunks for every option (dense / bm25 / hybrid with RRF, region filter, rerank). Used by the API and the eval scripts |
| `app/bm25.py` | In-memory BM25 keyword index over chunk texts |
| `app/regions.py` | Place names in a question → allowed regions (rules, no model) |
| `app/rerank.py` | Cross-encoder reranker (`ms-marco-MiniLM-L-6-v2` via fastembed, CPU) |
| `app/embeddings.py` | Texts → vectors via Ollama `/api/embed` (default `nomic-embed-text`), batched |
| `Dockerfile` | `python:3.12-slim`, dependencies read from `pyproject.toml` (own cached layer), non-root user, `EXTRAS=rerank` build arg |
| `docker-compose.yml` | `rag` + `qdrant` (pinned v1.20.3, named volume, health checks, memory limits, localhost-only ports) |
| `.env.example` | Optional settings for compose: models, `RETRIEVAL`, port, Ollama URL |
| `scripts/smoke_test.py` | End-to-end check of a running service: upload 2 tiny docs → ask → check answer, citation, region filter → delete |
| `scripts/embed_demo.py` | Cosine similarity of a few sentences, English vs Turkish |
| `scripts/qdrant_demo.py` | 20 sentences → Qdrant → nearest neighbours for 4 questions |
| `scripts/ingest_file.py` | Ingest local PDFs, print top-k chunks for questions (`-q`), `--answer` for a cited answer |
| `scripts/download_corpus.py` | Download the documents listed in `../CORPUS.md` into `data/raw/` (git-ignored) + `manifest.json` |
| `scripts/eval_retrieval.py` | Ingest `data/raw/` into a fresh in-memory Qdrant, run the eval set for each retrieval config → hit@k, MRR → `results/retrieval*.{csv,json}` |
| `scripts/eval_answers.py` | Full pipeline per question → answer, citations, LLM-judge correctness, claim checks → `results/answers_v2_<label>.json` and `results/answers_v2.csv` |
| `scripts/judge_calibration.py` | Is llama3.2:3b a usable judge? Calibration pairs with provisional labels → `results/judge_calibration.json` |
| `scripts/eval_threshold.py` | Best-match scores (dense, reranker) for answerable vs unanswerable questions → `results/threshold.json` |
| `scripts/rescore_answers.py` | Read-only replay of ordered, hash-checked v2 evidence |
| `scripts/grounding_eval.py` | Paired comparison and blinded review of `data/eval/grounding_cases.jsonl` |
| `data/eval/manual_review.json` | Claude assessment of every saved answer (the wrong ones, with reasons) |
| `data/eval/questions.jsonl` | Eval set: 48 answerable + 6 unanswerable questions with gold document + pages |

## Run

```bash
cd 03-rag-service
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ollama pull nomic-embed-text
python scripts/qdrant_demo.py      # Qdrant in-process, no Docker needed
pytest && ruff check .            # no Ollama needed (fake embedder, mocked LLM)
```

`QDRANT_URL=http://localhost:6333` uses a Qdrant server instead of the in-process store.
`EMBED_MODEL=bge-m3` switches the embedding model (multilingual, 1024 dims).

## Isolated failure recovery tests

The default pytest run uses in-process storage. To exercise Qdrant REST and persistence,
run from this directory with a local Docker context and the pinned image already cached.

```bash
.venv/bin/python -B -m pytest -q -s -p no:cacheprovider --qdrant-docker colima
# Add --replay-corpus for the optional 27-document migration rehearsal and timings.
```

The fixture creates one dedicated network, an anonymous storage volume and a container
with a random loopback port, 1 CPU and 512 MiB. It ignores the normal application store.
The suite restarts, kills and pauses only this test container and removes its resources
on teardown. Run serially. No Ollama, GPU, model downloads or real client keys are needed.
Delayed publication and deletion tests hold back client calls and replay them against
the store. The interrupted batch tests stop or pause the server after a confirmed write.

The optional rehearsal requires the 27 cached public files and their download manifest.
It checks the repository allowlist and SHA-256 values, uploads originals as a test owner,
compares content, version and region after restart, then repeats one upload. It never
opens a live legacy collection. For real migrations, first back up the source, confirm
the owner and region for each document, use that owner's key, validate counts and
citations, and retain the original data until review is complete.

Timings measure Retriever.search with deterministic 8-dimensional embeddings, k=4 and
region filtering. The first query is separate from the 48 answerable questions.
Memory snapshots cover the pytest process and Docker stats at each stage. Neither is a
peak memory measurement.

## Run with Docker Compose

Needs Docker (here: Colima, `colima start --cpu 2 --memory 2`) and Ollama on the host with
both models pulled. Set the shell variables and helper in [Private documents](#private-documents) first.

```bash
cd 03-rag-service
ollama pull llama3.2:3b && ollama pull nomic-embed-text
docker compose up -d --build             # first build ~2 min, then seconds
docker compose ps                        # both services "healthy"
python scripts/smoke_test.py             # upload -> ask -> check -> clean up, prints PASS
rag_curl -F file=@guide.pdf -F region=uk localhost:8001/documents
docker compose down                      # keeps the Qdrant volume; add -v to delete it
```

Only the authenticated API is published on loopback. Compose keeps Qdrant on its internal network.
`EXTRAS=rerank` in `.env` + `RETRIEVAL=hybrid+region+rerank` builds the image with the
reranker; its model download is kept in the `model_cache` volume.

Measured on the 8 GB MacBook (Colima VM 2 CPU / 2 GB): image size, memory and timings are
in [Docker results](#docker-results-day-5).

### Docker results (Day 5)

Checked from a copy holding only the files git would commit (no `data/raw`, no caches),
on the 8 GB MacBook with Colima (VZ VM, 2 CPU, 2 GB):

| Check | Result |
|---|---|
| `docker compose up -d --build`, first build | ~1.5 min (pip download); code-only rebuilds reuse the dependency layer |
| Image size | `rag` 363 MB (545 MB with `EXTRAS=rerank`), `qdrant` 295 MB |
| Memory at rest | `rag` 85 MB, `qdrant` 87 MB (rerank: `rag` 529 MB of the 768 MB limit) |
| `scripts/smoke_test.py` | PASS: answer "60 days" citing only the NSW doc, Victoria doc filtered out |
| Real PDFs (NSW 20 pages, Victoria 42 pages) | 69 + 63 chunks; NSW rent-increase question → "not less than 60 days", cites NSW p7 |
| `docker compose down` + `up` | 132 chunks still there (named volume) |
| `docker compose stop qdrant` | `/health` and `/ask` → 503 `vector store unavailable`; back to 200 two seconds after Qdrant starts again, no rag restart |
| Container → host Ollama | works via `host.docker.internal` (Colima maps it to the Mac) |

Lessons from getting there:

- Colima's Docker uses the classic builder (no BuildKit), which does not support
  heredocs in a `Dockerfile`. The first image built "successfully" with no dependencies
  and failed at start with `uvicorn: executable file not found`. Fix: a one-line
  `python -c`. Test images by starting them, not by building them.
- With `RETRIEVAL=...+rerank` the first start downloads the reranker (~90 MB) from Hugging
  Face before the app listens: ~3 min here, health check `unhealthy` meanwhile. The
  `model_cache` volume keeps it, so later starts take ~3 s. In Kubernetes this belongs in
  the image or an init container, not in the startup path.
- A leftover Docker Desktop setting (`"credsStore": "desktop"` in `~/.docker/config.json`)
  breaks image pulls once Docker Desktop is gone; removing that line fixed it.

## Retrieval evaluation

```bash
python scripts/download_corpus.py                      # 27 of 38 documents download (see below)
python scripts/eval_retrieval.py --label main          # 12 retrieval configs, ~3 min
python scripts/eval_answers.py --label hybrid-region-k4 --retrieval hybrid+region  # ~8 min
```

**Eval set** (`data/eval/questions.jsonl`): 48 answerable questions based on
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

### Baseline (Day 3)

| Run | Embeddings | Chunk | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|---|
| baseline (dense) | nomic-embed-text | 200 / 40 | 0.604 | 0.812 | 0.896 | 0.958 | 0.726 |

Baseline findings:

- **Wrong jurisdiction is the main failure.** In 7 of 48 questions (15%) the top result
  comes from another country or state: NSW → Victoria (2), Queensland → Victoria / England,
  New Zealand → Queensland (2), England → Queensland. The embedding captures "rent increase
  notice" much more strongly than "New South Wales", and the rules differ (60 vs 90 days),
  so a wrong-jurisdiction chunk is a confident wrong answer.
- Long legal forms rank low: the NSW standard tenancy agreement (10k words of clauses) loses
  to the shorter, plain-language Victoria guide.
- One gold label was too narrow (the radon "4 pCi/L" rule is on 5 pages, not 1) and was
  fixed before the final baseline: eval sets need checking too.

### Retrieval experiments (Day 4)

Same index (200 / 40 chunks, 1,290 chunks), 12 configs (`results/retrieval_main.json`):

| Retrieval | hit@1 | hit@3 | hit@5 | hit@10 | MRR | ms / query |
|---|---|---|---|---|---|---|
| dense (baseline) | 0.604 | 0.812 | 0.896 | 0.958 | 0.726 | 27 |
| bm25 | 0.583 | 0.833 | 0.896 | 0.917 | 0.707 | 3 |
| hybrid (RRF) | 0.646 | 0.854 | 0.917 | 0.958 | 0.759 | 32 |
| dense + region | 0.688 | 0.896 | 0.979 | 1.000 | 0.807 | 42 |
| bm25 + region | 0.729 | 0.917 | 0.958 | 0.958 | 0.815 | 2 |
| **hybrid + region** (default) | 0.750 | 0.958 | **1.000** | 1.000 | 0.851 | 41 |
| dense + rerank | 0.688 | 0.917 | 0.958 | 0.979 | 0.808 | 608 |
| hybrid + rerank | 0.688 | 0.917 | 0.979 | 1.000 | 0.813 | 1,350 |
| hybrid + region + rerank | **0.854** | 0.958 | 0.979 | 1.000 | **0.914** | 1,184 |

(`dense`/`bm25` + region + rerank give the same numbers as hybrid + region + rerank: the
reranker decides the final order.)

Chunk size, with the two best configs (`results/retrieval_size*.json`):

| Chunk (words / overlap) | chunks | dense MRR | hybrid+region MRR | hybrid+region+rerank MRR |
|---|---|---|---|---|
| 100 / 20 | 2,404 | 0.730 | 0.858 | 0.906 |
| 200 / 40 | 1,290 | 0.726 | 0.851 | 0.914 |
| 300 / 60 | 914 | 0.713 | 0.876 | 0.861 |
| 400 / 80 | 725 | 0.711 | 0.845 | 0.832 |

Findings:

1. **The region filter is the biggest win** (MRR +0.08 to +0.11 on every mode): it removes
   exactly the wrong-jurisdiction failure found on Day 3.
2. **Hybrid helps a little alone, a lot with the filter.** BM25 alone is no better than
   dense, but the two fail on different questions, so RRF beats both. With the filter,
   every gold page is in the top 5.
3. **The reranker moves the right chunk to rank 1** (hit@1 0.75 → 0.85) but costs ~1.1 s
   per query on the laptop CPU, 30× the rest of retrieval.
4. **Chunk size does not matter much here**: differences are 1-2 questions out of 48
   (each question = 0.02), i.e. noise. 200 words stays. Large chunks hurt the reranker
   (MiniLM truncates long inputs).
5. **Default = `hybrid+region`**: `/ask` gives the model 4 chunks, so "in the top 4" matters
   more than "first", and it is 30× cheaper than reranking. Rerank stays one env var away.

**Limitation:** all 48 questions name their jurisdiction, so the region filter is at its
best here. A question without a place gets no filter (back to `hybrid` numbers); the
right product answer may be to ask "which country?". A "general" document must be
uploaded without a region so that it matches every question.

### Answer quality (Day 4)

Full pipeline (retrieve → llama3.2:3b → cited answer) on all 54 questions
(`results/answers*.json`). Claude, an LLM, compared every saved answer with the
gold answer and the source page (`data/eval/manual_review.json`). The file name and the
`manual_correct` fields are historical: they record this automated
assessment, which no person has checked.

| | dense, k=4 | hybrid+region, k=4 | hybrid+region, k=8 |
|---|---|---|---|
| **Correct (Claude review)** | 87.5% (42/48) | 93.8% (45/48) | **95.8% (46/48)** |
| Correct (LLM judge) | 58.3% | 68.8% | 77.1% |
| Gold page in the prompt | 89.6% | 100% | 100% |
| Cited a gold page | 79.2% | 91.7% | 95.8% |
| Numbers grounded (historical check) | 87.5% | 95.8% | 97.9% |
| Unanswerable → "I don't know" | 5/6 | 5/6 | 5/6 |
| Over-refusal (answerable → "I don't know") | 0% | 0% | 0% |
| Seconds per question (laptop) | 6.2 | 7.0 | 10.2 |

Findings:

1. **Better retrieval → better answers.** Of the 6 baseline errors, 4 had no gold chunk in
   the prompt and 1 was the wrong-jurisdiction case itself (England rent increase answered
   with Victoria's "90 days" and Victoria's form). `hybrid+region` fixed 4 of the 6; it also
   broke one that was right before (q10, see below), so the net gain is +3.
2. **The remaining errors are generation errors**: the right page was in the prompt but the
   3B model took the wrong clause (NSW: "2 days for prospective tenants" instead of "48
   hours for buyers") or wandered (England: section 21 / students instead of "not in the
   first 12 months"). A bigger model, not better retrieval, is the next lever.
3. **k=8 vs k=4**: +1 question correct, +46% latency (longer prompt → slower prefill on the
   laptop), and on the stamp duty question (unanswerable) it invented "12%, £240,000"
   instead of a vague answer. More context is not free.
4. **One hallucination survives everywhere**: "stamp duty on a £2 million second home"
   gets an invented answer in all three runs. The corpus mentions stamp duty, so the
   model treats a related chunk as permission to answer. Candidate fix: a retrieval score
   threshold or a stricter "the source must state it" rule, tested against over-refusal.

**Can a 3B model be the judge?** (`scripts/judge_calibration.py`)

- **With a reference answer: usable but strict.** 7/8 on calibration pairs. On the real
  runs it agreed with the Claude review 71-81% of the time, never passed a wrong answer
  (0 false passes) but failed 9-14 correct ones (e.g. "within 10 days" vs gold "Within 10
  days" with extra wording). It underestimates accuracy by ~20-30 points but ranks the
  three runs in the same order as the Claude review.
- **Faithfulness without a reference: unusable.** Asked three different ways ("supported?",
  "same thing?", "anything not in the source?"), it gave the same verdict to all 6 pairs
  (3/6 = always-negative). The historical number check looked for digits in pooled source texts. It caught one real invented number (NSW "24
  hours") and several right-number-wrong-citation cases; it is blind to wrong claims
  without numbers and flags law names like "Act 2019".
- Lesson: grading *against a reference* is a much easier task than judging *faithfulness*,
  and a small judge must be calibrated before its numbers mean anything. A larger judge
  model (on the GPU day) is the fix; the Claude review is a provisional AI assessment.

### Refusing unanswerable questions (Day 6)

The prompt makes the model refuse 5 of the 6 unanswerable questions; the stamp-duty question
(q53) gets an invented answer in every run. Could a **retrieval score threshold** refuse it
before the LLM is called? `scripts/eval_threshold.py` records the best-match score of every
question (after the region filter):

| Best-match score | answerable (48): lowest | unanswerable (6) | best threshold |
|---|---|---|---|
| dense cosine | 0.707 | Scotland: no chunks · Airbnb 0.58 · live mortgage rate 0.66 · Germany 0.76 · **stamp duty 0.78** · Ontario 0.79 | 0.68: refuses 3/6, blocks 0/48 |
| reranker (cross-encoder) | -3.93 | live rate -6.0 · Airbnb -3.5 · Ontario -2.5 · Germany -2.0 · **stamp duty +3.1** | -1.9: refuses 5/6, blocks 1/48 |

**Not shipped.** Every question a threshold catches is one the model already refuses, and
the one that matters, stamp duty, scores like a normal question: the documents *are* about
stamp duty ("a tax on homes costing more than £125,000"), they just do not contain the rate
asked for. A threshold measures "is the topic here?", not "is the answer here?". With 48
answerable questions the dense margin (0.68 vs 0.707) is also too thin to trust.

The first answer-side check pooled cited chunks, fell back to all retrieved chunks
and accepted numbers from the question. The current checks below replace that behavior.

## Citation checks and review

The API and evaluation use `app.grounding.validate` with the answer and the ordered
texts in that request's retrieval result. The validator has no database access. Only
a valid one-based `[n]` can provide support. User questions and uncited chunks cannot
supply missing evidence. A conflicting retrieved passage can trigger a warning.
Each entry of `grounding.claims` records the segment, valid references, malformed or
out-of-range tags, absence of a valid citation, supporting and conflicting source
indices and unverified numbers. The exact refusal has no claims. Empty output needs review.

English punctuation and conjunctions split claims. A trailing reference may cover
coordinated clauses. Checks use ordered content words, negation, selected qualifiers
and ordered quantities including common currencies, periods and units. A claim needs
support from each cited chunk separately. Conflicts look for identical term sets with
opposite polarity or incompatible single quantities. These rules miss some restrictions,
role changes, modality, written-out numbers and contradictions. Paraphrases, valid
conversions, clauses split across chunks and additional context can cause false alarms.

`grounding.metrics` uses these ratios, pooled over all claims in offline reports.
A zero denominator yields JSON `null`. A repeated tag counts once per claim.

- Citation precision divides supported claim–citation links by all links, including invalid tags.
- Citation recall divides claims with a supporting link by all claims.
- Citation coverage divides claims with any valid reference by all claims.

A supported link still counts when another source conflicts. These ratios describe
the validator's decisions. Human judgments of individual links are unavailable.

### Model-free comparison and the Phase 2 baseline

The commands below run the working tree. The two original split names are preserved
for historical comparisons. **All 60 cases are development data as of Phase 2.2.**
This includes g53 and g58, now regression tests. For the separate blinded evaluation
see the [local review guide in Turkish](data/review/README.md).

From this module with the existing environment activated, run

```bash
python scripts/grounding_eval.py
python scripts/grounding_eval.py --split development
python scripts/grounding_eval.py --split additional
```

The [Phase 2 snapshot](results/grounding_phase2.json) records the case file digest and all three comparisons.
Both methods see the same saved questions, answers and ordered sources. A positive
prediction means a numeric warning at `4b39ee6` or a Phase 2 `needs_review` decision.
The scope of the warning expanded. **All 60 expectations are AI-generated.** The first
40 informed implementation. The additional 20 were written after the rules and evaluated
separately. Both are synthetic and share the author's assumptions.

| Set | Detector | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Development (40) | Legacy | 2 | 1 | 20 | 17 | 66.67% | 9.09% | 16.00% |
| Development (40) | Phase 2 | 22 | 4 | 0 | 14 | 84.62% | 100% | 91.67% |
| Additional (20) | Legacy | 0 | 1 | 11 | 8 | 0% | 0% | 0% |
| Additional (20) | Phase 2 | 9 | 2 | 2 | 7 | 81.82% | 81.82% | 81.82% |
| All (60) | Legacy | 2 | 2 | 31 | 25 | 50.00% | 6.06% | 10.81% |
| All (60) | Phase 2 | 31 | 6 | 2 | 21 | 83.78% | 93.94% | 88.57% |

Across these deliberately mixed examples, citation precision was 35/70, recall
34/68 and coverage 63/68. Legacy code had no claim-link metrics. Cases g53 and g58
slipped through by dropping a restriction and changing permission into obligation.
Cases g15–g18, g41 and g45 triggered false alarms. These figures measure a warning
detector on constructed cases. They cannot estimate live model quality.

### Phase 2.2 development comparison

The [new snapshot](results/grounding_phase2_2.json) uses the same input digest as
[Phase 2](results/grounding_phase2.json) at `e2f3ee6`. The development set retains
its original AI labels including disputed cases. Both comparisons use a warning as
the positive class.

| Detector on all 60 | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 2 | 31 | 6 | 2 | 21 | 83.78% | 93.94% | 88.57% |
| Phase 2.2 | 33 | 5 | 0 | 22 | 86.84% | 100% | 92.96% |

The rules now flag g53 and g58. Duration conversion and a leading affirmation
resolve g16 and g17. The new warning on g07 counts as a false positive because its
synthetic label accepts omission of a residents-only restriction. g15, g18, g41 and
g45 still trigger false alarms. Under the stricter checks, supported links fell to
34/70 and supported claims to 33/68. Coverage remains 63/68. These counts describe
decisions on deliberately mixed development inputs. They cannot measure accuracy
on unseen model answers.

The English rules distinguish permission, obligation and recommendation. They retain
selected temporal and conditional qualifiers, negation positions and inclusive or
strict bounds. Exact duration conversion uses minutes through weeks, separately
months and years. The parser handles number words zero to twelve for durations and
a narrow two-subject pattern with “respectively”. It does not infer exchange rates,
variable month lengths, business calendars or general legal equivalence. Ambiguous
dates, exceptions spanning sentences, nested negation and long paraphrases remain hard.

### Independent human review

Run `python scripts/human_review.py review r1` from this module with its environment
activated. The [review protocol](data/review/README.md) describes the five dimensions,
resuming and exporting results. `data/review/cases.jsonl` has 50 new AI-authored
questions and candidate answers on distinct public pages, plus a separate historical
sample of 20 real saved answers. No human labels are bundled. The latter sample tests
page-level support only. Original ordered chunks were unavailable. Keep both cohorts
out of development, model prompts, tuning and regression fixtures.

### Optional re-review of the synthetic development set

```bash
mkdir -p outputs
python scripts/grounding_eval.py --export outputs/review.jsonl
# After a reviewer fills out the file
python scripts/grounding_eval.py --reviews outputs/review.jsonl
```

Export creates a new shuffled JSONL file without predictions or expectations. Give the
reviewer only that file. Keep the IDs, questions, answers and ordered sources unchanged.
Read each claim against its own cited passage. Check parties, roles, time, scope, units,
negation and conflicts. Mark `supported` only if every claim is supported and all links
are valid and relevant. Otherwise mark `needs_review` and identify the problem and source
in `reason`. Use `uncertain` for ambiguous cases and resolve disagreements separately.
Set `reviewer` to a reviewer alias and `attested` to true only after personal review.
The importer checks the evidence and requires an explicit decision, reason and attestation.
It excludes uncertain and unreviewed items and never fills gaps with synthetic labels.
Attestation is self-reported. Reviewer identity cannot be verified by this tool.

For a fresh full pipeline run use a unique `--label` with `scripts/eval_answers.py`.
It requires the local model backend. Replay with
`python scripts/rescore_answers.py results/answers_v2_LABEL.json` using the same raw corpus.
Ordered chunk IDs and SHA-256 digests bind the evidence. Legacy page labels lack these
details, so replay rejects those runs and leaves historical files intact.

## Findings so far

- `nomic-embed-text` separates related from unrelated sentences well in English
  (cosine gap ~0.25) but poorly in Turkish (~0.07). The corpus is English, so it fits.
- Qdrant demo: top-1 correct for 4/4 questions with few shared words ("CO detector" →
  "carbon monoxide alarms"), but margins are small (0.592 vs 0.576), so answers should use
  top-k chunks and retrieval is evaluated with hit@k.
- Prompt strictness matters: a strict "only answer from sources" prompt made the 3B model
  refuse a question that needed one inference step ("once per year" → "no"). Allowing simple
  inference fixed it while the out-of-document question was still refused.

For private collection backups and verified restore see the [recovery runbook](../05-platform/RECOVERY.md).

### Operational metrics

`/metrics` exposes `rag_grounding_checks_total` by fixed verdict,
`rag_invalid_citations_total`, `rag_unsupported_claims_total`,
`rag_conflicting_claims_total`, `rag_grounding_duration_seconds` and
`rag_ingestion_failures_total` by rejected/backend response. An unsupported
claim has zero supporting links. A claim may trigger multiple counters.
The retrieval stage remains in `rag_stage_duration_seconds`. Validation time is
included in the generation stage, so do not add it twice. Restrict metrics to
the monitoring network. See [platform monitoring](../05-platform/README.md#day-4-monitoring).

### Console contracts

Authenticated callers may opt into `GET /documents?versions=true`. This returns
`{retrieval, documents: [{doc_id, chunks, version}]}`. The original list shape
remains the default. Send `If-None-Match: *` for create-only uploads or
`If-Match: "<version>"` for a conditional replacement or deletion. A stale
version returns 412. Unconditional API requests retain their original behavior.

Each /ask source includes a version and an opaque evidence_id. Authenticated
`GET /evidence/{evidence_id}` returns the active chunk text, doc_id, page,
region and version. Foreign, deleted and superseded evidence returns 404.
The service stores extracted passages, not the original PDF. Use the same
service identity throughout. See [the console](../06-web-console/README.md).
