# Private LLM Platform · interview notes

**One-minute summary.** I built a private document assistant and the tooling
to measure and operate it. The APIs run locally, expensive experiments run
separately, and the console connects an answer to a specific document version.
The engineering problem was preserving isolation and making failures observable
while keeping the local environment small.

## Questions worth rehearsing

**What happens after upload?** The [RAG API](../03-rag-service/app/main.py)
authenticates before parsing the file. It limits input, extracts text per page,
splits it into overlapping word windows and embeds batches. The
[store](../03-rag-service/app/store.py) stages chunks under a fresh version,
checks the write and switches the manifest. A failed stage leaves the previous
version readable. A lost publication acknowledgement requires reconciliation
before a retry. Old chunks can consume storage until recovery.

**Why hybrid retrieval?** Dense similarity helps paraphrases. BM25 helps exact
names and legal terms. The [retriever](../03-rag-service/app/retrieval.py)
merges ranks because the scores have different scales. Qdrant filters by owner
and version. The lexical index is scoped to the same principal. Rebuilding it
after changes costs time and memory, which limits this approach at scale.

**What does a citation prove?** A reference identifies a passage. The validator
checks support, conflicts and numerical associations. In the recorded example
the source qualifies the deadline with a condition. The answer drops that
condition and is flagged. Warning F1 measures detection of risky answers.
Citation precision measures support for individual links. Human evaluation is
still pending.

**How would you explain the latency results?** Separate time to first token,
decode time per token and aggregate output tokens per second. At high
concurrency the historical AWQ run improved throughput while increasing p95
time to first token. Match model and tokenizer revisions, workloads, quality
samples and hardware before drawing a regression conclusion. A historical
self-comparison checks the comparison tool only.

**Why a server-side console?** One FastAPI process isolates service keys and
reduces operational overhead. CSRF checks protect cookie-authenticated calls.
An operator may read aggregate reports but cannot inspect other users' PDFs.
Restarts invalidate sessions. Scaling would require shared identity and session
management plus coordinated document publication.

**How would you recover from data loss?** Quiesce writers, verify the archive,
restore to a new target and compare active data fingerprints. Validate the
application against the recovered target before an authorized cutover. Keep
the previous target for rollback. The isolated drill does not establish a
production recovery objective.

**What would block a release?** Failed checks, unexpected secrets, unchecked
spending, missing per-service credentials or a GitOps change that could deploy
without review. The current chart tracks main and the pinned image must match
the current RAG contract. Rehearse rollout and rollback in a separate cluster.
