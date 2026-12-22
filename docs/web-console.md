# Web console architecture

**Phase 4 implementation** · [Startup and tests](../06-web-console/README.md) · [Screenshots](../README.md#web-console)

The console ships as a separate, optional FastAPI process. Jinja renders login
and the authenticated shell. Browser modules load the six views on demand.
The browser keeps the last question and answer in the current tab's memory.
Reloading the page discards them. The service uses fixed outbound routes and has
no Qdrant, PostgreSQL, model host, gateway or Kubernetes credentials.

```mermaid
flowchart LR
  Browser -->|same origin| Console[FastAPI and Jinja]
  Console -->|per-user key| RAG[RAG API]
  Console -->|separate key| Catalog[Ollama API]
  Console -->|operator summaries| Files[Reviewed artifacts]
  Browser -. operator links .-> Grafana
  Browser -. operator links .-> ArgoCD
```

## Implemented contracts

| Browser route | Service behavior |
|---|---|
| POST /login | Check a console passphrase with scrypt and validate the RAG binding against a versioned private listing. Unknown accounts and invalid passwords get a generic error. Login requires RAG availability. |
| POST /api/logout | Revoke the opaque session and clear the cookie. Sessions also expire after 30 minutes, on upstream authentication failure or process restart. |
| GET /api/overview | Probe both APIs concurrently at /live and /health. Read the configured model from /v1/models when bound. Only operators receive selected numeric aggregates from RAG /metrics. |
| GET /api/documents | Read /documents?versions=true. Only active documents appear. Chunk counts, retrieval mode and versions come from the service. |
| POST /api/documents | Accept a single PDF up to 20 MiB. Create uses If-None-Match star. A confirmed replacement includes the quoted observed version in If-Match. |
| DELETE /api/documents/{id} | Require an observed version. The UI prompts first. RAG checks ownership and version under its writer lock. HTTP 412 means refresh and review the new version. |
| POST /api/ask | Send a single question, k from 1 to 10 and optional doc_id. The RAG API returns a complete answer. Cancelling the wait can leave inference running. |
| GET /api/evidence/{ref} | Resolve the cited chunk in RAG. Check the authenticated scope, active manifest and exact reference. The UI verifies the returned document, version and page before showing text. |
| GET /api/reports | Operators only. Five fixed local summary files are checked for path, size and SHA-256 before projection. A missing or changed bundle fails closed. |
| GET /live and /health | Console process probes. Dependency status appears separately on Overview. |

[Route handlers](../06-web-console/console/main.py) select credentials from trusted
[account bindings](../06-web-console/console/accounts.py). The login page has
no JavaScript. Cookies use HttpOnly, SameSite Strict and Secure with the Host
prefix under HTTPS. The server checks exact Host, mutation Origin and a per-session
CSRF token for all /api calls. The login form relies on Origin before a session
exists. Response caching is disabled. A restrictive CSP, automatic template
escaping, text nodes and [response projections](../06-web-console/console/contracts.py)
limit exposure to untrusted content. The process caps sessions at 128 and permits
15 sign-in attempts per minute globally. It accepts one upload at a time and
requires a bounded Content-Length. Operators cannot bypass document ownership.

## Interpretation and scope

- Refresh is explicit. Readiness is a probe at one point in time. RAG readiness
  tests Qdrant. A catalog entry identifies a configured model even when its
  inference host is unavailable. Average retrieval time uses the RAG histogram
  sum and count since process start. An em dash indicates missing data.
- The [artifact index](../06-web-console/console/reports.py) records Git snapshot
  dates. Update paths, hashes and dates together after reviewing new artifacts.
  Benchmark lines use the legacy concurrency categories. The AI judge in the
  console uses the answers CSV's correct column. The README's separate Claude
  assessment uses manual_correct. Both assessments are automated. The synthetic
  development cases are separate from the paused, unlabelled human evaluation.
- Citations connect retrieved text to claim checks. The validator is heuristic.
  The recorded demo illustrates a conditional passage and a less qualified
  answer that the validator flags. A user must review the underlying rule.
- The console uses native JavaScript without compilation. No standalone SSE
  chat, live model comparison, original PDF download, direct Prometheus queries
  or cluster administration is included. The service APIs remain independently
  accessible. Grafana provides time series. Argo CD handles deployments.
- This single-worker design targets trusted local use. Identity-provider
  integration, multi-replica session management and external TLS deployment
  need separate validation.

## Local verification

Chromium exercised sign-in, upload, replacement, cancellation, errors, recorded
answer playback, current and deleted evidence, operator restrictions and a second
tenant. The desktop viewport was 1440 × 1200 and the mobile viewport 390 × 844.
A separate loopback smoke test ran all three FastAPI processes with the model
host intentionally unavailable. Console RSS was 84,288 KiB at one sample.
This was a functional check, not a load benchmark.

<details>
<summary>Original Phase 4 proposal and deferred work (historical)</summary>

## Architecture decision

Start with a small FastAPI backend for frontend (BFF), Jinja templates, a locally
served CSS file and typed browser modules compiled by a minimal TypeScript build.
Use native forms, URL state for public filters, fetch with AbortController for API
calls, a streaming reader for POST-based SSE and plain SVG or tables for small
experiment series. Let Grafana handle long time series. Ship static assets with
the BFF. Keep a single local process for sessions and no additional database, Redis,
Node runtime or model. Prefer progressive enhancement and independent screens over
a client-side application shell for this eight-GB demo. Revisit a SPA if persistent
multi-chat state or live editing becomes a real requirement.

```mermaid
flowchart LR
  Browser -->|same origin HTTPS| Console[FastAPI console]
  Console -->|user RAG credential| RAG[RAG API]
  Console -->|separate chat credential| Chat[Ollama API]
  Console -->|named read queries| Metrics[Prometheus]
  Console -->|allowlisted summaries| Reports[Read-only experiment bundle]
  Browser -. operator links .-> Grafana
  Browser -. operator links .-> ArgoCD
```

Keep the existing service endpoints and have the console translate their contracts.
The BFF has no direct access to Qdrant, PostgreSQL, the Kubernetes API, model hosts,
backup files, training data or the RAG service's outbound gateway credential.

## Source contracts and screens

| Screen | Current evidence | First implementation and gaps |
|---|---|---|
| Overview | [RAG routes](../03-rag-service/app/main.py), [Ollama routes](../01-ollama-api/app/main.py) | Show readiness, latest experiment timestamp, own document count and navigation. Keep fleet-wide request and failure trends operator-only. Distinguish stale, unavailable and zero. |
| RAG playground | POST /ask accepts question (3–1000 characters), k (1–10, default 4) and optional doc_id | Single question per request. Keep transcript in tab memory. Mark that earlier turns are not sent. Show a cancellable pending state, elapsed time, answer and warnings. No RAG streaming or model selector in this API. |
| Chat | POST /chat, /chat/stream in [main.py](../01-ollama-api/app/main.py), POST /v1/chat/completions in [openai_api.py](../01-ollama-api/app/openai_api.py) | Offer native single-turn and OpenAI-format multi-turn separately. Stream POST via fetch. Parse partial lines, token, done, error and disconnect. Preserve incomplete status. Do not retry a generation automatically. |
| Documents | GET /documents, multipart POST /documents, DELETE /documents/{doc_id} | Display doc_id and chunk count. Preview the derived ID, prompt before replacement, send file, region and optional ID only. Allow one active upload. Refresh listing after mutation. Require explicit confirmation before deletion. The API has no original PDF download, modification timestamp or conditional update. |
| Citation viewer | [answer.py](../03-rag-service/app/answer.py) returns numbered sources with 200-character snippets, page, score and cited flag. [grounding.py](../03-rag-service/app/grounding.py) returns claim-level decisions | Select a tag and highlight its supporting, invalid or conflicting sources by one-based index. Distinguish cited, supported, conflicting and abstained. Show omitted evidence and unverified numbers. Never use a score as a confidence percentage. |
| Model comparison | GET /v1/models lists the single configured Ollama model. The completions route rejects other IDs. [Gateway configuration](../05-platform/argocd/apps/litellm.yaml) also contains an embedding model | Begin with historical comparison. Only enable live comparison with two distinct configured chat targets, per-user grants and explicit budgets. Run identical prompts serially with fixed settings. Keep retrieved context separate. Disable unavailable targets. |
| Benchmarks | [02 results](../02-vllm-benchmark/results/summary.csv), [experiment contract](../02-vllm-benchmark/experiment.py) | Plot output tokens/s, TTFT p95, TPOT, errors, GSM8K and memory by precision and concurrency. Label legacy and unpinned runs. Expose provenance, comparison thresholds and unmatched workloads. |
| Evaluation | [Retrieval](../03-rag-service/results/retrieval.csv), [grounding](../03-rag-service/results/grounding_phase2_2.json), [fine-tuning](../04-fine-tuning/results/summary.csv), [review protocol](../03-rag-service/data/review/README.md) | Separate retrieval, answer grading, grounding, extraction F1 and hallucination rate. Show denominators and split. Historical manual_correct is AI assessment. Allow only redacted aggregate reviewer counts and agreement. No identity or case drill-down. No automatic labelling or frontend review workflow. |
| Health and operations | GET /live, /health, /metrics on both services, [Helm monitoring](../05-platform/charts/llm-platform/templates/monitoring.yaml) | Show service-specific liveness and readiness, latency, PVC capacity and time since recovery checks. RAG readiness tests Qdrant availability, not a real inference. Missing telemetry is unknown. No cluster or recovery mutation actions. |

## Identity and data boundaries

1. Local operator demo binds to loopback. Use a same-origin session exchange over TLS
   for non-loopback access. Validate a supplied RAG key through the private document
   list. Use a separate chat binding checked via /v1/models. Both APIs accept Bearer
   headers but use independent key stores. Never exchange one key for the other.
2. Keep credentials in per-session server memory, scoped to exactly one allowlisted
   upstream. Issue a short-lived random opaque session cookie with HttpOnly, Secure
   and SameSite=Strict. Rotate on authentication and clear on logout, expiry and 401.
   No secrets in asset bundles, local storage, query strings, events or request logs.
   Use CSRF tokens and origin validation on mutations. Disable shared HTTP caches.
3. RAG derives the tenant and owner from its own verified key. Drop all client
   identity fields and forwarded authorization headers. Never share cached private
   results between sessions. There is no current operator role in RAG. Protect
   fleet metrics and reports using separate server-side operator authorization
   (default deny). Before multi-user deployment integrate an existing trusted identity
   provider and explicit user-to-service binding. Never use a shared RAG admin key.
4. Escape every answer, source and filename as text. Disable raw HTML, inline script,
   external assets and arbitrary model-provided links. Enforce a restrictive CSP.
   Bound request bodies before form parsing and forward uploads without unbounded
   buffering. Preserve the backend's 20 MiB file limit, region syntax and Retry-After.
5. Use timeouts per upstream. Treat 401 as re-authentication, 404 as unavailable in
   the current scope, 409 as an empty library, 413/415/422 as correctable input,
   429 as backpressure, and 502/503/504 as dependency errors. A timeout may leave
   an unknown upload outcome. Refresh state before any retry. Never echo raw upstream
   errors to the browser.

## Proposed BFF and service changes

| Proposed route | Implementation boundary |
|---|---|
| POST /session, DELETE /session | Bind and revoke the in-memory session. No credentials in responses. |
| /console/documents, /console/ask, /console/chat | Explicit typed adapters for the operations above. No generic proxy or user-selected host. |
| GET /console/health | Parallel bounded readiness checks with independent timeouts and last-success timestamps. |
| GET /console/reports/{run_id} | Resolve opaque IDs from an allowlisted, read-only artifact index. Validate schema, size, hash, origin, split and units offline. Reject traversal, symlinks, private files and raw logs. |
| GET /console/series/{metric} | Operator only. Map fixed metric names to reviewed PromQL. Cap time range and sample count, cache only aggregate series for 30 seconds. |
| Future RAG evidence endpoint | A full excerpt requires a version-bound opaque reference, re-authentication and owner checks inside RAG. Reject stale or deleted versions. The current response lacks full passages. Never reconstruct citations by searching again. |

For PDF replacement safety add an expected-version precondition in the RAG service
before enabling competing editors. A document list precheck alone can race. For
an original PDF viewer first design separate encrypted, owner-scoped object storage
and its retention, erasure and backup lifecycle. Today Qdrant holds extracted text
and vectors. Defer that viewer until the storage policy is agreed.

## Grafana, Argo CD and networking

Configure trusted base URLs per environment. Link to Grafana dashboard UIDs
`llm-platform` and `rag-operations` using only time ranges. Link to the Argo CD
applications `llm-platform`, `monitoring`, `litellm` and `litellm-db`. Let each system
enforce its own login. Do not embed an administrator token or expose sync, rollback
or delete. If read-only Argo status is later needed, allow only a fixed application
list and the minimal get permission. Display resource health separately from sync
status.

Start locally with approved service tunnels. The current [NetworkPolicies](../05-platform/charts/llm-platform/templates/networkpolicy.yaml)
deny traffic by default. A later deployment requires explicit console ingress and
egress for DNS, the two APIs and approved monitoring reads. Keep data services
private. Require a tested service image with the new API contracts before deployment.
Helm's historical image tag does not guarantee local source parity.

## Delivery order and acceptance tests

1. **Contracts and session.** Export OpenAPI schemas offline, validate typed fixtures,
   build login and health views. Test expired keys, missing operator grants, CSRF,
   malicious document text and logout. Confirm no credential persistence in browser
   storage, logs or telemetry.
2. **Document and RAG demo.** Test two owners using the same ID and different text.
   Upload, replace, ask, inspect source and delete within one scope. Verify the
   other session remains isolated. Exercise invalid references, conflicts, refusal,
   duplicate upload, timeout and keyboard-only operation.
3. **Streaming and experiments.** Test interrupted SSE, cancellation, wrong model,
   empty run, mixed revisions and absent human scores. Show only actual eligible
   comparisons. Separate data timestamps from page refresh time.
4. **Operations.** Verify operator-only access, missing targets, links, narrow mobile
   layout and accessible chart tables. Pause polling on hidden tabs. Measure RSS
   and idle CPU on the laptop before adding dependencies. Capture a sanitized demo
   with disposable data, then decide whether to deploy.

No automatic model downloads, live benchmarks, training, retention actions or
infrastructure changes belong in the first release.

</details>
