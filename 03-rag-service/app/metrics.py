"""Prometheus metrics for the RAG service: HTTP traffic plus the two stages of /ask.

Retrieval (embed the question + vector/BM25 search) and generation (the LLM call) are timed
separately: when /ask gets slow, this shows which side to look at. Labels stay
low-cardinality (route templates, fixed stage names); never user input.
"""

from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests by route and status.", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Time until the response is sent.",
    ["route"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120),
)
RAG_STAGE_SECONDS = Histogram(
    "rag_stage_duration_seconds",
    "Duration of one /ask stage: retrieval (embedding + search) or generation (LLM).",
    ["stage"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120),
)
RAG_RETRIEVED_CHUNKS = Histogram(
    "rag_retrieved_chunks", "Chunks passed to the LLM per question.", buckets=(1, 2, 4, 6, 8, 10)
)

GROUNDING_SECONDS = Histogram(
    "rag_grounding_duration_seconds",
    "Validation time within the generation stage.",
    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
)
GROUNDING = Counter("rag_grounding_checks_total", "Answers by heuristic result.", ["status"])
INVALID = Counter("rag_invalid_citations_total", "Invalid tags, deduplicated within each claim.")
UNSUPPORTED = Counter("rag_unsupported_claims_total", "Claims without a supporting link.")
CONFLICTS = Counter("rag_conflicting_claims_total", "Claims with at least one conflicting passage.")
INGEST_FAILURES = Counter(
    "rag_ingestion_failures_total", "Unsuccessful upload responses.", ["reason"]
)


def observe_grounding(report: dict) -> None:
    GROUNDING.labels(report["status"]).inc()
    claims = report["claims"]
    INVALID.inc(sum(len(c["invalid_citations"]) for c in claims))
    UNSUPPORTED.inc(sum(not c["supported_by"] for c in claims))
    CONFLICTS.inc(sum(bool(c["conflicting_sources"]) for c in claims))
