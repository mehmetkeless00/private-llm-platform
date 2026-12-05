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
