"""Prometheus metrics: HTTP traffic plus LLM-specific signals (TTFT, tokens/s, token usage).

Label values are kept low-cardinality on purpose: route templates (not raw URLs) and a
small fixed set of endpoints. Never put user input or keys into labels.
"""

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "http_requests_total", "HTTP requests by route and status.", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds",
    "Time until response headers are sent (for streaming this is close to TTFT).",
    ["route"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 120),
)

LLM_IN_FLIGHT = Gauge("llm_requests_in_flight", "Generations currently running against the model.")
LLM_TTFT = Histogram(
    "llm_time_to_first_token_seconds",
    "Time from request start to the first generated token (streaming endpoints).",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 2, 3, 5, 10, 20, 30),
)
LLM_TOKENS_PER_SECOND = Histogram(
    "llm_output_tokens_per_second",
    "Decode speed per request, from Ollama's eval_count / eval_duration.",
    ["endpoint"],
    buckets=(1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100),
)
LLM_PROMPT_TOKENS = Counter("llm_prompt_tokens_total", "Prompt tokens processed.", ["endpoint"])
LLM_COMPLETION_TOKENS = Counter(
    "llm_completion_tokens_total", "Completion tokens generated.", ["endpoint"]
)
LLM_UPSTREAM_ERRORS = Counter(
    "llm_upstream_errors_total", "Failed calls to the model backend.", ["error_type"]
)


def observe_generation(endpoint: str, final: dict, ttft_seconds: float | None = None) -> None:
    """Record metrics from Ollama's final message (non-streaming reply or last stream chunk)."""
    LLM_PROMPT_TOKENS.labels(endpoint).inc(final.get("prompt_eval_count", 0))
    LLM_COMPLETION_TOKENS.labels(endpoint).inc(final.get("eval_count", 0))
    eval_ns = final.get("eval_duration") or 0
    if eval_ns > 0:
        LLM_TOKENS_PER_SECOND.labels(endpoint).observe(final["eval_count"] / (eval_ns / 1e9))
    if ttft_seconds is not None:
        LLM_TTFT.labels(endpoint).observe(ttft_seconds)
