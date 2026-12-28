"""Prometheus metrics: exposed on /metrics and updated by requests."""

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import OLLAMA_URL, app
from tests.conftest import AUTH

client = TestClient(app, headers=AUTH)

FINAL = {
    "model": "llama3.2:3b",
    "message": {"role": "assistant", "content": "Hi"},
    "done": True,
    "done_reason": "stop",
    "prompt_eval_count": 10,
    "eval_count": 20,
    "eval_duration": 1_000_000_000,  # 20 tokens in 1 s -> 20 tok/s
}


def value(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def ollama():
    with respx.mock(base_url=OLLAMA_URL, assert_all_called=False) as mock:
        yield mock


def test_metrics_endpoint_is_public_prometheus_text():
    r = TestClient(app).get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "llm_time_to_first_token_seconds" in r.text


def test_chat_updates_token_and_speed_metrics(ollama):
    ollama.post("/api/chat").respond(200, json=FINAL)
    ep = "/v1/chat/completions"
    before_completion = value("llm_completion_tokens_total", endpoint=ep)
    before_speed = value("llm_output_tokens_per_second_count", endpoint=ep)

    client.post(ep, json={"messages": [{"role": "user", "content": "hi"}]})

    assert value("llm_completion_tokens_total", endpoint=ep) == before_completion + 20
    assert value("llm_output_tokens_per_second_count", endpoint=ep) == before_speed + 1


def test_http_metrics_use_route_template_not_raw_path():
    before = value("http_requests_total", method="GET", route="unmatched", status="404")
    client.get("/random-path-123")
    client.get("/another-random-path")
    assert value("http_requests_total", method="GET", route="unmatched", status="404") == before + 2


def test_stream_records_ttft_and_releases_in_flight_gauge(ollama):
    ndjson = (
        '{"message": {"content": "Hi"}, "done": false}\n'
        + '{"message": {"content": ""}, "done": true, "done_reason": "stop",'
        + ' "prompt_eval_count": 10, "eval_count": 1, "eval_duration": 50000000}\n'
    )
    ollama.post("/api/chat").respond(200, text=ndjson)
    before = value("llm_time_to_first_token_seconds_count", endpoint="/chat/stream")

    client.post("/chat/stream", json={"message": "hi"})

    assert value("llm_time_to_first_token_seconds_count", endpoint="/chat/stream") == before + 1
    assert value("llm_requests_in_flight") == 0


def test_upstream_errors_are_counted(ollama):
    ollama.post("/api/chat").mock(side_effect=httpx.ConnectError("refused"))
    before = value("llm_upstream_errors_total", error_type="ConnectError")
    client.post("/chat", json={"message": "hi"})
    assert value("llm_upstream_errors_total", error_type="ConnectError") == before + 1
    assert value("llm_requests_in_flight") == 0


def test_custom_method_is_not_a_metric_label():
    client.request("PRIVATEALIAS", "/live")
    assert "PRIVATEALIAS" not in client.get("/metrics").text
