import importlib.util
from pathlib import Path

import httpx
import pytest
import respx

spec = importlib.util.spec_from_file_location(
    "eval_extraction", Path(__file__).parents[1] / "scripts/eval_extraction.py"
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

OK = {"choices": [{"message": {"content": '{"bedrooms": 2}'}}]}


@respx.mock
def test_ask_retries_server_errors(monkeypatch):
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    route = respx.post("http://x/v1/chat/completions").mock(
        side_effect=[httpx.Response(500), httpx.ConnectError("down"), httpx.Response(200, json=OK)]
    )
    client = httpx.Client(base_url="http://x/v1")
    assert ev.ask(client, "m", [], json_mode=False) == '{"bedrooms": 2}'
    assert route.call_count == 3


@respx.mock
def test_ask_gives_up_and_does_not_retry_client_errors(monkeypatch):
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    respx.post("http://x/v1/chat/completions").mock(return_value=httpx.Response(500))
    with pytest.raises(RuntimeError, match="resume"):
        ev.ask(httpx.Client(base_url="http://x/v1"), "m", [], json_mode=False)
    respx.post("http://y/v1/chat/completions").mock(return_value=httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        ev.ask(httpx.Client(base_url="http://y/v1"), "m", [], json_mode=False)
