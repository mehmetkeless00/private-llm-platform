import json

import httpx
import respx

from app import embeddings
from app.embeddings import Embedder


def make() -> Embedder:
    return Embedder(model="m", client=httpx.Client(base_url="http://ollama"))


@respx.mock
def test_embed_sends_model_and_texts():
    route = respx.post("http://ollama/api/embed").mock(
        return_value=httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]})
    )
    assert make().embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert route.calls.last.request.read() == b'{"model":"m","input":["a","b"]}'


@respx.mock
def test_embed_splits_into_batches(monkeypatch):
    monkeypatch.setattr(embeddings, "BATCH_SIZE", 2)

    def reply(request):
        n = len(json.loads(request.content)["input"])
        return httpx.Response(200, json={"embeddings": [[0.0]] * n})

    route = respx.post("http://ollama/api/embed").mock(side_effect=reply)
    assert len(make().embed(["a", "b", "c"])) == 3
    assert route.call_count == 2  # [a, b] + [c]


@respx.mock
def test_dim_probes_once():
    route = respx.post("http://ollama/api/embed").mock(
        return_value=httpx.Response(200, json={"embeddings": [[0.0, 0.0, 0.0]]})
    )
    e = make()
    assert e.dim == 3 and e.dim == 3
    assert route.call_count == 1


@respx.mock
def test_openai_embeddings_sorted_by_index_and_key_sent():
    route = respx.post("http://gw/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )
    )
    emb = Embedder(model="m", base_url="http://gw", api="openai", api_key="sk-test")
    assert emb.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-test"
