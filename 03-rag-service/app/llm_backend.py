"""Where model calls go: straight to Ollama, or through an OpenAI-compatible gateway.

    LLM_API=ollama  (default)  Ollama's native API: /api/chat, /api/embed
    LLM_API=openai             OpenAI API: /v1/chat/completions, /v1/embeddings
                               (LiteLLM gateway, vLLM, or Ollama's own /v1)
    LLM_BASE_URL               defaults to OLLAMA_URL, so old configs keep working
    LLM_API_KEY                sent as "Authorization: Bearer ..." if set (gateway virtual key)

In the cluster the service uses LLM_API=openai against LiteLLM, so its calls get a key,
a rate limit, a budget and a line in the spend log like every other client.
"""

import os

import httpx

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_API = os.environ.get("LLM_API", "ollama")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", OLLAMA_URL)
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")

APIS = ("ollama", "openai")
if LLM_API not in APIS:
    raise ValueError(f"LLM_API must be one of {APIS}, got {LLM_API!r}")


def make_client(read_timeout: float, base_url: str = LLM_BASE_URL, api_key: str = LLM_API_KEY):
    """httpx client for the model backend: auth header if a key is set, retries on connect
    errors only (a retried generation would cost a second full answer)."""
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
        timeout=httpx.Timeout(read_timeout, connect=2),
        transport=httpx.HTTPTransport(retries=2),
    )
