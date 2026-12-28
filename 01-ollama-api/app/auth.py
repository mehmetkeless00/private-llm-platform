"""API-key auth with the OpenAI header format: `Authorization: Bearer <key>`.

A first, simple step. Per-team keys, budgets and rate limits come with LiteLLM in Week 5.
"""

import os
import secrets
from typing import Annotated

from fastapi import Header


def _load_keys() -> list[str]:
    raw = os.getenv("API_KEYS", "")  # comma-separated, e.g. "key-team-a,key-team-b"
    return [k.strip() for k in raw.split(",") if k.strip()]


API_KEYS = _load_keys()


class AuthError(Exception):
    """Turned into an OpenAI-style 401 by the handler in main.py."""


def is_valid(key: str) -> bool:
    # compare_digest takes the same time whether the first or the last character differs,
    # so an attacker cannot guess a key character by character from response times.
    return key.isascii() and any(
        valid.isascii() and secrets.compare_digest(key, valid) for valid in API_KEYS
    )


async def require_api_key(authorization: Annotated[list[str] | None, Header()] = None) -> None:
    """FastAPI dependency. Fails closed: with no keys configured, every request is rejected."""
    if not authorization or len(authorization) != 1:
        raise AuthError
    scheme, _, key = authorization[0].partition(" ")
    if scheme.lower() != "bearer" or not key or not is_valid(key):
        raise AuthError
