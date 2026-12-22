"""Server-controlled Bearer key bindings, independent of the outbound LLM key."""

import os
import re
import secrets
from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    owner_id: str


def load_keys() -> dict[str, Principal]:
    raw = os.getenv("RAG_API_KEYS", "").strip()
    keys = {}
    if raw:
        for entry in raw.split(","):
            match = re.fullmatch(
                r"([A-Za-z0-9_-]{1,64}):([A-Za-z0-9_-]{1,64}):([A-Za-z0-9._~-]{1,256})",
                entry.strip(),
            )
            if not match or match[3] in keys:
                raise ValueError("Invalid or duplicate RAG_API_KEYS binding")
            keys[match[3]] = Principal(match[1], match[2])
    return keys


def authenticate(headers: list[str], keys: dict[str, Principal]) -> Principal | None:
    if len(headers) != 1:
        return None
    scheme, _, key = headers[0].partition(" ")
    if scheme.lower() != "bearer" or not key.isascii():
        return None
    return next((p for token, p in keys.items() if secrets.compare_digest(token, key)), None)
