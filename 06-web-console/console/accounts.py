"""Provision server-side service bindings. No service token enters the login form."""

import argparse
import hashlib
import json
import os
import re
import secrets
from getpass import getpass
from pathlib import Path


def digest(password, salt):
    return hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1
    ).hex()


def account(password, rag, chat="", operator=False):
    if (
        len(password) < 14
        or password in (rag, chat)
        or not re.fullmatch(r"[A-Za-z0-9._~-]{1,256}", rag)
        or (chat and (rag == chat or not re.fullmatch(r"[!-~]+", chat)))
    ):
        raise ValueError(
            "Use a separate passphrase (14+ characters) and distinct valid service keys"
        )
    salt = secrets.token_hex(16)
    return {
        "salt": salt,
        "digest": digest(password, salt),
        "rag": rag,
        "chat": chat,
        "operator": operator,
    }


def load():
    records = json.loads(Path(os.environ["CONSOLE_ACCOUNTS"]).read_text())
    if not records or len({v["rag"] for v in records.values()}) != len(records):
        raise ValueError("Require one distinct RAG binding per user")
    return records


def main():
    args = argparse.ArgumentParser()
    args.add_argument("file")
    path = args.parse_args().file
    users = {}
    while True:
        name = input("Console username: ").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name) or name in users:
            args.error("Invalid or duplicate username")
        password = getpass("New console passphrase (14+ characters): ")
        if password != getpass("Repeat passphrase: "):
            args.error("Passphrases differ")
        rag = getpass("Existing private RAG key (key only): ")
        if any(u["rag"] == rag for u in users.values()):
            args.error("Duplicate RAG binding")
        users[name] = account(
            password,
            rag,
            getpass("Ollama API key (optional): "),
            input("Grant operator access? [y/N] ") == "y",
        )
        if input("Another account? [y/N] ") != "y":
            break
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
    ) as out:
        json.dump(users, out)


if __name__ == "__main__":
    main()
