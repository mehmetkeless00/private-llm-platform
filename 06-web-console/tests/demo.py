"""Local browser fixture only. No Docker, real keys, model calls or filesystem stores."""

import asyncio
import base64
import json
import os
import secrets
import socket
import sys
from pathlib import Path

import httpx
import uvicorn
from qdrant_client import QdrantClient

from console.accounts import account
from console.main import create_app

RAG = Path(__file__).resolve().parents[2] / "03-rag-service"
sys.path.insert(0, str(RAG))
os.environ.update(
    LLM_API="ollama",
    RETRIEVAL="hybrid+region",
    RAG_URL="http://rag.test",
    CHAT_URL="http://offline.test",
)

record = json.loads((RAG / "results/answers_hybrid-region-k4.json").read_text())[
    "rows"
][1]
# UK Tenant Fees Act 2019 guidance for tenants, section 5. Re-paginated for this test.
PASSAGE = (
    "If your landlord returns the holding deposit they must give it back within 7 days."
)


def pdf():
    stream = f"BT /F1 11 Tf 30 700 Td ({PASSAGE}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    doc = "%PDF-1.4\n"
    refs = "0000000000 65535 f \n"
    for i, obj in enumerate(objects, 1):
        refs += f"{len(doc):010} 00000 n \n"
        doc += f"{i} 0 obj\n{obj}\nendobj\n"
    return (
        doc
        + f"xref\n0 6\n{refs}trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{len(doc)}\n%%EOF\n"
    ).encode()


class Vectors:
    model = "constant-test"

    def embed_one(self, text):
        return [1.0, 0.0, 0.0]

    def embed(self, texts):
        return [self.embed_one(t) for t in texts]


def replay(request):
    if (
        record["question"] not in request.content.decode()
        or PASSAGE not in request.content.decode()
    ):
        return httpx.Response(503)
    return httpx.Response(200, json={"message": {"content": record["answer"]}})


async def serve():
    from app.main import create_app as rag_app
    from app.store import ChunkStore

    key = secrets.token_hex()
    password = secrets.token_urlsafe()
    other = secrets.token_hex()
    os.environ["RAG_API_KEYS"] = (
        "sandbox:operator:" + key + ",another:operator:" + other
    )
    client = QdrantClient(":memory:")
    chat = httpx.Client(
        base_url="http://replay.test", transport=httpx.MockTransport(replay)
    )
    rag = rag_app(Vectors(), ChunkStore(client), chat)
    upstream = httpx.ASGITransport(app=rag)

    async def dispatch(request):
        if request.url.host != "rag.test":
            return httpx.Response(503)
        await asyncio.sleep(0.13)
        return await upstream.handle_async_request(request)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = "http://127.0.0.1:" + str(sock.getsockname()[1])
        os.environ["CONSOLE_ORIGIN"] = origin
        app = create_app(
            {
                "operator": account(password, key, operator=True),
                "member": account(password, other),
            },
            transport=httpx.MockTransport(dispatch),
            replay=True,
        )
        async with rag.router.lifespan_context(rag):
            config = uvicorn.Config(
                app, access_log=False, log_level="warning", proxy_headers=False
            )
            server = uvicorn.Server(config)
            task = asyncio.create_task(server.serve(sockets=[sock]))
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Startup failed")
                await asyncio.sleep(0.02)
            # Dedicated subprocess pipe. No credentials in the CLI, logs or screenshots.
            print(
                json.dumps(
                    {
                        "url": origin,
                        "pass": password,
                        "pdf": base64.b64encode(pdf()).decode(),
                        "question": record["question"],
                        "answer": record["answer"],
                    }
                ),
                flush=True,
            )
            await task


if __name__ == "__main__":
    asyncio.run(serve())
