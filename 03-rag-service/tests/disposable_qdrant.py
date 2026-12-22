"""Local disposable Qdrant. Never target an existing URL, container, network or volume."""

import json
import os
import subprocess
import time
import uuid
from contextlib import contextmanager

import httpx

IMAGE = "qdrant/qdrant:v1.20.3"


class Sandbox:
    def __init__(self, context):
        self.context = context
        self.name = "rag-check-" + uuid.uuid4().hex

    def docker(self, *args):
        return subprocess.check_output(
            ["docker", "--context", self.context, *args],
            text=True,
            timeout=60,
            env={k: v for k, v in os.environ.items() if k not in {"DOCKER_HOST", "DOCKER_CONTEXT"}},
        ).strip()

    def wait(self):
        port = self.docker("port", self.cid, "6333/tcp")
        host, _, number = port.partition(":")
        if host != "127.0.0.1" or not number.isdigit():
            raise RuntimeError("expected a loopback-only port")
        self.url = "http://" + port
        with httpx.Client(base_url=self.url, trust_env=False, timeout=1) as client:
            for _ in range(100):
                try:
                    if client.get("/readyz").is_success:
                        version = client.get("/").json()["version"]
                        assert IMAGE.endswith(":v" + version)
                        return
                except httpx.TransportError:
                    pass
                time.sleep(0.2)
        raise RuntimeError("disposable Qdrant not ready")

    @contextmanager
    def running(self):
        endpoint = self.docker(
            "context", "inspect", self.context, "--format", "{{.Endpoints.docker.Host}}"
        )
        if not endpoint.startswith("unix://"):
            raise RuntimeError("only local Docker contexts are supported")
        network = self.docker("network", "create", self.name)
        try:
            self.cid = self.docker(
                "create",
                "--pull=never",
                "--name",
                self.name,
                "--network",
                network,
                "--memory=512m",
                "--cpus=1",
                "--publish",
                "127.0.0.1::6333",
                "--volume",
                "/qdrant/storage",
                "--env",
                "QDRANT__TELEMETRY_DISABLED=true",
                IMAGE,
            )
            try:
                mounts = json.loads(
                    self.docker("inspect", "--format", "{{json .Mounts}}", self.cid)
                )
                volume = next(m["Name"] for m in mounts if m["Destination"] == "/qdrant/storage")
                self.docker("start", self.cid)
                self.wait()
                yield self
            finally:
                self.docker("rm", "-f", "-v", self.cid)
            assert (
                volume
                not in self.docker(
                    "volume", "ls", "--quiet", "--filter", "name=" + volume
                ).splitlines()
            )
        finally:
            self.docker("network", "rm", network)
