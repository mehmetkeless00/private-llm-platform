# 05 — Platform

Kubernetes deployment of the whole stack on the laptop: production Docker images, k3d,
Helm, ArgoCD (GitOps), Prometheus/Grafana monitoring, and a LiteLLM gateway with API keys
and rate limiting.

Status: Week 5 in progress — see [`PLAN.md`](../PLAN.md).

## Architecture (Day 1)

```
macOS host (8 GB)
├── Ollama  :11434   llama3.2:3b + nomic-embed-text on the Metal GPU
└── Colima VM (vz, 4 CPU / 4 GB)
    └── k3d cluster "llm" (1 k3s server node, Traefik disabled)
        └── namespace llm
            ├── ollama-api   Deployment  → Service :8000   (01-ollama-api image)
            ├── rag-service  Deployment  → Service :8001   (03-rag-service image)
            ├── qdrant       Deployment  → Service :6333   (emptyDir; PVC on Day 2)
            └── ollama       Service without selector + EndpointSlice → 192.168.5.2:11434
```

The models stay on the host: Docker on macOS has no GPU, so pods call Ollama through the
`ollama` Service. On a GPU cluster the same Service name would front a vLLM Deployment.

## Setup

```bash
export PATH=/opt/homebrew/bin:$PATH            # brew tools are not on Claude's shell PATH
brew install k3d kubectl helm                  # once
colima start --cpu 4 --memory 4 --vm-type vz
k3d cluster create llm --servers 1 --agents 0 \
  --k3s-arg "--disable=traefik@server:0" --api-port 127.0.0.1:6550 --wait
bash 05-platform/scripts/day1-up.sh            # build, import, secret, apply, wait

kubectl -n llm port-forward svc/ollama-api 18000:8000 &
KEY=$(kubectl -n llm get secret ollama-api-keys -o jsonpath='{.data.API_KEYS}' | base64 -d)
curl -s localhost:18000/chat -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{"message":"What is a security deposit?"}'

# stop everything (frees ~1 GB): k3d cluster stop llm && colima stop
```

## Day 1: images and the local cluster

**Images** (`01-ollama-api/Dockerfile`, `03-rag-service/Dockerfile`):

| | ollama-api | rag-service |
|---|---|---|
| Size | 248 MB | 380 MB |
| Base | `python:3.12-slim`, multi-stage | same |
| User | UID 10001 (non-root) | UID 10001 |
| Dependencies | `requirements.lock` (18 pinned) | `requirements.lock` (28 pinned) |

- Multi-stage: the build stage installs into `/opt/venv`; the final stage copies only the
  venv and `app/`, so pip and build leftovers do not ship.
- `requirements.lock` is generated with `pip-compile` inside `python:3.12-slim` (Linux
  wheels), so a rebuild tomorrow installs the same versions.
- Numeric UID: Kubernetes `runAsNonRoot` can only verify a number, not a user name.
- Exec-form `CMD`: uvicorn is PID 1 and gets SIGTERM directly → graceful shutdown.

**Pod hardening** (`manifests/30-*.yaml`, `40-*.yaml`): `runAsNonRoot`, read-only root
filesystem (writable `emptyDir` only for `/tmp` and the model cache), all Linux
capabilities dropped, no privilege escalation, `seccompProfile: RuntimeDefault`, no
ServiceAccount token. Memory requests + limits; CPU requests only (a CPU limit would
throttle and add latency; requests already give a fair share).

**Probes:** both services got a new `/live` endpoint.

| Probe | Endpoint | Checks | On failure |
|---|---|---|---|
| liveness | `/live` | the process answers | container restart |
| readiness | `/health` | Ollama / Qdrant reachable | no traffic, no restart |

Seen on the first deploy: Ollama was unreachable for a while → `/health` 503 for 6 minutes,
`/live` 200, 0 restarts. With `/health` as liveness probe, Kubernetes would have restarted
healthy pods in a loop for a dependency problem.

**Problems found:**
- `host.k3d.internal` does not resolve under Colima. The macOS host is `192.168.5.2` from
  the VM; it is wrapped in a selector-less Service + EndpointSlice instead of hard-coding it.
- Through the Service, Ollama answered **403**: it checks the Host header against DNS
  rebinding (accepts IPs, `localhost`, `*.local`, `*.internal`). `ollama:11434` is
  rejected, the FQDN `ollama.llm.svc.cluster.local:11434` is accepted.

**Memory budget** (`kubectl top`, `docker stats`, `memory_pressure`, idle after a few requests):

| Component | Memory |
|---|---|
| ollama-api / rag-service / qdrant pods | 41 / 86 / 42 MiB |
| k3s node total (incl. coredns, metrics-server) | 760 MiB |
| Colima VM used / total | 1.05 / 3.9 GB |
| Ollama on the host (llama3.2:3b + nomic-embed-text) | 2.9 GB |
| macOS free memory | 21% |

About 2.8 GB of the VM is still free for Helm releases, ArgoCD, monitoring and LiteLLM.

**Check:** no key → 401; `/chat` answers through the cluster; RAG ingests a PDF (2 chunks)
and answers with a cited source, all via `kubectl port-forward`.
