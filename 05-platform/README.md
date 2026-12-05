# 05 — Platform

Kubernetes deployment of the whole stack on the laptop: production Docker images, k3d,
Helm, ArgoCD (GitOps), Prometheus/Grafana monitoring, and a LiteLLM gateway with API keys
and rate limiting.

Status: Week 5 in progress — see [`PLAN.md`](../PLAN.md).

## Architecture

```
macOS host (8 GB)
├── Ollama  :11434   llama3.2:3b + nomic-embed-text on the Metal GPU
└── Colima VM (vz, 4 CPU / 4 GB)
    └── k3d cluster "llm" (1 k3s server node, Traefik disabled)
        ├── namespace argocd  Argo CD (minimal) — syncs everything below from git
        └── namespace llm
            ├── ollama-api   Deployment ×2 → Service :8000 (01-ollama-api image)
            ├── rag-service  Deployment  → Service :8001   (03-rag-service image)
            ├── qdrant       StatefulSet → Service :6333   (official chart, 1 Gi PVC)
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
bash 05-platform/scripts/up.sh                 # build, import, secret, helm upgrade --install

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

**Pod hardening** (now in the Helm chart): `runAsNonRoot`, read-only root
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

## Day 2: Helm

`charts/llm-platform/` is an umbrella chart: the two apps from one template, plus the
official Qdrant chart as a dependency. The Day 1 plain manifests were removed (git history).

| Object | From |
|---|---|
| `ollama-api`, `rag-service`: ConfigMap + Deployment + Service | `templates/apps.yaml`, looped over `values.apps` |
| `ollama` Service + EndpointSlice (host Ollama) | `templates/ollama-external.yaml` |
| `qdrant` StatefulSet + 1 Gi PVC + Service | `qdrant/qdrant` chart 1.20.3 (`fullnameOverride: qdrant`) |
| `ollama-api-keys` Secret | **not in Helm/git**: `scripts/up.sh` creates it with a random key |

Design choices:
- **One generic app template.** Adding a third service = a new entry under `apps:` in
  `values.yaml`. Env values may contain templates (`"{{ .Values.ollama.model }}"`), so the
  model name and the Ollama URL are set once.
- **Plain config in a ConfigMap, the key in a Secret.** A ConfigMap change does not restart
  pods by itself; the pod template carries `checksum/config` (sha256 of the ConfigMap), so
  `helm upgrade` with new config rolls the pods. Tested: `RETRIEVAL=dense` → new rag pod →
  `helm rollback llm 1` → back to `hybrid+region`.
- **Secret outside the chart.** A random value generated in a template would change on every
  render (and ArgoCD renders with `helm template`, where `lookup` does not work), so the
  chart only references an existing Secret.
- **Labels:** recommended `app.kubernetes.io/*` labels; the selector uses only
  `name` + `instance`, because a Deployment selector is immutable after the first install.
- **Qdrant pinned to chart 1.20.3 / Qdrant v1.20.3**, same minor as `qdrant-client`.
  `Chart.lock` is committed; the downloaded `charts/*.tgz` is git-ignored
  (`helm dependency build` restores it).

**Persistence check:** ingest a PDF (2 chunks) → `kubectl delete pod qdrant-0` → the
StatefulSet recreates it on the same PVC → `/health` still reports 2 chunks. While Qdrant was
restarting, rag-service readiness went to 503 (`vector store unavailable`) and came back
without a restart.

## Day 3: CI and GitOps

```
git push ──► GitHub Actions (.github/workflows/images.yml)
   │           test: ruff + pytest for both services (matrix, ~20 s)
   │           build: linux/amd64 + linux/arm64 → ghcr.io/<owner>/{ollama-api,rag-service}:<sha>, :main
   │
   └──────► Argo CD (in k3d) polls git every 60 s
               root (app of apps) ── 05-platform/argocd/apps/*.yaml
                  └── llm-platform ── 05-platform/charts/llm-platform → namespace llm
```

**Bootstrap (once):**

```bash
helm repo add argo https://argoproj.github.io/argo-helm
helm upgrade --install argocd argo/argo-cd -n argocd --create-namespace \
  --version 10.20.4 -f 05-platform/argocd/values-argocd.yaml --wait
# private repo: read-only deploy key, private half only in the cluster
ssh-keygen -t ed25519 -N "" -f /tmp/argocd-key
gh repo deploy-key add /tmp/argocd-key.pub -t "argocd-k3d-llm (read-only)"
kubectl -n argocd create secret generic repo-private-llm-platform --from-literal=type=git \
  --from-literal=url=git@github.com:<owner>/private-llm-platform.git \
  --from-file=sshPrivateKey=/tmp/argocd-key --dry-run=client -o yaml \
  | kubectl label --local -f - argocd.argoproj.io/secret-type=repository -o yaml \
  | kubectl apply -f - && rm /tmp/argocd-key*
kubectl apply -f 05-platform/argocd/root.yaml          # the only hand-applied manifest
kubectl -n argocd port-forward svc/argocd-server 8080:80   # UI: admin / initial secret:
kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d
```

**Measured:**
- CI: tests 20-22 s per service, multi-arch build + push 2-3 min (QEMU for arm64).
- Git → cluster: `replicas: 2` pushed → 2 ready pods **142 s** later (60 s polling + jitter
  + repo cache). A webhook would make it seconds, but GitHub cannot reach a laptop cluster.
- Self-heal: `kubectl scale --replicas=1` was reverted to 2 within **2 s**.
- Handover from `helm install` to Argo CD: `helm uninstall` keeps the StatefulSet's PVC;
  Argo CD recreated the StatefulSet and it re-attached the same volume (no data loss).

**Decisions:**
- **Read-only deploy key** for the private repo instead of a personal token: scoped to one
  repo, read-only, revocable in repo settings → Deploy keys.
- The cluster still runs **local images** (`k3d image import`). GHCR packages of a private
  repo are private; pulling them needs a token with `read:packages` in an imagePullSecret
  (owner's decision). The chart is ready: `image.registry=ghcr.io/<owner>`,
  `image.tag=<sha>`, `imagePullSecrets=[{name: ghcr-pull}]`.
- `resourceTrackingMethod: annotation`, so Argo CD does not overwrite the
  `app.kubernetes.io/instance` label used in the selectors.
- Minimal Argo CD: no Dex, notifications, ApplicationSet or HA Redis (~250 MiB total).

**Problems found:**
- Argo CD excludes `EndpointSlice` by default (meant for auto-generated ones), so the
  host-Ollama slice was never applied and ollama-api stayed not-ready. Fix: the chart's
  default exclusion list minus `EndpointSlice` in `values-argocd.yaml`.
- Then the app stayed `OutOfSync`: the API server defaults `protocol: TCP` and `conditions`
  on the slice. Fix: write the defaults explicitly in the template.
- Pod template labels carried the chart version → every chart bump would restart all pods.
  Pod labels now hold only the stable selector labels.
- The first Argo CD install timed out: a pre-install Job waited on a slow `quay.io` pull
  (8 min). Re-running the install after the image was cached worked.
