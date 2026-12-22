# 05 — Platform

Kubernetes deployment of the whole stack on the laptop: production Docker images, k3d,
Helm, ArgoCD (GitOps), Prometheus/Grafana monitoring, and a LiteLLM gateway with API keys
and rate limiting.

Status: done. `scripts/up.sh` brings everything up from zero, `scripts/e2e.sh` checks it end
to end (8/8, Week 6 below). CI: images built and pushed per commit
(`.github/workflows/images.yml`); chart, Argo CD apps and scripts checked by
`.github/workflows/platform.yml` (helm lint, kubeconform on all 26 objects, shellcheck).

## Architecture

```
macOS host (8 GB)
├── Ollama  :11434   llama3.2:3b + nomic-embed-text on the Metal GPU
└── Colima VM (vz, 4 CPU / 4 GB)
    └── k3d cluster "llm" (1 k3s server node, Traefik disabled)
        ├── namespace argocd      Argo CD (minimal) — syncs everything below from git
        ├── namespace monitoring  Prometheus, Grafana, Alertmanager (kube-prometheus-stack)
        ├── namespace gateway     LiteLLM proxy + Postgres (Day 5)
        └── namespace llm
            ├── ollama-api   Deployment ×2 → Service :8000 (01-ollama-api image)
            ├── rag-service  Deployment  → Service :8001   (03-rag-service image)
            ├── qdrant       StatefulSet → Service :6333   (official chart, 1 Gi PVC)
            └── ollama       Service without selector + EndpointSlice → 192.168.5.2:11434
```

The models stay on the host: Docker on macOS has no GPU, so pods call Ollama through the
`ollama` Service. On a GPU cluster the same Service name would front a vLLM Deployment.

## Private RAG release

The chart requires a single RAG writer with a Recreate rollout. Bootstrap creates
`llm/rag-api-keys` with the incoming `RAG_API_KEYS` binding for `demo:operator`.
Keep a dedicated demo identity for the walkthrough and E2E scripts. Production users
need individual bindings. Rotate the Secret and recreate the RAG pod to reload keys.
The outgoing LiteLLM key is separate.

Before rollout, build the reviewed code and promote its image SHA in `values.yaml`.
The existing pinned image predates RAG authorization. Setting the Secret alone
cannot enable protection in that image. The E2E test now checks for 401 before upload.
Re-upload demo documents under the demo identity after migration. See
[private document storage and limits](../03-rag-service/README.md#private-documents).

## Setup

```bash
export PATH=/opt/homebrew/bin:$PATH            # brew tools are not on Claude's shell PATH
brew install colima docker k3d kubectl helm gh # once
bash 05-platform/scripts/up.sh                 # from zero to everything Synced/Healthy
bash 05-platform/scripts/e2e.sh                # end-to-end check, including RAG auth
bash 05-platform/scripts/demo.sh               # screenshot-ready output per demo screen (DEMO.md)
```

`scripts/up.sh` is idempotent (re-run it to repair a half-up cluster):

1. starts Colima (`vz`, 4 CPU / 5 GB) and creates the k3d cluster `llm` if missing;
2. builds the two app images **for the tag pinned in `values.yaml`** (`git archive <sha>:<dir>`
   as build context, so the image matches what Argo CD will deploy, not the current HEAD)
   and imports them into k3d;
3. creates the Secrets that are not in git (`scripts/bootstrap-secrets.sh`);
4. installs Argo CD and, once per cluster, a read-only deploy key for this private repo;
5. applies `argocd/root.yaml` and waits until every Application is Synced + Healthy;
   as soon as the gateway is up it creates rag-service's gateway key
   (`gateway/service-keys.sh`), which rag-service needs to start.

It never runs `helm install` for the apps: since Day 3 Argo CD owns them, and a manual
release would fight with it. To change what runs, change git and push.

```bash
kubectl -n llm port-forward svc/ollama-api 18000:8000 &
KEY=$(kubectl -n llm get secret ollama-api-keys -o jsonpath='{.data.API_KEYS}' | base64 -d)
curl -s localhost:18000/chat -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{"message":"What is a security deposit?"}'

# stop everything (frees ~1 GB RAM): k3d cluster stop llm && colima stop
# watch the Mac disk too (see the Day 4 incident): df -h ~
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

**Bootstrap (once; now automated by `scripts/up.sh`, steps 4-5):**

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

## Day 4: Monitoring

`argocd/apps/monitoring.yaml` installs kube-prometheus-stack 94.5.0 through Argo CD
(sync wave -1, so its CRDs exist before the app chart needs them). Trimmed for k3s and 8 GB:
no etcd / scheduler / controller-manager / kube-proxy scraping (k3s does not expose them),
one Alertmanager, Prometheus retention 2 days / 1 GB. Grafana's admin password is a random
Secret from `scripts/bootstrap-secrets.sh`.

The app chart adds (`templates/monitoring.yaml`):

- **RAG quality and recovery** is an additional ten-panel dashboard. It shows
  grounding status, invalid tags, unsupported and conflicting claims, grounding
  and retrieval p95, failed uploads, PVC utilization and optional recovery events.
  The generation timer includes validation. These are heuristic counters. Human
  accuracy is measured separately. No per-owner or per-document labels are used.
- **Storage** uses kubelet volume statistics for Qdrant and the gateway database.
  `PlatformStorageHigh` fires above 80% for 10 minutes. The recording rule remains
  available with alerts muted. Local-path drivers may omit the series or report
  the underlying filesystem. The missing-series alert fires after 30 minutes.
  Check allocation and physical free space before acting.
- **Operations** alerts on repeated upload 5xx responses and on recovery failures
  recorded within the past hour. See [collector setup](RECOVERY.md#metrics).
  Dashboard and alert templates are shipped as source. The historical deployment
  image tag predates the new service metrics.

- **ServiceMonitors** for ollama-api (2 pods) and rag-service: all targets `up`.
- **rag-service `/metrics`** (new): HTTP metrics + `rag_stage_duration_seconds{stage}`,
  which splits `/ask` into retrieval (embed + search) and generation (LLM).
- **Grafana dashboard** "LLM platform" (16 panels including the gateway section) as a ConfigMap, loaded by the Grafana
  sidecar: RPS, 5xx ratio, latency p50/p95 per route, TTFT p50/p95, decode tokens/s and
  total generated tokens/s, in-flight generations, upstream errors, RAG stage latency, pod
  memory/CPU. Generated from Python (`files/dashboards/llm-platform.json`).
- **Alerts** (PrometheusRule): `TimeToFirstTokenHigh` (TTFT p95 > 5 s for 3 min),
  `HighErrorRatio` (> 5% 5xx), `LLMServiceUnavailable` (no ready pod for 2 min, i.e. the
  backend is gone, because readiness checks Ollama / Qdrant).

```bash
kubectl -n monitoring port-forward svc/kps-grafana 13000:80      # http://localhost:13000
kubectl -n monitoring get secret grafana-admin -o jsonpath='{.data.admin-password}' | base64 -d
```

### Under load

Week 1's load test against the cluster (`kubectl port-forward` → ollama-api → Ollama):

| Concurrency | TTFT p50 / p95 | Latency p50 | Decode tok/s per request | Total tok/s |
|---|---|---|---|---|
| 1 | 0.16 / 0.23 s | 2.7 s | 24.0 | 22.7 |
| 2 | 2.6 / 2.8 s | 5.2 s | 24.9 | 24.6 |
| 4 | 7.8 / 8.9 s | 10.4 s | 23.8 | 23.2 |
| 4, sustained 6 min (140 requests) | 7.8 / 8.7 s | 10.3 s | 25.3 | 24.4 |

![metrics under load](results/load-c4.png)

- Ollama runs one generation at a time here: total throughput stays at ~24 tokens/s and
  extra users only wait longer (TTFT grows linearly with the queue). That is exactly what
  the TTFT alert is for; the fix is a batching server (vLLM, Week 2: 323 tok/s at 8 users on
  a T4) or a rate limit at the gateway (Day 5).
- The path through Kubernetes adds nothing visible next to model time (TTFT 0.16 s at c=1).
- **Alert check:** sustained load → `TimeToFirstTokenHigh` pending at 17:49, **firing at
  17:51** (after `for: 3m`), visible in Alertmanager with "p95 = 9.75s. Requests are
  queueing...".
- The TTFT lines in the plot look flat at high load because histogram_quantile can only
  interpolate inside a bucket (buckets 5 s and 10 s); fine for alerting, coarse for detail.

### Memory with everything running

| Namespace | Pods | Memory |
|---|---|---|
| monitoring | Grafana (3 containers) 511, Prometheus 386, operator, KSM, node-exporter, Alertmanager | 1,042 MiB |
| argocd | controller 236, repo-server, server, redis | 346 MiB |
| llm | rag-service 93, qdrant 83, ollama-api 2 × ~50 | 277 MiB |
| kube-system | coredns, metrics-server, local-path | 108 MiB |
| **Total pods** | | **1,773 MiB** |

k3s node 2.9 GB; Colima VM 2.8 / 3.9 GB used; macOS 22% free with Ollama loaded.
Loki (optional) was skipped: memory would fit, **disk does not** (see below).

### Incident: the Mac disk ran full

During the first sustained load test the Kubernetes API died (`Unable to connect: EOF`),
138 of 140 requests failed, and `colima ssh` returned `Input/output error`. Cause: the Mac
had **2.1 GB free (99%)**; Colima's sparse VM disk had grown to 7.5 GB with the Argo CD and
monitoring images (Grafana alone is 458 MB) and could not grow further.

Recovery: `colima stop --force`; deleted re-creatable caches (pip, Homebrew) and dry-run
files; restarted; removed old image tags in Docker and in the k3d node
(`crictl rmi --prune`); `fstrim` returned the freed blocks to macOS (VM disk 7.5 → 6.3 GB,
Mac free 2.1 → 4.4 GB). All pods restarted by themselves, Qdrant data intact (PVC), the
second load test ran clean.

Lessons: watch the host disk, not only RAM (`df -h ~`); a sparse VM disk does not shrink on
its own, deleted images need `fstrim`; tag images by commit and prune old tags.

## Day 5: LiteLLM gateway

```
client ── Bearer sk-<virtual key> ──► LiteLLM :4000 (namespace gateway)
                                        │  auth, team / key limits, budgets, spend log
                                        │  Postgres: keys, teams, spend
                                        ├──► ollama.llm.svc.cluster.local:11434  (llama3.2-3b, nomic-embed-text)
                                        └──► vLLM on a GPU day (real-estate-ft, commented route)
```

One OpenAI-compatible entry point for every model backend. Clients get **virtual keys**
(`sk-...`) instead of backend credentials; each key or team can have an allowed model list,
RPM/TPM limits and a USD budget, and every request is logged with its cost.

**Files:**

| File | What it is |
|---|---|
| `argocd/apps/litellm-db.yaml` | Application (wave 0) for `gateway/db/postgres.yaml` |
| `gateway/db/postgres.yaml` | Postgres 17.7-alpine StatefulSet, 1 Gi PVC, non-root (UID 70) |
| `argocd/apps/litellm.yaml` | Application (wave 1): official `litellm-helm` chart 1.110.4 + our values |
| `scripts/bootstrap-secrets.sh` | + `gateway/litellm-masterkey`, `gateway/litellm-postgres` (random) |
| `gateway/smoke.sh` | the Day 5 checks, see below |

**Decisions:**
- **Our own Postgres, not the chart's bundled one.** The chart's subchart uses
  `bitnamilegacy/*` images, which no longer get security updates. The official
  `postgres` image is maintained and smaller. Major version pinned (17): a new major cannot
  read the old data directory.
- **The `litellm-non_root` image** (UID 65534, checked in the image config in the
  registry), with `allowPrivilegeEscalation: false` and all capabilities dropped.
- **Internal prices for a free model.** Ollama costs nothing per call, so spend and budgets
  would stay at 0. The routes carry an internal "chargeback" price (0.20 / 0.60 USD per 1M
  input / output tokens), which is how a platform team bills departments for shared GPUs.
- **No phone-home:** telemetry off and the bundled model cost map instead of downloading it
  at start — a private platform should not need the internet to boot.
- Admin UI off: keys and teams are managed through the API (scriptable, reviewable).
- The FQDN `ollama.llm.svc.cluster.local` for the backend (Ollama 403s other Host headers,
  Day 1).
- Teams and keys are **data in Postgres**, created through the API, not manifests in git:
  a key is a credential.

**Checks** (`gateway/smoke.sh`, after `kubectl -n gateway port-forward svc/litellm 14000:4000`),
run against the live gateway:

| Check | Result |
|---|---|
| readiness | 200 |
| no key / wrong key | **401** / **401** |
| team key with `rpm_limit: 2`: 3 requests in a minute | 200, 200, **429** |
| team key, model outside the team's list (`nomic-embed-text`) | **403** (authenticated, not allowed; 401 is for "who are you?") |
| key with a 0.0000001 USD budget: 2 requests | 200, then **422** "budget exceeded" |
| spend in Postgres | rate-limited key $0.0000208, team `valuation` $0.000041 of $5 |

Also checked: Argo CD does not run the chart's Helm test Pods; `/metrics` serves
`litellm_*` series (per-deployment latency, per-key rate-limit and budget usage, spend).

**Grafana:** four gateway panels at the bottom of the "LLM platform" dashboard, from
`litellm_*` series: requests/s by team and status code (401/403/429 visible per team),
end-to-end latency p95 by model, spend per hour by team, and remaining team budget.

### What deploying it took

The manifests were validated offline (`helm template`, `kubectl apply --dry-run`), and
still four things only showed up live:

1. **Network.** Image pulls stalled at ~20 KB/s, then failed with `lookup ghcr.io: no such
   host`: Cloudflare WARP on the Mac had broken DNS after a network change. With WARP off,
   pulls through kubelet still hit TLS handshake timeouts, so the images were pulled with
   `docker pull` (retries per layer) and loaded into the node. `k3d image import` reported
   success but loaded nothing (multi-platform index from Docker's containerd store); what
   worked: `docker save IMAGE | docker exec -i k3d-llm-server-0 ctr -n k8s.io images import -`.
2. **The migration Job was OOMKilled on every attempt.** The default entrypoint migrates and
   then runs `prisma generate` (Node) while the Python process (~600 MB) is still resident:
   over 768 Mi. `generate` is optional (the client is baked into the image; upstream only
   logs its failure), so `migrationJob.command` now runs just the migration step. Argo CD's
   stuck operation had to be terminated (`status.operationState.phase: Terminating`) before
   a new sync picked up the fixed Job.
3. **`/metrics` returned 401** to Prometheus: auth is on by default for metrics in this
   version. Set `require_auth_for_metrics_endpoint: false`; the Service is
   cluster-internal (production: a NetworkPolicy allowing only `monitoring`, or a scrape key;
   since Week 6 the NetworkPolicy is there, see "Network policies" below).
4. **Memory: the cluster outgrew the 4 GB VM.** The proxy runs at ~625 MB RSS. With
   everything else (k3s itself ~1 GB, Prometheus 410 MB, Argo CD 340 MB, Grafana 200 MB) the
   VM hit **global OOM** (`dmesg`: `global_oom`, victim `litellm`), not the pod's 1 Gi
   limit. Colima now gets **5 GB**.

**The 8 GB laptop is at its limit.** VM 5 GB + Ollama with llama3.2:3b loaded (2.4 GB) +
macOS does not fit in 8 GB: macOS swapped up to 6-7 GB, the VM became slow enough that the
node went NotReady for a moment, and Kubernetes started taint-based evictions (LiteLLM and
Postgres were recreated). Swap files also ate the Mac disk again: it went to 100%, Colima's
data disk got write errors and was remounted read-only (fixed with `e2fsck` and a VM
restart, no data lost). Working rules on this machine: nothing else in Docker while the
platform runs, Ollama unloads the model after 5 idle minutes (default `keep_alive`), and
`df -h ~` above 5 GB free. A real deployment would put the gateway, the cluster and the
model on separate machines; the gateway itself needs ~0.7 GB, not a GPU.

## Week 6: end to end, RAG through the gateway

rag-service no longer calls Ollama directly: `LLM_API: openai` points it at the gateway
(`http://litellm.gateway.svc.cluster.local:4000`) with model names from the gateway's
`model_list` (`llama3.2-3b`, `nomic-embed-text`) and its own virtual key, Secret
`llm/rag-service-llm-key`. `gateway/service-keys.sh` creates that key in team
`platform-services` (600 RPM: uploads embed in batches; team budget 20 USD / 30 days as a
safety net against a runaway loop). So the platform's own service is a client like any
team: limited, budgeted, and visible in the spend log. Swapping Ollama for vLLM is now one
route in `argocd/apps/litellm.yaml`, not a change in every service.

`scripts/e2e.sh` checks the whole path as a user sees it (raw output:
[`results/e2e-2026-12-05.txt`](results/e2e-2026-12-05.txt)):

| Step | Check | Result |
|---|---|---|
| gateway | no key / temporary team key chats | 401 / "ready" |
| RAG | upload a test document → ask | 201 → "The pet deposit at Harbourview Lettings is 350 pounds. [1]", cited |
| through the gateway | spend on the rag-service key grew | $1.28e-06 → $2.92e-06 |
| metrics | `rag_stage_duration_seconds_count` and `up{namespace="gateway"} == 1` in Prometheus | present |

8/8 passed on the second run. The first run's `/ask` got a 502: while Ollama loaded both
models, macOS swapped hard and the whole VM stalled (every readiness probe in the cluster
timed out at once), so the gateway call timed out. After the passing run the same stall
happened again and liveness probes restarted several pods; free disk fell below 1 GB
(swap files) until the models were unloaded. The software path works; this laptop cannot
run the platform and the model side by side with anything else open. That is the
strongest argument in this repo for putting the model server on its own machine.

**Fresh-cluster test (2026-12-06,
[`results/e2e-2026-12-06-fresh.txt`](results/e2e-2026-12-06-fresh.txt)):** `k3d cluster
delete`, then `up.sh` on a phone hotspot, then `e2e.sh`: **8/8**. Two lessons:

- On a weak network the kubelet's parallel pulls hit TLS handshake timeouts and the first
  pull of ~2-3 GB took over an hour. Nothing broke: pods waited in `ImagePullBackOff`,
  kubelet kept retrying, and re-running `up.sh` finished the job.
- It found a real ordering bug: `llm-platform` and `litellm` need the ServiceMonitor /
  PrometheusRule CRDs from `monitoring`. Their 5 sync retries (~10 min) ran out before
  monitoring was installed, and Argo CD does not retry again until the next commit. Now
  `retry.limit: -1` (backoff capped at 5 min) in both Applications.
- The first `/ask` was again lost to a swap stall (rag-service restarted by its liveness
  probe mid-request); with the models loaded into Ollama beforehand the run passed.

## Secrets

| Secret | Namespace | Created by | Used by |
|---|---|---|---|
| `ollama-api-keys` | llm | `scripts/bootstrap-secrets.sh` (random) | ollama-api (`API_KEYS`) |
| `grafana-admin` | monitoring | `scripts/bootstrap-secrets.sh` (random) | Grafana admin login |
| `litellm-masterkey` | gateway | `scripts/bootstrap-secrets.sh` (random `sk-...`) | LiteLLM admin API |
| `litellm-postgres` | gateway | `scripts/bootstrap-secrets.sh` (random) | Postgres + LiteLLM |
| `rag-api-keys` | llm | `scripts/bootstrap-secrets.sh` | RAG caller identities |
| `rag-service-llm-key` | llm | `gateway/service-keys.sh` (a LiteLLM virtual key) | rag-service → gateway |
| `repo-private-llm-platform` | argocd | `scripts/up.sh` (read-only deploy key) | Argo CD → GitHub |

**Now:** plain Kubernetes Secrets, created once per cluster by scripts, never in git. Git
only holds references (`existingSecret`, `secretKeyRef`), so each Secret has one owner (the
script) and Argo CD never sees or prunes a value. Good enough for one laptop cluster; the
weak points are that values live only in that cluster (a new cluster means new values) and
nothing audits or rotates them.

**Next step for a real company** (not built here):
- **External Secrets Operator** + a vault (HashiCorp Vault, AWS/GCP Secret Manager): git
  holds an `ExternalSecret` saying *which* entry to fetch; the operator writes the
  Kubernetes Secret and refreshes it. Rotation and audit happen in the vault. The natural
  fit when the company already has a vault.
- **Sealed Secrets** or **SOPS**: the value goes into git *encrypted* with a key only the
  cluster (or KMS) can decrypt. Simple and fully GitOps, but rotation means re-encrypting
  and committing.
- Either way: encryption at rest for etcd, RBAC so only the owning namespace's service
  accounts can read a Secret, and short-lived keys (the gateway's `duration`) for people.

## Network policies (Week 6 security review)

A security review found that inside the cluster nothing was enforced by the network. From
a throwaway pod in `default`, with no key, all of these answered:

| Target | Before | After |
|---|---|---|
| Ollama directly (`ollama.llm:11434`), **around the gateway** | 200 | blocked |
| rag-service `/documents` (upload, delete, `/ask` on the service's gateway budget) | 200 | blocked |
| Qdrant (no auth at all) | 200 | blocked |
| LiteLLM `/metrics` (spend, key aliases, team names, no auth) | 200 | blocked |
| the internet | 200 | 200 |

The first row mattered most: keys, rate limits, budgets and the spend log only held for
clients that chose to use the gateway. Now they are enforced:

- `charts/llm-platform/templates/networkpolicy.yaml` (namespace `llm`): default deny; Prometheus
  may scrape the apps; rag-service may call only Qdrant and LiteLLM; only rag-service may
  call Qdrant; ollama-api (own API keys) may call the model host.
- `gateway/db/networkpolicy.yaml` (namespace `gateway`): default deny; LiteLLM is reachable
  from rag-service, Prometheus, and namespaces labelled `llm-platform/gateway-client=true`
  (a team opts in, and still needs a key); only LiteLLM may call the model host; Postgres
  only from its own namespace.
- The model host is **outside** the cluster (Ollama on the Mac), so it cannot have an
  ingress policy. The only control point is each pod's egress: namespaces in
  `networkPolicy.modelHost.blockIn` get "anywhere except the model host"
  (`ipBlock.except`). A new namespace needs an entry; a policy engine (Kyverno generate
  rules) would add it automatically. With vLLM inside the cluster this becomes one ingress
  policy on the model server.

Verified: the probe above, Prometheus targets still `up`, `e2e.sh` 8/8 with the policies on.
Learned: k3s's kube-router adds a new pod to its rule sets a few seconds after the pod
starts; a probe that ran immediately still reached Ollama. Policies are not a guarantee
for a pod's first seconds.

Not changed, on purpose: `port-forward` still works (it enters the pod's own network
namespace), so the demo and the scripts are unaffected. Kubelet probes come from the node,
which kube-router allows.

**Dependencies:** CI now runs `pip-audit` on both lock files (no known vulnerabilities on
2026-12-06), Dependabot alerts are on, and `.github/dependabot.yml` opens weekly update PRs
for Actions, the Docker base images and the Python packages.

**Rule-based scanners, a second opinion next to AI review** (`.github/workflows/security.yml`,
and an image scan in `images.yml`):

| Tool | Checks | Result (2026-12-06) |
|---|---|---|
| gitleaks | secrets in the whole git history | 90 commits, no leaks |
| trivy image | OS (Debian) + Python packages in both images | 54 HIGH, 0 CRITICAL; 7 had a fix (OpenSSL, zstd) that even the newest `python:3.12-slim` lacked → `apt-get upgrade` in the Dockerfiles → 47 HIGH, none fixable yet |
| trivy config | the rendered chart + gateway manifests | our apps clean; Qdrant chart ran a root init container (`updateVolumeFsOwnership`, not needed on local-path) and had no pod seccomp; Postgres had a writable root filesystem → all fixed |

CI fails on what can be acted on: an image fails only for HIGH/CRITICAL with a fix
available (`--ignore-unfixed`); the 47 open ones are mostly util-linux / systemd tools
(`mount`, `login`, `systemd-homed`) that a non-root, read-only, all-capabilities-dropped
container cannot use.

See the [backup and recovery runbook](RECOVERY.md) for offline operator workflows.
