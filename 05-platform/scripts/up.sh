#!/usr/bin/env bash
# Bring the whole platform up from zero (or repair a half-up one). Safe to re-run: every
# step checks first and skips what already exists.
#
#   bash 05-platform/scripts/up.sh
#
#   1. Colima VM + k3d cluster "llm"
#   2. app images for the tag pinned in the chart's values.yaml, imported into k3d
#   3. Secrets that must not be in git (bootstrap-secrets.sh)
#   4. Argo CD + the read-only deploy key for this private repo
#   5. the root Application; from here on Argo CD deploys everything from git
#      (+ the rag-service gateway key, once the gateway is up: gateway/service-keys.sh)
#
# Since Day 3 Argo CD owns the releases: this script never runs `helm install` for the
# apps. To change what runs, change git and push.
# Needs: brew tools (colima, k3d, kubectl, helm, gh), Ollama running on the host.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/opt/homebrew/bin:$PATH
CLUSTER=llm
REPO_URL=$(sed -n 's/^ *repoURL: *//p' 05-platform/argocd/root.yaml | head -1)
step() { printf '\n== %s\n' "$*"; }

step "1/5 VM and cluster"
# 5 GB: the LiteLLM proxy (~625 MB) does not fit next to the rest in 4 GB (05 README, Day 5)
colima status >/dev/null 2>&1 || colima start --cpu 4 --memory 5 --vm-type vz
if ! k3d cluster list "$CLUSTER" >/dev/null 2>&1; then
  k3d cluster create "$CLUSTER" --servers 1 --agents 0 \
    --k3s-arg "--disable=traefik@server:0" --api-port 127.0.0.1:6550 --wait
fi
k3d cluster start "$CLUSTER" >/dev/null 2>&1 || true   # no-op if it is running

step "2/5 app images"
# Argo CD deploys the tag written in values.yaml, not the current HEAD. Build exactly that
# commit: `git archive <sha>:<dir>` streams the folder as it was then as the build context.
TAG=$(sed -n 's/^  tag: *"\{0,1\}\([0-9a-f]\{7,\}\)"\{0,1\}.*/\1/p' \
  05-platform/charts/llm-platform/values.yaml | head -1)
[[ -n "$TAG" ]] || { echo "image.tag not found in values.yaml" >&2; exit 1; }
for app in ollama-api:01-ollama-api rag-service:03-rag-service; do
  name=${app%%:*} dir=${app#*:}
  if docker image inspect "$name:$TAG" >/dev/null 2>&1; then
    echo "have $name:$TAG"
  else
    git archive "$TAG:$dir" | docker build -q -t "$name:$TAG" -
  fi
done
# k3s runs its own containerd: copy the images into the node. Not `k3d image import`:
# with Docker's containerd image store it reported success and imported nothing (Day 5).
for name in ollama-api rag-service; do
  docker save "$name:$TAG" | docker exec -i "k3d-$CLUSTER-server-0" ctr -n k8s.io images import - >/dev/null
done

step "3/5 secrets"
bash 05-platform/scripts/bootstrap-secrets.sh

step "4/5 Argo CD"
helm repo add argo https://argoproj.github.io/argo-helm >/dev/null 2>&1 || true
helm upgrade --install argocd argo/argo-cd -n argocd --create-namespace \
  --version 10.20.4 -f 05-platform/argocd/values-argocd.yaml --wait --timeout 15m
if kubectl -n argocd get secret repo-private-llm-platform >/dev/null 2>&1; then
  echo "exists: argocd/repo-private-llm-platform"
else
  # Read-only deploy key: the private half goes only into the cluster, the public half to
  # GitHub (repo Settings -> Deploy keys). Old keys of deleted clusters can be removed there.
  tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
  ssh-keygen -q -t ed25519 -N "" -C "argocd-k3d-$CLUSTER" -f "$tmp/key"
  gh repo deploy-key add "$tmp/key.pub" -t "argocd-k3d-$CLUSTER $(date +%F) (read-only)"
  kubectl -n argocd create secret generic repo-private-llm-platform \
    --from-literal=type=git --from-literal=url="$REPO_URL" \
    --from-file=sshPrivateKey="$tmp/key" --dry-run=client -o yaml \
    | kubectl label --local -f - argocd.argoproj.io/secret-type=repository -o yaml \
    | kubectl apply -f -
fi

step "5/5 root Application (app of apps)"
kubectl apply -f 05-platform/argocd/root.yaml
echo "waiting for all Applications to be Synced + Healthy (first run pulls images: minutes)"
for _ in $(seq 1 90); do
  status=$(kubectl -n argocd get applications.argoproj.io \
    -o jsonpath='{range .items[*]}{.metadata.name}={.status.sync.status}/{.status.health.status} {end}')
  printf '\r%-110s' "$status"
  # rag-service needs a gateway key, and only the running gateway can issue one. Until the
  # Secret exists its pod waits in CreateContainerConfigError; kubelet retries on its own.
  if [[ "$status" == *"litellm=Synced/Healthy"* ]] &&
     ! kubectl -n llm get secret rag-service-llm-key >/dev/null 2>&1; then
    printf '\n'
    kubectl -n gateway port-forward svc/litellm 14000:4000 >/dev/null 2>&1 & pf=$!
    for _ in $(seq 1 20); do curl -sf localhost:14000/health/liveliness >/dev/null && break; sleep 1; done
    bash 05-platform/gateway/service-keys.sh || true   # retried on the next loop if it failed
    kill "$pf" 2>/dev/null; wait "$pf" 2>/dev/null || true   # wait: no "Terminated" job message
  fi
  if [[ -n "$status" ]] && ! grep -qvE '=Synced/Healthy$' <<<"$(tr ' ' '\n' <<<"${status% }")" &&
     kubectl -n llm get secret rag-service-llm-key >/dev/null 2>&1; then
    printf '\n\nall Applications Synced/Healthy\n'
    kubectl get pods -A --field-selector=status.phase!=Succeeded | grep -v kube-system
    exit 0
  fi
  sleep 10
done
printf '\n\nnot all Applications healthy after 15 min: kubectl -n argocd get applications\n' >&2
exit 1
