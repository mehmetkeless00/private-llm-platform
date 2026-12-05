#!/usr/bin/env bash
# Build both app images, load them into k3d, make sure the API-key Secret exists and
# install / upgrade the Helm release.
#   bash 05-platform/scripts/up.sh
# Needs: Colima running, k3d cluster "llm" (see 05-platform/README.md), Ollama on the host.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/opt/homebrew/bin:$PATH
CLUSTER="${CLUSTER:-llm}"
NS="${NS:-llm}"
TAG="${TAG:-$(git rev-parse --short HEAD)}"   # same tag as the CI image of this commit

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  docker build -q -t "ollama-api:$TAG" 01-ollama-api
  docker build -q -t "rag-service:$TAG" 03-rag-service
  # k3s runs its own containerd: images built in Docker are copied into the node
  k3d image import -c "$CLUSTER" "ollama-api:$TAG" "rag-service:$TAG"
fi

kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -
if ! kubectl -n "$NS" get secret ollama-api-keys >/dev/null 2>&1; then
  # random key, generated here and stored only in the cluster (never in git)
  kubectl -n "$NS" create secret generic ollama-api-keys \
    --from-literal=API_KEYS="key-$(openssl rand -hex 16)"
fi

CHART=05-platform/charts/llm-platform
helm dependency build "$CHART" >/dev/null
helm upgrade --install llm "$CHART" -n "$NS" --set image.tag="$TAG" --wait --timeout 5m
kubectl -n "$NS" get pods,pvc
