#!/usr/bin/env bash
# Week 5 Day 1: build both images, load them into k3d (no registry), create the API-key
# Secret, apply the plain manifests and wait until everything is ready.
#   bash 05-platform/scripts/day1-up.sh
# Needs: Colima running, k3d cluster "llm" (see 05-platform/README.md), Ollama on the host.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH=/opt/homebrew/bin:$PATH
CLUSTER="${CLUSTER:-llm}"
TAG="${TAG:-dev}"

docker build -q -t "ollama-api:$TAG" 01-ollama-api
docker build -q -t "rag-service:$TAG" 03-rag-service
# k3s runs its own containerd: images built in Docker must be copied into the node
k3d image import -c "$CLUSTER" "ollama-api:$TAG" "rag-service:$TAG"

kubectl apply -f 05-platform/manifests/00-namespace.yaml
if ! kubectl -n llm get secret ollama-api-keys >/dev/null 2>&1; then
  # random key, generated here and stored only in the cluster
  kubectl -n llm create secret generic ollama-api-keys \
    --from-literal=API_KEYS="key-$(openssl rand -hex 16)"
fi
kubectl apply -f 05-platform/manifests/
for d in qdrant ollama-api rag-service; do
  kubectl -n llm rollout status deploy/$d --timeout=180s
done
kubectl -n llm get pods -o wide
echo "API key: kubectl -n llm get secret ollama-api-keys -o jsonpath='{.data.API_KEYS}' | base64 -d"
