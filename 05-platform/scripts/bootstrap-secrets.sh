#!/usr/bin/env bash
# Secrets that must never be in git, created once per cluster with random values.
# Idempotent: existing Secrets are left alone.
#   bash 05-platform/scripts/bootstrap-secrets.sh
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH

ensure() {  # ensure <namespace> <name> <key=value>...
  local ns=$1 name=$2; shift 2
  kubectl create namespace "$ns" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  if kubectl -n "$ns" get secret "$name" >/dev/null 2>&1; then
    echo "exists: $ns/$name"
  else
    local args=() kv
    for kv in "$@"; do args+=("--from-literal=$kv"); done   # an array: values stay one word each
    kubectl -n "$ns" create secret generic "$name" "${args[@]}" >/dev/null
    echo "created: $ns/$name"
  fi
}

ensure llm ollama-api-keys "API_KEYS=key-$(openssl rand -hex 16)"
# Incoming RAG identity, separate from the outbound LiteLLM service key.
if ! kubectl -n llm get secret rag-api-keys >/dev/null 2>&1; then
  printf 'demo:operator:%s' "$(openssl rand -hex 32)" |
    kubectl -n llm create secret generic rag-api-keys --from-file=RAG_API_KEYS=/dev/stdin >/dev/null
fi
ensure monitoring grafana-admin admin-user=admin "admin-password=$(openssl rand -hex 16)"
# LiteLLM gateway (Day 5): admin ("master") key and the Postgres user it stores keys with.
# LiteLLM expects keys to start with "sk-".
ensure gateway litellm-masterkey "masterkey=sk-$(openssl rand -hex 24)"
ensure gateway litellm-postgres username=litellm "password=$(openssl rand -hex 24)"
