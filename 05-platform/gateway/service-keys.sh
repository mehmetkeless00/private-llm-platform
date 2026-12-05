#!/usr/bin/env bash
# Gateway keys for the platform's own services, stored as Kubernetes Secrets next to them.
# Idempotent: a service whose Secret exists is skipped (delete the Secret to rotate).
#
#   kubectl -n gateway port-forward svc/litellm 14000:4000 &
#   bash 05-platform/gateway/service-keys.sh
#
# Services are clients like any team: own key, own limits, own line in the spend log.
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
GW="${GW:-http://localhost:14000}"
MASTER=$(kubectl -n gateway get secret litellm-masterkey -o jsonpath='{.data.masterkey}' | base64 -d)
post() {
  curl -sf -X POST "$GW$1" -H "Authorization: Bearer $MASTER" \
    -H "Content-Type: application/json" -d "$2"
}

# One team for internal services: a budget as a safety net against a runaway loop.
post /team/new '{"team_id":"platform-services","team_alias":"platform-services","max_budget":20,"budget_duration":"30d"}' \
  >/dev/null && echo "team platform-services created" || echo "team platform-services exists"

# service-key <namespace> <secret> <alias> <rpm> <models json>
service_key() {
  local ns=$1 secret=$2 alias=$3 rpm=$4 models=$5
  if kubectl -n "$ns" get secret "$secret" >/dev/null 2>&1; then
    echo "exists: $ns/$secret"; return
  fi
  local key
  key=$(post /key/generate "{\"team_id\":\"platform-services\",\"key_alias\":\"$alias\",\"rpm_limit\":$rpm,\"models\":$models}" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["key"])')
  kubectl create namespace "$ns" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl -n "$ns" create secret generic "$secret" --from-literal=LLM_API_KEY="$key" >/dev/null
  echo "created: $ns/$secret (key alias $alias, $rpm rpm)"
}

# rag-service: chat + embeddings; uploads embed in batches of 32, so 600 rpm leaves room
service_key llm rag-service-llm-key rag-service 600 '["llama3.2-3b","nomic-embed-text"]'
