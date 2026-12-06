#!/usr/bin/env bash
# Gateway keys for the platform's own services, stored as Kubernetes Secrets next to them.
# Idempotent: a service whose Secret exists is skipped. Delete the Secret to rotate: the old
# key with the same alias is revoked and a new one is issued.
#
#   kubectl -n gateway port-forward svc/litellm 14000:4000 &
#   bash 05-platform/gateway/service-keys.sh
#
# Services are clients like any team: own key, own limits, own line in the spend log.
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
GW="${GW:-http://localhost:14000}"
MASTER=$(kubectl -n gateway get secret litellm-masterkey -o jsonpath='{.data.masterkey}' | base64 -d)
post() {  # fails on HTTP errors but still prints the gateway's error message
  curl -sS --fail-with-body -X POST "$GW$1" -H "Authorization: Bearer $MASTER" \
    -H "Content-Type: application/json" -d "$2"
}

# One team for internal services: a budget as a safety net against a runaway loop.
post /team/new '{"team_id":"platform-services","team_alias":"platform-services","max_budget":20,"budget_duration":"30d"}' \
  >/dev/null 2>&1 && echo "team platform-services created" || echo "team platform-services exists"

# service-key <namespace> <secret> <alias> <rpm> <models json>
service_key() {
  local ns=$1 secret=$2 alias=$3 rpm=$4 models=$5
  if kubectl -n "$ns" get secret "$secret" >/dev/null 2>&1; then
    echo "exists: $ns/$secret"; return
  fi
  # Rotation: the Secret is gone but the old key may still be in Postgres. Key aliases are
  # unique, so revoke it first (a no-op on a fresh cluster).
  post /key/delete "{\"key_aliases\":[\"$alias\"]}" >/dev/null 2>&1 && echo "revoked old key $alias" || true
  local key
  key=$(post /key/generate "{\"team_id\":\"platform-services\",\"key_alias\":\"$alias\",\"rpm_limit\":$rpm,\"models\":$models}" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["key"]) if "key" in d else sys.exit("key/generate failed: " + json.dumps(d)[:300])')
  kubectl create namespace "$ns" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  kubectl -n "$ns" create secret generic "$secret" --from-literal=LLM_API_KEY="$key" >/dev/null
  echo "created: $ns/$secret (key alias $alias, $rpm rpm)"
  # Env vars from a Secret are read at container start: running pods keep the revoked key.
  # Deleting them (not `rollout restart`, which Argo CD's self-heal would see as drift)
  # lets the Deployment start new ones with the new key.
  kubectl -n "$ns" delete pod -l "app.kubernetes.io/name=$alias" --wait=false >/dev/null 2>&1 || true
}

# rag-service: chat + embeddings; uploads embed in batches of 32, so 600 rpm leaves room
service_key llm rag-service-llm-key rag-service 600 '["llama3.2-3b","nomic-embed-text"]'
