#!/usr/bin/env bash
# End-to-end check of the whole platform, as a user would see it:
#   1. a team key from the gateway can chat (and no key cannot)
#   2. a document uploaded to the RAG service is answered with a citation
#   3. that RAG answer was generated THROUGH the gateway (spend on the rag-service key)
#   4. Prometheus has scraped the services (RAG stage timings, gateway up)
#
#   bash 05-platform/scripts/e2e.sh        (after scripts/up.sh; opens its own port-forwards)
#
# Everything it creates (a temporary key, the test document) is removed at the end.
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
GW=http://localhost:24000 RAG=http://localhost:28001 PROM=http://localhost:29090
DOC="e2e_$(openssl rand -hex 12)"
created=false
rag_key=$(kubectl -n llm get secret rag-api-keys -o go-template='{{index .data "RAG_API_KEYS" | base64decode}}' |
    awk -v RS=, -F: '$1 == "demo" && $2 == "operator" && NF == 3 && !found {print $3; found=1}
      END {if (!found) exit 1}')
rag_curl() { printf 'Authorization: Bearer %s\n' "$rag_key" | curl -H @- "$@"; }

pids=()
cleanup() {
  [[ -n "${KEY:-}" ]] && curl -s -X POST "$GW/key/delete" -H "Authorization: Bearer $MASTER" \
    -H 'Content-Type: application/json' -d "{\"keys\":[\"$KEY\"]}" >/dev/null || true
  "$created" && rag_curl -s -X DELETE "$RAG/documents/$DOC" >/dev/null || true
  kill "${pids[@]}" 2>/dev/null || true
}
trap cleanup EXIT
# set -e stops at the first failing command; say where, instead of exiting silently
trap 'echo "ABORTED at line $LINENO: $BASH_COMMAND (port-forward or service down?)" >&2' ERR
forward() {  # forward <namespace> <service> <local:remote>
  kubectl -n "$1" port-forward "svc/$2" "$3" >/dev/null 2>&1 & pids+=($!)
}
forward gateway litellm 24000:4000
forward llm rag-service 28001:8001
forward monitoring kps-prometheus 29090:9090
for url in "$GW/health/liveliness" "$RAG/live" "$PROM/-/ready"; do
  for _ in $(seq 1 30); do curl -sf "$url" >/dev/null && break; sleep 1; done
done

fails=0
ok() { "$@" && echo 0 || echo 1; }   # ok <command...>: prints 0 if it succeeds, 1 if not
check() {  # check <name> <0 = pass> <detail>
  if [[ "$2" == 0 ]]; then echo "PASS  $1  $3"; else echo "FAIL  $1  $3"; fails=$((fails + 1)); fi
}
jq_() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

MASTER=$(kubectl -n gateway get secret litellm-masterkey -o jsonpath='{.data.masterkey}' | base64 -d)
RAGKEY=$(kubectl -n llm get secret rag-service-llm-key -o jsonpath='{.data.LLM_API_KEY}' | base64 -d)
rag_spend() {
  curl -s "$GW/key/info?key=$RAGKEY" -H "Authorization: Bearer $MASTER" | jq_ 'd["info"]["spend"] or 0'
}

echo "== 1. gateway"
code=$(curl -s -o /dev/null -w '%{http_code}' "$GW/v1/models")
check "no key -> 401" "$(ok test "$code" = 401)" "($code)"
KEY=$(curl -s -X POST "$GW/key/generate" -H "Authorization: Bearer $MASTER" -H 'Content-Type: application/json' \
  -d '{"key_alias":"e2e-'"$(date +%s)"'","duration":"10m","rpm_limit":10,"models":["llama3.2-3b"]}' | jq_ 'd["key"]')
reply=$(curl -s "$GW/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2-3b","max_tokens":10,"messages":[{"role":"user","content":"Reply with the word ready."}]}' \
  | jq_ 'd["choices"][0]["message"]["content"].strip()')
check "team key -> chat answer" "$(ok test -n "$reply")" "\"$reply\""

echo "== 2. RAG: upload -> cited answer"
code=$(curl -s -o /dev/null -w '%{http_code}' "$RAG/documents")
check "RAG without key -> 401" "$(ok test "$code" = 401)" "($code)"
[[ "$code" == 401 ]] || exit 1
spend_before=$(rag_spend)
tmp=$(mktemp -d)
cat > "$tmp/$DOC.txt" <<'EOF'
Harbourview Lettings - Pet Policy (fictional test document)

Tenants of Harbourview Lettings may keep at most two cats or one dog per flat.
A pet deposit of 350 pounds is required and is returned within 21 days after the tenancy ends.
Reptiles are not allowed in any Harbourview Lettings property.
EOF
code=$(rag_curl -s -o /dev/null -w '%{http_code}' -F "file=@$tmp/$DOC.txt" -F "doc_id=$DOC" "$RAG/documents")
rm -rf "$tmp"
check "upload -> 201" "$(ok test "$code" = 201)" "($code)"
[[ "$code" == 201 ]] || exit 1
created=true
out=$(rag_curl -s "$RAG/ask" -H 'Content-Type: application/json' \
  -d '{"question":"How much is the pet deposit at Harbourview Lettings?","doc_id":"'"$DOC"'"}')
ans=$(jq_ 'd["answer"]' <<<"$out")
cited=$(jq_ 'any(s["cited"] for s in d["sources"])' <<<"$out")
check "answer has the fact" "$(ok grep -q 350 <<<"$ans")" "\"${ans:0:90}\""
check "answer cites the document" "$(ok test "$cited" = True)" ""

echo "== 3. the RAG answer went through the gateway"
# Spend is written to Postgres in batches, asynchronously: poll up to a minute.
grew() { python3 -c "import sys; sys.exit(0 if $1 > $2 else 1)"; }
for _ in $(seq 1 12); do
  sleep 5; spend_after=$(rag_spend)
  grew "$spend_after" "$spend_before" && break
done
check "rag-service key spend grew" \
  "$(ok grew "$spend_after" "$spend_before")" \
  "(\$$spend_before -> \$$spend_after)"

echo "== 4. metrics in Prometheus"
q() { curl -s "$PROM/api/v1/query" --data-urlencode "query=$1" | jq_ 'len(d["data"]["result"])'; }
seen() {  # seen <PromQL>: has a result within ~1 min (scrape interval 15 s)
  for _ in $(seq 1 12); do [[ $(q "$1") -gt 0 ]] && return 0; sleep 5; done; return 1
}
# max_over_time: still counts if the pod restarted (counter reset) after being scraped
check "RAG stage timings scraped" "$(ok seen 'max_over_time(rag_stage_duration_seconds_count[10m]) > 0')" ""
check "gateway target up" "$(ok seen 'up{namespace="gateway"} == 1')" ""

echo "== $fails failed"
exit $((fails > 0))
