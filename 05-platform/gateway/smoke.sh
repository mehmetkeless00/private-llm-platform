#!/usr/bin/env bash
# End-to-end check of the LiteLLM gateway: auth, a team with a budget, a rate-limited
# virtual key, a budget-exhausted key, and spend tracking.
#
#   kubectl -n gateway port-forward svc/litellm 14000:4000 &
#   bash 05-platform/gateway/smoke.sh
#
# The master key is read from the cluster Secret and never printed. Keys created here
# are deleted at the end; the team stays (it is meant to be reused).
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
GW="${GW:-http://localhost:14000}"
MODEL="${MODEL:-llama3.2-3b}"
MASTER=$(kubectl -n gateway get secret litellm-masterkey -o jsonpath='{.data.masterkey}' | base64 -d)

fails=0
check() {  # check <name> <expected> <actual>
  if [[ "$2" == "$3" ]]; then echo "PASS  $1 ($3)"; else echo "FAIL  $1: expected $2, got $3"; fails=$((fails + 1)); fi
}
# api <key> <method> <path> [json] -> prints the HTTP status, body goes to $BODY_FILE
BODY_FILE=$(mktemp); trap 'rm -f "$BODY_FILE"' EXIT
api() {
  local key=$1 method=$2 path=$3 data=${4:-}
  curl -s -o "$BODY_FILE" -w '%{http_code}' -X "$method" "$GW$path" \
    -H "Content-Type: application/json" ${key:+-H "Authorization: Bearer $key"} \
    ${data:+-d "$data"}
}
json() { python3 -c "import json,sys; d=json.load(open('$BODY_FILE')); print($1)"; }
chat='{"model":"'"$MODEL"'","max_tokens":8,"messages":[{"role":"user","content":"Say OK."}]}'

echo "== gateway $GW"
check "readiness" 200 "$(api "" GET /health/readiness)"
check "no key -> 401" 401 "$(api "" POST /v1/chat/completions "$chat")"
check "wrong key -> 401" 401 "$(api "sk-wrong" POST /v1/chat/completions "$chat")"

# Team = a cost center (e.g. the valuation department) with a monthly budget in USD.
code=$(api "$MASTER" POST /team/new '{"team_id":"valuation","team_alias":"valuation","max_budget":5,"budget_duration":"30d","models":["'"$MODEL"'"]}')
[[ "$code" == 200 ]] && echo "team valuation created" || echo "team valuation exists ($code)"

# Key 1: belongs to the team, 2 requests per minute.
check "create rate-limited key" 200 "$(api "$MASTER" POST /key/generate '{"team_id":"valuation","key_alias":"smoke-rpm-'"$(date +%s)"'","rpm_limit":2,"duration":"1h"}')"
KEY=$(json 'd["key"]')
check "valid key -> 200" 200 "$(api "$KEY" POST /v1/chat/completions "$chat")"
echo "      answer: $(json 'd["choices"][0]["message"]["content"].strip()[:60]')"
check "2nd request in the minute -> 200" 200 "$(api "$KEY" POST /v1/chat/completions "$chat")"
check "3rd request in the minute -> 429" 429 "$(api "$KEY" POST /v1/chat/completions "$chat")"
# A fresh team key (KEY's minute is used up: 429 would come before the model check).
# Authenticated but not allowed to use that model: 403 Forbidden, not 401.
api "$MASTER" POST /key/generate '{"team_id":"valuation","key_alias":"smoke-model-'"$(date +%s)"'","duration":"1h"}' >/dev/null
KEY3=$(json 'd["key"]')
check "model outside the team's list -> 403" 403 "$(api "$KEY3" POST /v1/chat/completions '{"model":"nomic-embed-text","messages":[{"role":"user","content":"x"}]}')"

# Key 2: a budget so small that one request uses it up; the next one must be refused.
check "create tiny-budget key" 200 "$(api "$MASTER" POST /key/generate '{"key_alias":"smoke-budget-'"$(date +%s)"'","max_budget":0.0000001,"duration":"1h","models":["'"$MODEL"'"]}')"
KEY2=$(json 'd["key"]')
check "first request on the budget -> 200" 200 "$(api "$KEY2" POST /v1/chat/completions "$chat")"
sleep 3   # spend is written asynchronously
code=$(api "$KEY2" POST /v1/chat/completions "$chat")
if [[ "$code" != 200 ]] && grep -qi budget "$BODY_FILE"; then echo "PASS  over budget -> refused ($code)"
else echo "FAIL  over budget: got $code $(head -c 200 "$BODY_FILE")"; fails=$((fails + 1)); fi

# Spend is tracked per key (and rolled up per team) in Postgres.
sleep 3
api "$MASTER" GET "/key/info?key=$KEY" >/dev/null
echo "      rate-limited key spend: \$$(json 'format(d["info"]["spend"], ".8f")')"
api "$MASTER" GET "/team/info?team_id=valuation" >/dev/null
echo "      team valuation spend:   \$$(json 'format(d["team_info"]["spend"], ".8f")') of \$$(json 'd["team_info"]["max_budget"]')"

api "$MASTER" POST /key/delete '{"keys":["'"$KEY"'","'"$KEY2"'","'"$KEY3"'"]}' >/dev/null
echo "== $fails failed"
exit $((fails > 0))
