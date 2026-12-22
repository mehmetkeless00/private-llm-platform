#!/usr/bin/env bash
# Clean, screenshot-ready terminal output for the demo walkthrough (DEMO.md).
#
#   bash 05-platform/scripts/demo.sh warm        load both models into Ollama first
#   bash 05-platform/scripts/demo.sh rag         a cited RAG answer (NSW rent increase)
#   bash 05-platform/scripts/demo.sh finetune    listing 5197727408: base vs 5-shot vs QLoRA
#   bash 05-platform/scripts/demo.sh gateway     401 -> 200 -> 429 -> 403 -> budget (smoke.sh)
#   bash 05-platform/scripts/demo.sh load        4 users for ~3 min: watch Grafana meanwhile
#                                                (REQUESTS=16 for a shorter run)
#   bash 05-platform/scripts/demo.sh security    a pod without a key tries to go around the gateway
#
# Opens its own port-forwards and closes them on exit. Prints no keys.
# 8 GB laptop: run one section at a time. `rag` opens its port-forward FIRST and then loads
# the models (no separate `warm` needed): loading them makes macOS swap, the VM stalls, and a new
# port-forward (it needs the API server) fails until the VM recovers.
set -euo pipefail
export PATH=/opt/homebrew/bin:$PATH
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
QUESTION=${QUESTION:-"In New South Wales, how much notice is needed for a rent increase?"}
LISTING=5197727408

pids=()
cleanup() { [[ ${#pids[@]} -gt 0 ]] && kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT
forward() {  # forward <namespace> <service> <local:remote>; waits until the port answers
  kubectl -n "$1" port-forward "svc/$2" "$3" >/dev/null 2>&1 & pids+=($!)
  for _ in $(seq 40); do curl -s -o /dev/null "localhost:${3%%:*}" && return; sleep 0.5; done
  echo "port-forward to $1/$2 did not come up" >&2; exit 1
}
title() { printf '\n\033[1m== %s\033[0m\n\n' "$1"; }

warm() {
  title "Loading models into Ollama (host)"
  curl -s localhost:11434/api/generate -o /dev/null -w "llama3.2:3b       %{http_code} in %{time_total}s\n" \
    -d '{"model":"llama3.2:3b","prompt":"hi","stream":false,"options":{"num_predict":1}}'
  curl -s localhost:11434/api/embed -o /dev/null -w "nomic-embed-text  %{http_code} in %{time_total}s\n" \
    -d '{"model":"nomic-embed-text","input":"hi"}'
}

rag() {
  forward llm rag-service 18001:8001
  warm >/dev/null
  title "RAG: a question about NSW tenancy law"
  echo "Q: $QUESTION"
  local body start end
  body=$(jq -n --arg q "$QUESTION" '{question: $q}')
  start=$(date +%s)
  # answer, then each retrieved chunk: [n] document p.page, marked when the answer cites it
  local binding
  binding=$(kubectl -n llm get secret rag-api-keys -o go-template='{{index .data "RAG_API_KEYS" | base64decode}}' |
    awk -v RS=, -F: '$1 == "demo" && $2 == "operator" && NF == 3 && !found {print $3; found=1}
      END {if (!found) exit 1}')
  printf 'Authorization: Bearer %s\n' "$binding" |
    curl -s -H @- localhost:18001/ask -H 'Content-Type: application/json' -d "$body" | jq -r '
    if .answer == null then "ERROR: \(.detail // .)\n" | halt_error(1) else . end |
    "A: \(.answer)\n",
    "Sources (retrieved top 4, * = cited in the answer):",
    (.sources[] | "  \(if .cited then "*" else " " end) [\(.n)] \(.doc_id)  p.\(.page)"),
    (if (.unverified_numbers | length) > 0
     then "\nNumbers in the answer not found in the cited text: \(.unverified_numbers | join(", "))"
     else "\nEvery number in the answer appears in the cited text." end)' | fold -s -w 92
  end=$(date +%s)
  echo "($((end - start)) s, llama3.2:3b on the laptop via the LiteLLM gateway)"
}

finetune() {
  title "Fine-tuning: listing $LISTING -> JSON (saved eval results, 04-fine-tuning/results)"
  python3 -I - "$ROOT/04-fine-tuning" "$LISTING" <<'PY'
import json, sys, textwrap
from pathlib import Path

root, listing = Path(sys.argv[1]), sys.argv[2]
for line in (root / "data/test.jsonl").open():
    row = json.loads(line)
    if row["id"] == listing:
        text = row["messages"][1]["content"].removeprefix("Listing:\n")
        break
# The listing as the model saw it, shortened: the part before "More units available"
print(textwrap.fill(text.split(" More units")[0], 92, initial_indent="  ", subsequent_indent="  "))
print("  More units available: ... (other units, not this one)\n")

runs = {"zero-shot": "base-vllm", "5 examples": "base-rag-5shot-vllm",
        "QLoRA": "finetuned-llama3b-r16"}
preds = {}
for name, f in runs.items():
    rows = json.load((root / f"results/{f}.json").open())["rows"]
    r = next(r for r in rows if r["id"] == listing)
    preds[name], gold = r["prediction"], r["gold"]

fmt = lambda v: "-" if v is None else str(v)
print(f"  {'field':16}{'label':>8}" + "".join(f"{n:>16}" for n in runs))
for field, g in gold.items():
    cells = ""
    for n in runs:
        v = preds[n].get(field)
        cells += f"{fmt(v)[:13] + ('  ' if v == g else ' x'):>16}"
    print(f"  {field:16}{fmt(g):>8}{cells}")
print("\n  x = differs from the label; '-' = null (not stated in the listing)")
print("  Whole test set: invented values in empty fields 45% -> 24% -> 1.4%")
PY
}

gateway() {
  forward gateway litellm 14000:4000
  GW=http://localhost:14000 bash "$ROOT/05-platform/gateway/smoke.sh"
}

load() {
  forward llm ollama-api 18000:8000
  title "Load: 4 concurrent users -> ollama-api in the cluster (open Grafana now)"
  local csv=$ROOT/01-ollama-api/results saved
  saved=$(mktemp -d); cp "$csv"/load_test*.csv "$saved"/   # the script appends to these
  API_KEY=$(kubectl -n llm get secret ollama-api-keys -o jsonpath='{.data.API_KEYS}' | base64 -d | cut -d, -f1) \
    "$ROOT/01-ollama-api/.venv/bin/python" "$ROOT/01-ollama-api/scripts/load_test.py" \
    --base-url http://127.0.0.1:18000 --concurrency "${CONCURRENCY:-4}" --requests "${REQUESTS:-40}" --label demo || true
  cp "$saved"/load_test*.csv "$csv"/; rm -r "$saved"         # keep the measured results as they were
}

security() {
  title "A pod with no key, in namespace default, tries every way around the gateway"
  # sleep: kube-router adds a new pod to its rule sets a few seconds after it starts
  kubectl run demo-probe -n default --rm -i --quiet --restart=Never \
    --image=curlimages/curl:8.11.1 -- sh -c '
      sleep 15
      probe() {
        code=$(curl -s -o /dev/null -m 5 -w "%{http_code}" "$2")
        if [ "$code" = 000 ]; then r="blocked"; else r="HTTP $code"; fi
        printf "  %-44s %s\n" "$1" "$r"
      }
      probe "Ollama directly (around the gateway)"  http://ollama.llm.svc.cluster.local:11434/api/tags
      probe "rag-service /documents"                http://rag-service.llm.svc.cluster.local:8001/documents
      probe "Qdrant (no auth of its own)"           http://qdrant.llm.svc.cluster.local:6333/collections
      probe "LiteLLM /metrics (spend, key aliases)" http://litellm.gateway.svc.cluster.local:4000/metrics
      probe "the internet"                          https://example.com'
  echo
  echo "  Only the gateway, with a key, reaches the model (NetworkPolicies)."
}

case "${1:-}" in
  warm|rag|finetune|gateway|load|security) "$1" ;;
  *) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
