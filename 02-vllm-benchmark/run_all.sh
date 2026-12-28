#!/usr/bin/env bash
# Run the whole benchmark: for each variant start vLLM, wait until healthy, run the
# latency/throughput benchmark and the GSM8K check, save logs, stop the server.
#
# GPU day (inside the RunPod vLLM pod):
#   export HF_TOKEN=...            # from RunPod Secrets; Qwen is not gated, but it avoids rate limits
#   ./run_all.sh                   # all variants
#   ./run_all.sh awq               # only some variants
#
# Laptop dry run (no GPU): uses the already running Ollama and a tiny model/workload,
# exercises every step except starting/stopping vLLM.
#   DRY_RUN=1 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
PORT="${PORT:-8000}"

# label | Hugging Face repo | extra vllm flags.  Order: cheapest first (see BENCHMARK_PLAN.md).
VARIANTS=(
  "awq|Qwen/Qwen2.5-7B-Instruct-AWQ|"
  "gptq|Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4|"
  "bf16|Qwen/Qwen2.5-7B-Instruct|"
  "fp8|Qwen/Qwen2.5-7B-Instruct|--quantization fp8"   # bonus: run only if time is left
)
SERVER_FLAGS="--max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 128 --seed 0"

# MODEL_SET=3b-t4: free Kaggle/Colab T4 (16 GB, no bf16, no Marlin kernels). 7B BF16 does
# not fit there, so this set uses Qwen2.5-3B to test the pipeline on a real vLLM for free.
if [[ "${MODEL_SET:-7b}" == "3b-t4" ]]; then
  VARIANTS=(
    "awq|Qwen/Qwen2.5-3B-Instruct-AWQ|--dtype half"
    "gptq|Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4|--dtype half"
    "fp16|Qwen/Qwen2.5-3B-Instruct|--dtype half"
  )
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  BASE_URL="http://127.0.0.1:11434"
  VARIANTS=("dry-a|llama3.2:1b|" "dry-b|llama3.2:1b|")
  BENCH_ARGS="--concurrency 1,2 --input-len 128 --output-len 32 --requests 4"
  GSM8K_ARGS="--limit 5 --concurrency 1"
elif [[ "${SMOKE:-0}" == "1" ]]; then
  # Smoke test on a real GPU: a few minutes, proves vLLM starts and every step works.
  BASE_URL="http://127.0.0.1:${PORT}"
  BENCH_ARGS="--concurrency 1,4 --input-len 128 --output-len 32 --requests 4"
  GSM8K_ARGS="--limit 5 --concurrency 4"
else
  BASE_URL="http://127.0.0.1:${PORT}"
  BENCH_ARGS="--concurrency 1,8,32,64"
  GSM8K_ARGS="--limit 200 --concurrency 16"
fi

# Optional filter: ./run_all.sh awq bf16
if [[ $# -gt 0 ]]; then
  selected=()
  for v in "${VARIANTS[@]}"; do
    for want in "$@"; do [[ "${v%%|*}" == "$want" ]] && selected+=("$v"); done
  done
  if [[ ${#selected[@]} -ne $# ]]; then
    echo "unknown variant" >&2
    exit 2
  fi
  VARIANTS=("${selected[@]}")
fi
# The fp8 bonus runs only when asked for explicitly.
if [[ $# -eq 0 && "${DRY_RUN:-0}" != "1" ]]; then
  VARIANTS=("${VARIANTS[@]:0:3}")
fi

OUT="${OUT:-outputs/run-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"  # refuse to mix new data with a previous run
log() { echo "[$(date +%H:%M:%S)] $*"; }

SERVER_PID=""
stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    log "stopping vLLM (pid $SERVER_PID)"
    kill "$SERVER_PID"
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

wait_healthy() {
  local url="$1" timeout_s="$2" waited=0
  until curl -sf -o /dev/null "$url"; do
    if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "server died during startup, see server.log"; return 1
    fi
    sleep 5; waited=$((waited + 5))
    if (( waited >= timeout_s )); then log "not healthy after ${timeout_s}s"; return 1; fi
  done
}

record_env() {
  local dir="$1" repo="$2" extra="$3"
  {
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "model: $repo"
    echo "server_flags: $SERVER_FLAGS $extra"
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      echo "backend: ollama $(ollama --version 2>/dev/null | tail -1)"
    else
      echo "vllm: $($PYTHON -c 'import vllm; print(vllm.__version__)')"
      gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)
      echo "gpu: ${gpu//$'\n'/,}"
    fi
  } > "$dir/env.txt"
}

gpu_memory() {  # memory used right now, in MiB (empty on the laptop)
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1
}

for entry in "${VARIANTS[@]}"; do
  IFS='|' read -r label repo extra <<< "$entry"
  dir="$OUT/$label"
  mkdir -p "$dir"
  log "=== $label ($repo $extra) ==="
  revision_key="REVISION_${label//-/_}"
  revision="${!revision_key:-}"
  if [[ "${STRICT_REPRO:-0}" == 1 && -z "$revision" ]]; then
    echo "missing model revision" >&2
    exit 2
  fi
  if [[ -n "$revision" ]]; then
    [[ "$revision" =~ ^[a-f0-9]{40}$ ]] || exit 2
    extra="$extra --revision $revision"
  fi
  record_env "$dir" "$repo" "$extra"
  "$PYTHON" experiment.py begin "$dir" --revision="$revision" \
    --tokenizer_revision="${TOKENIZER_REVISION:-}" --bench="$BENCH_ARGS" --quality="$GSM8K_ARGS"

  if [[ "${DRY_RUN:-0}" != "1" ]]; then
    # shellcheck disable=SC2086  # flags are intentionally split into words
    vllm serve "$repo" --port "$PORT" $SERVER_FLAGS $extra > "$dir/server.log" 2>&1 &
    SERVER_PID=$!
    log "vLLM starting (pid $SERVER_PID), waiting for /health (download + load can take minutes)"
    if ! wait_healthy "$BASE_URL/health" 1200; then
      stop_server; log "FAILED $label"; exit 1
    fi
    echo "gpu_memory_used_mib_idle: $(gpu_memory)" >> "$dir/env.txt"
  fi

  log "benchmark"
  # shellcheck disable=SC2086
  $PYTHON bench.py --base-url "$BASE_URL" --model "$repo" --label "$label" --out "$OUT" --seed 0 --tokenizer-revision "${TOKENIZER_REVISION:-main}" $BENCH_ARGS
  echo "gpu_memory_used_mib_after_bench: $(gpu_memory)" >> "$dir/env.txt"

  log "GSM8K"
  # shellcheck disable=SC2086
  $PYTHON gsm8k_eval.py --base-url "$BASE_URL" --model "$repo" --label "$label" --out "$OUT" $GSM8K_ARGS

  stop_server
  "$PYTHON" experiment.py finish "$dir"
done

log "collecting results"
$PYTHON collect.py --results "$OUT"
log "done. Copy '$OUT/' to the laptop, then TERMINATE THE POD."
