#!/usr/bin/env bash
# Week 4 GPU day: QLoRA train -> save adapter -> (push to HF Hub) -> vLLM with --enable-lora
# -> eval base / base+RAG (3, 5 shots) / fine-tuned on the same server and test set -> pack results.
#
# GPU machine (Kaggle T4 notebook or RunPod pod, Linux + CUDA, internet on):
#   git clone <this repo> && cd private-llm-platform/04-fine-tuning
#   export HF_TOKEN=...                # optional: only to push the adapter (write token);
#   export HF_REPO=<user>/listings-lora  #   never paste the token into git or chat
#   bash gpu/run_gpu_day.sh            # everything
#   STEPS="serve eval" bash gpu/run_gpu_day.sh   # resume: adapter already trained
#   SMOKE=1 bash gpu/run_gpu_day.sh    # ~15 min check first: 10 train steps, 5 test listings
# Kaggle: see gpu/KAGGLE.md (folder uploaded as a private dataset, VENV_DIR=/tmp).
#
# Laptop dry run (no GPU): tiny model, a few steps, evals against the running Ollama with
# 3 examples. Exercises every step except starting vLLM.
#   DRY_RUN=1 bash gpu/run_gpu_day.sh
set -euo pipefail
cd "$(dirname "$0")/.."

RUN="${RUN:-llama3b-r16}"
BASE_MODEL="${BASE_MODEL:-unsloth/Llama-3.2-3B-Instruct}"
PORT="${PORT:-8000}"
STEPS="${STEPS:-setup train serve eval merge pack}"
VLLM_VERSION="${VLLM_VERSION:-0.34.0}"   # ran on a Kaggle T4 in Week 2
TRAIN_ARGS="${TRAIN_ARGS:---qlora}"
# the two venvs are ~10 GB together: on Kaggle keep them out of /kaggle/working (20 GB output)
VENV_DIR="${VENV_DIR:-.}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  RUN="dryrun"
  BASE_MODEL="HuggingFaceTB/SmolLM2-135M-Instruct"
  TRAIN_ARGS="--cpu --max-steps 6 --limit-train 32 --limit-val 8 --batch 2 --grad-accum 2 --eval-steps 3 --samples 2"
  STEPS="${STEPS/setup /}"           # the laptop venv already has the train extras
  STEPS="${STEPS/serve /}"           # no vLLM on macOS: evals go to Ollama
  EVAL_URL="http://localhost:11434/v1"
  EVAL_BASE="llama3.2:3b"
  EVAL_LIMIT="--limit 3"
  SUFFIX="-dryrun"
  export RESULTS_DIR="${RESULTS_DIR:-results-dryrun}"
  PY="${PY:-.venv/bin/python}"
else
  EVAL_URL="http://127.0.0.1:${PORT}/v1"
  EVAL_BASE="$BASE_MODEL"
  EVAL_LIMIT=""
  SUFFIX="-vllm"
  PY="${PY:-$VENV_DIR/.venv-train/bin/python}"
  # Kaggle "T4 x2": train on one GPU (no DataParallel with a 4-bit model), vLLM uses the same
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  if [[ "${SMOKE:-0}" == "1" ]]; then
    RUN="smoke"
    TRAIN_ARGS="$TRAIN_ARGS --max-steps 10 --limit-val 16 --eval-steps 5 --samples 2"
    EVAL_LIMIT="--limit 5"
    export RESULTS_DIR="${RESULTS_DIR:-results-smoke}"
  fi
fi
export RESULTS_DIR="${RESULTS_DIR:-results}"
# Kaggle/Jupyter exports MPLBACKEND=module://matplotlib_inline..., which a plain python
# process cannot load: plots are files anyway
export MPLBACKEND=Agg
mkdir -p "$RESULTS_DIR"
has() { [[ " $STEPS " == *" $1 "* ]]; }
log() { echo -e "\n=== $(date +%H:%M:%S) $*"; }

if has setup; then
  log "setup: two venvs (vLLM pins its own torch; keep it apart from the training stack)"
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
  pip install -q uv
  uv venv -q -p 3.12 "$VENV_DIR/.venv-train"
  uv pip install -q -p "$VENV_DIR/.venv-train" -e '.[train,gpu,plot]'
  uv venv -q -p 3.12 "$VENV_DIR/.venv-serve"
  uv pip install -q -p "$VENV_DIR/.venv-serve" "vllm==${VLLM_VERSION}"
  "$PY" -c "import torch, transformers, trl, peft, bitsandbytes as b; print('train stack:', \
torch.__version__, 'cuda', torch.cuda.is_available(), transformers.__version__, trl.__version__, \
peft.__version__, b.__version__)"
fi

if has train; then
  log "train $RUN on $BASE_MODEL ($TRAIN_ARGS)"
  PUSH=()
  if [[ -n "${HF_REPO:-}" && -n "${HF_TOKEN:-}" && "${DRY_RUN:-0}" != "1" ]]; then
    PUSH=(--push-to-hub "$HF_REPO")
  fi
  # shellcheck disable=SC2086
  "$PY" scripts/train.py --model "$BASE_MODEL" --run-name "$RUN" $TRAIN_ARGS ${PUSH[@]+"${PUSH[@]}"} \
    2>&1 | tee "$RESULTS_DIR/train-$RUN.log"
  test -f "adapters/$RUN/adapter_config.json" || { echo "no adapter written"; exit 1; }
  ls -lh "adapters/$RUN"
  "$PY" scripts/plot.py loss "$RUN"
fi

if has serve; then
  log "start vLLM: base model + adapter 'listings-lora'"
  DTYPE=$("$PY" -c "import torch; print('bfloat16' if torch.cuda.is_bf16_supported(including_emulation=False) else 'half')")
  "$VENV_DIR/.venv-serve/bin/vllm" serve "$BASE_MODEL" --port "$PORT" --dtype "$DTYPE" \
    --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0 \
    --enable-lora --max-lora-rank 16 --lora-modules "listings-lora=adapters/$RUN" \
    > "$RESULTS_DIR/vllm-$RUN.log" 2>&1 &
  echo $! > .vllm.pid
  for _ in $(seq 1 120); do
    curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null && break
    kill -0 "$(cat .vllm.pid)" 2>/dev/null || { tail -40 "$RESULTS_DIR/vllm-$RUN.log"; exit 1; }
    sleep 5
  done
  curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null || { echo "vLLM not healthy after 10 min"; exit 1; }
  curl -s "http://127.0.0.1:${PORT}/v1/models" | head -c 400; echo
fi

if has eval; then
  E=(scripts/eval_extraction.py --base-url "$EVAL_URL")
  # shellcheck disable=SC2086
  {
    log "eval: base zero-shot";   "$PY" "${E[@]}" --model "$EVAL_BASE" --label "base$SUFFIX" $EVAL_LIMIT
    log "eval: base + RAG 3-shot"; "$PY" "${E[@]}" --model "$EVAL_BASE" --label "base-rag-3shot$SUFFIX" --fewshot 3 $EVAL_LIMIT
    log "eval: base + RAG 5-shot"; "$PY" "${E[@]}" --model "$EVAL_BASE" --label "base-rag-5shot$SUFFIX" --fewshot 5 $EVAL_LIMIT
    if [[ "${DRY_RUN:-0}" != "1" ]]; then
      log "eval: fine-tuned adapter"; "$PY" "${E[@]}" --model listings-lora --label "finetuned-$RUN" $EVAL_LIMIT
    fi
  } 2>&1 | grep -vE "^ +[0-9]+/[0-9]+ " | tee "$RESULTS_DIR/eval-$RUN.log"
  LABELS=("base$SUFFIX" "base-rag-3shot$SUFFIX" "base-rag-5shot$SUFFIX")
  [[ "${DRY_RUN:-0}" == "1" ]] || LABELS+=("finetuned-$RUN")
  "$PY" scripts/analyze_errors.py "${LABELS[@]}"
  "$PY" scripts/plot.py compare "${LABELS[@]}"
fi

if has merge; then
  # Day 4 bonus: Ollama 0.40 cannot load a LoRA adapter, so merge it into the base (CPU,
  # fp16, ~6.4 GB for 3B; needs the RAM of the GPU machine, not the 8 GB laptop).
  # Kept out of the .tgz: download merged/$RUN separately, then scripts/ollama_import.sh.
  log "merge adapter into the base model -> merged/$RUN"
  "$PY" scripts/merge_adapter.py "adapters/$RUN" "merged/$RUN"
  ls -lh "merged/$RUN"
fi

if has pack; then
  [[ -f .vllm.pid ]] && kill "$(cat .vllm.pid)" 2>/dev/null && rm -f .vllm.pid
  tar czf "gpu-day-$RUN.tgz" "$RESULTS_DIR" "adapters/$RUN"
  log "DONE -> gpu-day-$RUN.tgz ($(du -h "gpu-day-$RUN.tgz" | cut -f1)). Download it, then STOP/TERMINATE the GPU."
fi
