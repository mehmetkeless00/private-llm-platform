#!/usr/bin/env bash
# Import a merged HF model (scripts/merge_adapter.py output) into the local Ollama.
#   bash scripts/ollama_import.sh merged/llama3b-r16 listings-ft             # chat template
#                                                                             # of llama3.2:3b
#   QUANT=int4 bash scripts/ollama_import.sh merged/llama3b-r16 listings-ft-int4
#   TEMPLATE_FROM=chatml bash scripts/ollama_import.sh merged/dryrun smol-dryrun   # SmolLM2
#
# Ollama only guesses a chat template from tokenizer_config.json and falls back to raw
# completion ({{ .Prompt }}) when it cannot, so the template is written explicitly: for
# the Llama model it is copied from llama3.2:3b, i.e. the exact format of the baseline.
set -euo pipefail
DIR="$1"
NAME="$2"
TEMPLATE_FROM="${TEMPLATE_FROM:-llama3.2:3b}"
QUANT="${QUANT:-}"   # Ollama 0.40: int4 | int8 | ... (empty = keep fp16)

MF="$DIR/Modelfile"
{
  echo "FROM ."
  if [[ "$TEMPLATE_FROM" == "chatml" ]]; then
    printf 'TEMPLATE """{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}<|im_start|>assistant\n"""\n'
    echo 'PARAMETER stop "<|im_end|>"'
  else
    printf 'TEMPLATE """%s"""\n' "$(ollama show "$TEMPLATE_FROM" --template)"
    ollama show "$TEMPLATE_FROM" --parameters | awk '$1 == "stop" {print "PARAMETER", $0}'
  fi
  echo "PARAMETER temperature 0"
} > "$MF"
echo "--- $MF"; grep -v '^TEMPLATE\|^{{\|^<|' "$MF" | head -8

cd "$DIR"
ollama create "$NAME" ${QUANT:+--quantize "$QUANT"} -f Modelfile 2>&1 | tr '\r' '\n' | grep -E "success|Error" || true
ollama show "$NAME" | sed -n '1,8p'
