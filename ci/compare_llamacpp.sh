#!/usr/bin/env bash
# Compare one explicitly supplied approved model against llama-bench.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: LLAMA_BENCH=/path/to/llama-bench ci/compare_llamacpp.sh <model> <qwen-shard2|-> [prompt-tokens]" >&2
  exit 2
fi
: "${LLAMA_BENCH:?set LLAMA_BENCH to a llama-bench binary}"
prompt=${3:-512}
[[ "$prompt" =~ ^[1-9][0-9]*$ ]] || { echo "prompt-tokens must be positive" >&2; exit 2; }
scope=(--model "$1")
if [ "$2" != "-" ]; then scope+=(--shard2 "$2"); fi
exec python3 -m ci.model_scope "${scope[@]}" -- bash -c '
set -euo pipefail
bin="${CARGO_TARGET_DIR:-target}/release/raptor-cli"
test -x "$bin" || { echo "Missing $bin; build raptor-cli first" >&2; exit 2; }
echo "### $RAPTOR_APPROVED_ID (prompt $1, decode 128)"
timeout 300 "$LLAMA_BENCH" -m "$RAPTOR_APPROVED_MODEL" -ngl 99 -p "$1" -n 128 -r 3 2>&1 |
  grep -E "^\| .*(pp|tg)[0-9]+" | awk -F"|" "{printf \"llama.cpp %s %s\n\", \$(NF-2), \$(NF-1)}"
for i in 1 2 3; do
  RAPTOR_DISABLE_MTP=1 RAPTOR_PROMPT_LOOKUP=0 timeout 300 "$bin" bench --models-dir "$RAPTOR_MODELS_DIR" --filter "$RAPTOR_APPROVED_ID" --prompt-tokens "$1" --decode-tokens 128 |
    grep -iF "| $RAPTOR_APPROVED_ID" | grep -v "| ERR |"
done
' compare "$prompt"
