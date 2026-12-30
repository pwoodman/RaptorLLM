#!/usr/bin/env bash
# Greedy MTP on/off comparison using explicitly supplied Qwen shards.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 3 ] || { [ "$3" != vk ] && [ "$3" != hip ]; }; then
  echo "Usage: ci/mtp_lossless.sh <qwen-shard1> <qwen-shard2> <vk|hip>" >&2
  exit 2
fi
exec python3 -m ci.model_scope --model "$1" --shard2 "$2" --require-qwen -- bash -c '
set -euo pipefail
bin="${CARGO_TARGET_DIR:-target}/release/raptor-cli"
test -x "$bin" || { echo "Missing $bin; build raptor-cli first" >&2; exit 2; }
tmp=$(mktemp -d)
trap "rm -rf \"$tmp\"" EXIT
export RAPTOR_PROMPT_LOOKUP=0
for prompt in "Write a short poem about the sea." "List the first twenty prime numbers, separated by commas." "Explain in three sentences how a hash map handles collisions."; do
  sleep 6
  "$bin" run --raw --model "$RAPTOR_APPROVED_MODEL" --backend "$1" --prompt "$prompt" --max-tokens 160 >"$tmp/on" 2>"$tmp/on.err"
  sleep 6
  RAPTOR_DISABLE_MTP=1 "$bin" run --raw --model "$RAPTOR_APPROVED_MODEL" --backend "$1" --prompt "$prompt" --max-tokens 160 >"$tmp/off" 2>"$tmp/off.err"
  if [ "$1" = hip ]; then want="on HIP"; else want="on vulkan"; fi
  grep -q "Loaded .* $want" "$tmp/on.err"
  grep -q "Loaded .* $want" "$tmp/off.err"
  grep -Eq "drafts: [0-9]+/[1-9][0-9]*" "$tmp/on.err" || { echo "MTP did not draft" >&2; exit 1; }
  cmp "$tmp/on" "$tmp/off"
  echo "MTP on/off matched ($1)"
done
' mtp-lossless "$3"
