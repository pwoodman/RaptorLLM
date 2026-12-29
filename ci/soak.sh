#!/usr/bin/env bash
# Text-only soak with one explicitly supplied approved model.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 4 ]; then
  echo "Usage: ci/soak.sh <model> <qwen-shard2|-> <hours> <existing-log-directory>" >&2
  exit 2
fi
[[ "$3" =~ ^[0-9]+([.][0-9]+)?$ ]] && [[ "$3" =~ [1-9] ]] || { echo "hours must be positive" >&2; exit 2; }
logs=$(cd "$4" && pwd -P)
scope=(--model "$1")
if [ "$2" != "-" ]; then scope+=(--shard2 "$2"); fi
exec python3 -m ci.model_scope "${scope[@]}" -- bash -c '
set -euo pipefail
hours=$1
logs=$2
port=18110
bin="${CARGO_TARGET_DIR:-target}/release/raptor-server"
test -x "$bin" || { echo "Missing $bin; build raptor-server first" >&2; exit 2; }
if curl -s -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null; then echo "port $port is already in use" >&2; exit 2; fi
stamp=$(date +%F-%H%M%S)
log="$logs/soak-$stamp.log"
serverlog="$logs/soak-$stamp.server.log"
json="$logs/soak-$stamp.json"
"$bin" --port "$port" --models-dir "$RAPTOR_MODELS_DIR" >"$serverlog" 2>&1 &
pid=$!
trap "kill $pid 2>/dev/null || :; wait $pid 2>/dev/null || :" EXIT
for _ in $(seq 1 60); do curl -s -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null && break; sleep 1; done
curl -s -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null || { echo "server did not start; see $serverlog" >&2; exit 2; }
export RAPTOR_SOAK_MODEL_ID="$RAPTOR_APPROVED_ID"
python3 ci/soak.py --url "http://127.0.0.1:$port" --pid "$pid" --hours "$hours" --json "$json" --only chat-gemma3-1b,chat-qwen35-4b,stream-gemma3-1b,cancel-stream,attachments,admin 2>&1 | tee "$log"
' soak "$3" "$logs"
