#!/usr/bin/env bash
# Synthetic-only GPU checks. Real-model checks need a separately approved procedure.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m ci.gpu_check "$@"
