#!/usr/bin/env bash
set -uo pipefail

# The two archived reports are immutable measurement provenance. The other
# exclusions are attribution or the isolated 2.0 compatibility implementation.
git grep -i -n "ocak" -- . \
  ':(exclude)LICENSE' \
  ':(exclude)CREDITS.md' \
  ':(exclude)THIRD-PARTY-LICENSES.txt' \
  ':(exclude)docs/NAMING.md' \
  ':(exclude)ci/naming_gate.sh' \
  ':(exclude)crates/raptor-server/src/legacy.rs' \
  ':(exclude)crates/raptor-app/src/desktop/about.rs' \
  ':(exclude)drive/models/qwen4-35b-a3b/1.0.0/runs.jsonl' \
  ':(exclude)drive/models/muse-glimmer-1-5-30b/1.0.0/runs.jsonl'
status=$?
if [ "$status" -eq 1 ]; then
  exit 0
fi
if [ "$status" -eq 0 ]; then
  echo "Naming gate failed: review the remaining legacy names."
fi
exit "$status"
