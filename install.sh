#!/bin/sh
# Install local RaptorLLM binaries without starting the server.
set -eu
root=$(CDPATH='' cd "$(dirname "$0")" && pwd)
src=${1:-"$root/target/release"}
if [ "$#" -eq 0 ] && [ -f "$root/RaptorLLM" ]; then src=$root; fi
dest=${RAPTORLLM_INSTALL_DIR:-"$HOME/.local/bin"}
for name in RaptorLLM raptor-cli; do
    if [ ! -f "$src/$name" ]; then
        echo "Missing $name. Build the release or provide an extracted release directory." >&2
        exit 1
    fi
done
mkdir -p "$dest"
install -m 755 "$src/RaptorLLM" "$src/raptor-cli" "$dest/"
echo "Installed RaptorLLM in $dest."
