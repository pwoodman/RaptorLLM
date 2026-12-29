"""Run serialized synthetic GPU checks without discovering local models."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from ci.run_nextest import isolated_environment
from ci.model_scope import approved_files, main as scoped_model


def run(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--shard2")
    parser.add_argument("--backend", choices=("vk", "hip"))
    try:
        opts = parser.parse_args(args)
        if opts.shard2 and not opts.model:
            raise ValueError("--shard2 requires --model")
        if opts.backend and not opts.model:
            raise ValueError("--backend requires --model")
        if opts.synthetic and opts.model:
            raise ValueError("--synthetic cannot be combined with --model")
        if opts.model:
            approved_files(opts.model, opts.shard2)
        opts.backend = opts.backend or "vk"
    except (SystemExit, OSError, ValueError) as error:
        print(f"gpu_check: invalid input: {error}", file=sys.stderr)
        return 2
    with TemporaryDirectory(prefix="raptor-gpu-check-") as home:
        env = isolated_environment(os.environ, Path(home))

        def command(argv, **kwargs):
            print("+ " + " ".join(argv), flush=True)
            return subprocess.run(argv, env=env, check=True, **kwargs)

        try:
            command(["cargo", "build", "--offline", "--locked", "--release", "--workspace"])
            hw = command(
                ["cargo", "run", "--offline", "--locked", "--release", "--bin", "raptor-cli", "--", "hw"],
                stdout=subprocess.PIPE, text=True,
            ).stdout
            print(hw, end="")
            if "Vulkan 1.3+ devices" not in hw or "Selection error:" in hw:
                print("gpu_check: no selectable Vulkan 1.3+ device", file=sys.stderr)
                return 1
            if opts.model and opts.backend == "hip" and "HIP runtime: available=true" not in hw:
                print("gpu_check: HIP runtime unavailable", file=sys.stderr)
                return 1
            command(["cargo", "test", "--offline", "--locked", "--release", "--workspace", "--", "--test-threads=1"])
            for mode in ("q4", "k8v4"):
                env["RAPTOR_KV_QUANT"] = mode
                command(["cargo", "test", "--offline", "--locked", "--release", "-p", "raptor-vk", "--", "--test-threads=1"])
        except subprocess.CalledProcessError as error:
            return error.returncode or 1
    if opts.model:
        scope_args = ["--model", opts.model]
        if opts.shard2:
            scope_args += ["--shard2", opts.shard2]
        script = r'''
set -euo pipefail
log=$(mktemp)
trap 'rm -f "$log"' EXIT
cargo run --offline --locked --release --bin raptor-cli -- count-test --model "$RAPTOR_APPROVED_MODEL" --backend "$1" >"$log" 2>&1 || { cat "$log"; exit 1; }
cat "$log"
grep -Eq 'PASS.*PASS' "$log"
! grep -Eq 'SKIP|ran on Vulkan instead of HIP|ran on Vulkan:' "$log"
'''
        result = scoped_model(scope_args + ["--", "bash", "-c", script, "count-test", opts.backend])
        if result:
            return result
        print("gpu_check: synthetic and explicit-model counting checks passed; MTP and desktop coverage not established")
    else:
        print("gpu_check: synthetic checks passed; real-model and HIP coverage not established")
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
