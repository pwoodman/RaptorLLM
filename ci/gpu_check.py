"""Run serialized synthetic GPU checks without discovering local models."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from ci.run_nextest import isolated_environment
from ci.model_scope import approved_files, main as scoped_model


def selected_device_index(hw, selector):
    devices = re.findall(
        r"^[ \t]*\[(\d+)\] (.+?) \((?:discrete|integrated), [^\r\n]*\)( \*)?[ \t]*$",
        hw, re.M,
    )
    selected = [device for device in devices if device[2]]
    if len(selected) != 1:
        return None
    if selector.isdecimal():
        indices = [device for device in devices if int(selector) == int(device[0])]
        matches = indices
    else:
        matches = [device for device in devices if selector.casefold() in device[1].casefold()]
    if len(matches) != 1 or matches[0] != selected[0]:
        return None
    return int(selected[0][0])


def run(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--shard2")
    parser.add_argument("--backend", choices=("vk", "hip"))
    parser.add_argument("--gpu", help="Vulkan device index or name substring")
    parser.add_argument("--vendor", choices=("amd", "nvidia"), help="Expected hardware vendor for --gpu")
    try:
        opts = parser.parse_args(args)
        if opts.shard2 and not opts.model:
            raise ValueError("--shard2 requires --model")
        if opts.backend and not opts.model:
            raise ValueError("--backend requires --model")
        if opts.synthetic and opts.model:
            raise ValueError("--synthetic cannot be combined with --model")
        if bool(opts.gpu) != bool(opts.vendor):
            raise ValueError("--gpu and --vendor must be supplied together")
        if opts.gpu is not None:
            opts.gpu = opts.gpu.strip()
            if not opts.gpu:
                raise ValueError("--gpu cannot be empty")
            if opts.backend == "hip":
                raise ValueError("--gpu with HIP is unsupported: Vulkan and HIP device indices may differ")
            if opts.model:
                raise ValueError("--gpu currently supports synthetic checks only")
        if opts.model:
            approved_files(opts.model, opts.shard2)
        opts.backend = opts.backend or "vk"
    except (SystemExit, OSError, ValueError) as error:
        print(f"gpu_check: invalid input: {error}", file=sys.stderr)
        return 2
    with TemporaryDirectory(prefix="raptor-gpu-check-") as home:
        env = isolated_environment(os.environ, Path(home))
        if opts.gpu:
            env["RAPTOR_GPU"] = opts.gpu

        def command(argv, **kwargs):
            print("+ " + " ".join(argv), flush=True)
            return subprocess.run(argv, env=env, check=True, **kwargs)

        try:
            if not opts.gpu:
                command(["cargo", "build", "--offline", "--locked", "--release", "--workspace"])
            hw = command(
                ["cargo", "run", "--offline", "--locked", "--release", "--bin", "raptor-cli", "--", "hw"],
                stdout=subprocess.PIPE, text=True,
            ).stdout
            print(hw, end="")
            if "Vulkan 1.3+ devices" not in hw or "Selection error:" in hw:
                print("gpu_check: no selectable Vulkan 1.3+ device", file=sys.stderr)
                return 1
            if opts.gpu:
                selected_index = selected_device_index(hw, opts.gpu)
                if selected_index is None:
                    print("gpu_check: requested Vulkan device not confirmed by hw", file=sys.stderr)
                    return 1
            if opts.model and opts.backend == "hip" and "HIP runtime: available=true" not in hw:
                print("gpu_check: HIP runtime unavailable", file=sys.stderr)
                return 1
            if opts.gpu:
                test = "tests::vk_moe_topk_softmax_matches_cpu"
                result = command(
                    ["cargo", "test", "--offline", "--locked", "--release", "-p", "raptor-vk",
                     "--lib", test, "--", "--exact", "--nocapture", "--test-threads=1"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                output = result.stdout
                print(output, end="")
                print(result.stderr, end="", file=sys.stderr)
                markers = re.findall(
                    r"(?m)^RAPTOR_GPU_CHECK vendor=([0-9a-f]{4,8}) type=(discrete|integrated|other) index=(\d+)\r?$",
                    result.stderr,
                )
                expected_vendor = {"amd": 0x1002, "nvidia": 0x10de}[opts.vendor]
                if (result.stderr.count("RAPTOR_GPU_CHECK") != 1 or len(markers) != 1
                        or int(markers[0][0], 16) != expected_vendor
                        or markers[0][1] not in ("discrete", "integrated")
                        or int(markers[0][2]) != selected_index):
                    print("gpu_check: fixture device identity not confirmed", file=sys.stderr)
                    return 1
                if not (re.search(r"(?m)^running 1 test\s*$", output)
                        and re.search(r"(?m)^test " + re.escape(test) + r" \.\.\. ok\s*$", output)
                        and re.search(r"(?m)^test result: ok\. 1 passed; 0 failed; 0 ignored;", output)):
                    print("gpu_check: exact Vulkan test did not report one pass", file=sys.stderr)
                    return 1
            else:
                command(["cargo", "test", "--offline", "--locked", "--release", "--workspace", "--", "--test-threads=1"])
                for mode in ("q4", "k8v4"):
                    env["RAPTOR_KV_QUANT"] = mode
                    command(["cargo", "test", "--offline", "--locked", "--release", "-p", "raptor-vk", "--", "--test-threads=1"])
        except subprocess.CalledProcessError as error:
            if error.stdout:
                print(error.stdout, end="", file=sys.stderr)
            if error.stderr:
                print(error.stderr, end="", file=sys.stderr)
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
        if opts.gpu:
            print("gpu_check: selected-device Vulkan router check passed; broader GPU, real-model and HIP coverage not established")
        else:
            print("gpu_check: broad automatic-device synthetic checks passed; real-model and HIP coverage not established")
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
