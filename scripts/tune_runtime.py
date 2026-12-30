"""Opt-in per-device calibration. Only reapply a validated, allowlisted profile."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

if __package__:
    from . import bench_control, gpu_bench
else:
    import bench_control
    import gpu_bench


def identity(cli, model, gpu, driver, ctx, env):
    hw = subprocess.check_output([cli, "--gpu", gpu, "hw"], timeout=45, env=env).decode(
        errors="replace"
    )
    device = gpu_bench.selected_gpu(hw)
    match = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", model.name)
    files = [model]
    if match:
        count = int(match[2])
        files = [
            model.with_name(f"{match[1]}-{i:05d}-of-{count:05d}.gguf")
            for i in range(1, count + 1)
        ]
    revision = hashlib.sha256()
    for f in files:
        stat = f.stat()
        revision.update(
            str(
                (str(f.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino)
            ).encode()
        )
    return dict(
        gpu=device,
        driver=driver,
        ctx=ctx,
        model_revision=revision.hexdigest(),
        cli_sha256=hashlib.sha256(cli.read_bytes()).hexdigest(),
    )


def improved_in_both_orders(group, objective):
    """Any losing pair disqualifies the trial, even after more observations."""
    if not group or len(group) % 4:
        return False
    if "".join(r["variant"] for r in group) != "ABBA" * (len(group) // 4):
        return False
    for i in range(0, len(group), 2):
        a, b = sorted(group[i : i + 2], key=lambda r: r["variant"])
        if not (0 < a[objective] < b[objective] and math.isfinite(b[objective])):
            return False
    return True


def qualify(rows, workloads, mtp, ctx=16384, objective="decode"):
    """Require matching outputs, both orders, no material losses and repeated gains."""
    if not workloads or objective not in ("prefill", "decode"):
        return None
    scores = []
    for task in workloads:
        group = [r for r in rows if r["workload"] == task]
        if (
            len(group) < 12
            or not improved_in_both_orders(group, objective)
            or len(
                {
                    (
                        r["stdout_sha256"], r["input_tokens"], r["output_tokens"],
                        (r.get("runtime") or {}).get("token_sha256"),
                        (r.get("runtime") or {}).get("text_sha256"),
                    )
                    for r in group
                }
            )
            != 1
        ):
            return None
        for r in group:
            if (
                r["cached"]
                or r.get("contended", True)
                or not r.get("runtime")
                or r["runtime"].get("ctx") != ctx
                or not r["runtime"].get("kv")
                or r["runtime"]["kv"] != group[0]["runtime"]["kv"]
                or any(
                    not math.isfinite(r[k]) or r[k] <= 0 for k in ("prefill", "decode")
                )
                or r["runtime"]["dropped"]
                or r["output_tokens"] != 96
                or (
                    mtp
                    and (
                        not r.get("mtp_attached")
                        or not r.get("native_drafted")
                        or r["mtp_warnings"]
                    )
                )
            ):
                return None
        for key in ("decode", "prefill"):
            info = bench_control.paired(group, key)
            if info["interval95"][0] < -0.03:
                return None
            if key == objective:
                if info["interval95"][0] <= 0:
                    return None
                scores.append(info["mean_fraction"])
    gain = statistics.mean(scores)
    return gain if gain >= 0.03 else None


def options(profile, current):
    if profile["identity"] != current:
        raise ValueError(
            "Model, binary, adapter, driver or context changed. Recalibrate."
        )
    trial = profile["winner"]
    if trial is None:
        return {}
    if trial not in bench_control.TRIALS or trial in ("q8", "mixed"):
        raise ValueError("Unsupported runtime setting")
    if trial == "vk-sparse-bt4" and (profile.get("objective") != "prefill" or current.get("ctx", 0) < 32768):
        raise ValueError("Sparse attention requires a long-context prefill profile")
    score = profile.get("scores", {}).get(trial)
    if (
        not isinstance(score, (float, int))
        or isinstance(score, bool)
        or not math.isfinite(score)
        or score < 0.03
    ):
        raise ValueError("Missing or invalid calibration score")
    return bench_control.TRIALS[trial]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--driver", required=True)
    p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument(
        "--objective",
        choices=("decode", "prefill"),
        default="decode",
        help="Phase that must improve in both orders on each workload",
    )
    p.add_argument("--require-mtp", action="store_true")
    p.add_argument(
        "--trials",
        nargs="+",
        choices=list(bench_control.TRIALS),
        help="Run just the selected eligible trials",
    )
    generation = p.add_mutually_exclusive_group()
    generation.add_argument("--run-prompt", help="Use an existing matching profile for CLI generation")
    generation.add_argument("--run-prompt-file", type=Path, help="Generate with a matching profile and a prompt file")
    args = p.parse_args()
    sparse_prefill = args.require_mtp and args.ctx >= 32768 and args.objective == "prefill"
    if "vk-sparse-bt4" in (args.trials or ()) and not sparse_prefill:
        p.error("vk-sparse-bt4 requires --require-mtp, a context of at least 32768, and --objective prefill")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("RAPTOR_", gpu_bench.LEGACY_ENV_PREFIX))
    }
    key = identity(args.cli, args.model, args.gpu, args.driver, args.ctx, env)
    filename = args.directory / "profile.json"
    if args.run_prompt is not None or args.run_prompt_file is not None:
        profile = json.loads(filename.read_text(encoding="utf8"))
        prompt_args = (["--prompt-file", args.run_prompt_file] if args.run_prompt_file is not None
                       else ["--prompt", args.run_prompt])
        with bench_control.reservation():
            return subprocess.call(
                [
                    args.cli,
                    "--gpu",
                    args.gpu,
                    "run",
                    "--model",
                    args.model,
                    "--backend",
                    "vk",
                    "--max-ctx",
                    str(args.ctx),
                    *prompt_args,
                    "--no-think",
                    "--temp",
                    "0",
                    "--seed",
                    "42",
                    "--max-tokens",
                    "96",
                ],
                env=env | options(profile, key),
            )
    trials = (
        [
            "depth-1",
            "depth-2",
            "depth-3",
            "lru",
            "frequency",
            "host-10g",
            "host-12g",
            "split-8",
        ]
        if args.require_mtp
        else ["small-batch", "large-batch", "unfused"]
    )
    if args.trials:
        # Keep experimental kernels out of the default calibration sweep.
        trials += ["vk-verify-q4k", "vk-verify", "vk-dot"]
        trials += ["vk-rank", "vk-rank-depth-1"] if args.require_mtp else ["single-off"]
        if sparse_prefill:
            trials += ["vk-sparse-bt4"]
        if any(t not in trials for t in args.trials) or len(set(args.trials)) != len(
            args.trials
        ):
            p.error("Choose unique trials from " + ", ".join(trials))
        trials = args.trials
    args.directory.mkdir(parents=True, exist_ok=False)
    scores = {}
    for trial in trials:
        workloads = ["context32k"] if trial == "vk-sparse-bt4" else ["audit", "code"]
        cmd = [
            sys.executable,
            Path(__file__).with_name("gpu_bench.py"),
            "--cli",
            args.cli,
            "--model",
            args.model,
            "--gpu",
            args.gpu,
            "--driver",
            args.driver,
            "--ctx",
            str(args.ctx),
            "--measure",
            "--idle-timeout",
            "120",
            "--workloads",
            *workloads,
            "--trial",
            trial,
        ]
        if args.require_mtp:
            cmd.append("--require-mtp")
        # A lost pair cannot recover under qualify(). Screen new Vulkan
        # kernels before spending two more blocks loading the model.
        rows = []
        passes = [(1, ".screen"), (2, "")] if trial.startswith("vk-") else [(3, "")]
        for blocks, suffix in passes:
            path = args.directory / (trial + suffix + ".jsonl")
            result = subprocess.run(
                cmd + ["--blocks", str(blocks), "--out", path], env=env, check=False
            )
            if result.returncode:
                rows = []
                break
            _, *samples = map(json.loads, path.read_text(encoding="utf8").splitlines())
            rows.extend(samples)
            if any(
                not improved_in_both_orders(
                    [r for r in samples if r["workload"] == task], args.objective
                )
                for task in workloads
            ):
                break
        scores[trial] = qualify(
            rows, workloads, args.require_mtp, args.ctx, args.objective
        )
    if identity(args.cli, args.model, args.gpu, args.driver, args.ctx, env) != key:
        raise RuntimeError("Inputs changed during tuning")
    good = {k: v for k, v in scores.items() if v is not None}
    profile = dict(
        identity=key,
        scores=scores,
        objective=args.objective,
        winner=max(good, key=good.get, default=None),
        created=datetime.now(UTC).isoformat(),
    )
    filename.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf8")
    print(profile)
    return 0 if good else 2


if __name__ == "__main__":
    sys.exit(main())
