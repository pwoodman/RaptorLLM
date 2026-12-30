"""Compare placement policies on a local GGUF. Report settings without changing user defaults."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

if __package__:
    from . import bench_control
    from .gpu_bench import LEGACY_ENV_PREFIX, parse_run, prompt, selected_gpu
else:
    import bench_control
    from gpu_bench import LEGACY_ENV_PREFIX, parse_run, prompt, selected_gpu


def candidates(row, *, balance=False):
    # The engine has already inspected tensor shapes, KV/scratch and the live heap.
    # Never force a CPU test on a fully resident model or an unknown executor.
    if "host_layers" in row:
        if row["host_layers"] == 0 and row["cpu_layers"] == 0:
            return {}
        plans = {
            "host_gpu": {"RAPTOR_EXPERT_CACHE": "0"},
            "cpu_overflow": {"RAPTOR_QWEN4_GTT_EXPERTS_MB": "0"},
        }
        # An automatic alternative keeps one additional host layer only
        # when the planner can gain a whole routing group per cached layer.
        if (balance and row.get("slots") and row["host_layers"] and row.get("vram_layers", 0)
                and not row["cpu_layers"]):
            plans["balance"] = {"RAPTOR_CACHE_BALANCE": "1"}
        # Also probe keeping roughly two more layers in RAM for a larger
        # expert cache, but only within the host budget reported by the loader.
        layers, mib = row["host_layers"], row.get("host_mib", 0)
        if layers and mib and row.get("slots") and row.get("vram_layers", 0) > 2:
            budget = mib + (2 * mib + layers - 1) // layers
            if budget <= row.get("host_budget_mib", 0):
                plans["more_cache"] = {"RAPTOR_QWEN4_GTT_EXPERTS_MB": str(budget)}
        return plans
    if row.get("dense_spill"):
        return {"host_gpu": {"RAPTOR_CPU_FFN": "0"}, "split_ffn": {"RAPTOR_CPU_FFN": "1"}}
    return {}


def choose(rows, workloads, repeats):
    """Require stable text, an improvement in both phases and no regression on either workload."""
    def samples(name, work):
        return [r for r in rows if r["policy"] == name and r["work"] == work]

    def valid(group):
        return len(group) == repeats and all(
            not r.get("error") and not r["cached"] and not r.get("mtp_warnings")
            and r["prefill"] > 0 and r["decode"] > 0 for r in group
        )

    def key(r):
        return r["input_tokens"], r["output_tokens"], r["sha256"], r.get("mtp_attached")

    scores = {}
    for name in sorted({r["policy"] for r in rows} - {"auto"}):
        ratios = []
        for work in workloads:
            a, b = samples("auto", work), samples(name, work)
            if not valid(a) or not valid(b) or len({key(r) for r in a + b}) != 1:
                break
            # Unsupported devices and fully fitting plans silently retain
            # the baseline. Never select a no-op based on timing noise.
            if name == "balance" and not all(
                x.get("host_layers", 0) > 0 and y.get("host_layers") == x["host_layers"] + 1
                and y.get("cpu_layers") == 0 and y.get("slots", 0) > x.get("slots", 0)
                for x, y in zip(a, b)
            ):
                break
            for metric in ("prefill", "decode"):
                ratios.append(statistics.median(r[metric] for r in b) /
                              statistics.median(r[metric] for r in a))
        else:
            scores[name] = min(ratios)
    winner = max(scores, key=scores.get, default="auto")
    return (winner if scores.get(winner, 0) >= 1.05 else "auto"), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/release/raptor-cli" +
                                                        (".exe" if os.name == "nt" else "")))
    parser.add_argument("--model", type=Path, required=True, help="Local GGUF or first shard")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON report")
    parser.add_argument("--balance", action="store_true", help="Also probe the experimental Qwen cache balance policy")
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--workloads", nargs="+", choices=["code", "audit"], default=["code", "audit"])
    args = parser.parse_args()
    if args.tokens < 32 or args.ctx <= args.tokens or args.out.exists():
        parser.error("Need at least 32 output tokens, a larger context and an unused report path")
    with bench_control.reservation():
        calibrate(args)


def calibrate(args):
    model = args.model.resolve(strict=True)
    cli = [str(args.cli.resolve(strict=True)), "--gpu", args.gpu]
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("RAPTOR_", LEGACY_ENV_PREFIX))}
    hw = subprocess.run(cli + ["hw"], capture_output=True, env=env, check=True, timeout=60)
    gpu = selected_gpu(hw.stdout.decode(errors="replace"))
    rows, policies = [], {"auto": {}}

    def run(policy, work):
        command = cli + ["run", "--model", str(model), "--backend", "vk", "--no-think",
                         "--temp", "0", "--seed", "42", "--max-ctx", str(args.ctx),
                         "--max-tokens", str(args.tokens), "--prompt", prompt(work)]
        try:
            p = subprocess.run(command, env=env | policies[policy], capture_output=True, timeout=600)
            log = p.stderr.decode(errors="replace")
            if p.returncode or not p.stdout.strip():
                raise ValueError(log[-500:] or "Empty answer")
            row = parse_run(log)
            if row["cached"] or row["output_tokens"] < 32 or row.get("mtp_warnings"):
                raise ValueError("Cache hit, short generation or verifier failure")
            row["dense_spill"] = "weights exceed free VRAM:" in log
            row["sha256"] = hashlib.sha256(p.stdout).hexdigest()
            print(policy, work, row["prefill"], row["decode"], flush=True)
        except (ValueError, subprocess.TimeoutExpired) as e:
            if policy == "auto":
                raise
            row = {"error": str(e)[:500]}
            print(policy, work, "excluded", str(e)[:200], file=sys.stderr)
        rows.append(dict(row, policy=policy, work=work))

    workloads = list(dict.fromkeys(args.workloads))
    run("auto", workloads[0])
    policies.update(candidates(rows[0], balance=args.balance))
    if len(policies) > 1:
        for index, work in enumerate(workloads):
            order = list(policies) + list(reversed(policies))
            for policy in order[1 if index == 0 else 0:]:
                run(policy, work)
    winner, scores = choose(rows, workloads, 2)
    report = dict(gpu=gpu, model=model.name, ctx=args.ctx, tokens=args.tokens,
                  cli_sha256=hashlib.sha256(args.cli.read_bytes()).hexdigest(), policies=policies,
                  measured=rows, minimum_median_ratios=scores, selected=winner, settings=policies[winner])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if len(policies) == 1:
        print("No supported overflow detected. No CPU trial.")
    print("Selected", winner, policies[winner])


if __name__ == "__main__":
    main()
