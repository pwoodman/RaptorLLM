#!/usr/bin/env python3
"""Run identical Vulkan depth probes and compare next-token predictions across KV layouts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

if __package__:
    from .kv_blood import calculate
else:
    from kv_blood import calculate


def metrics(ref, candidate, *, blood=None):
    """Score the full-vocabulary NLL from depth-probe, independent of the top-200 cutoff."""
    if blood:
        return calculate(blood, dict(reference=ref, candidate=candidate), "metrics")
    if ref["tokens"] != candidate["tokens"]:
        raise ValueError("input tokens differ")
    a, b = ref["probes"], candidate["probes"]
    if not a or [p["pos"] for p in a] != [p["pos"] for p in b]:
        raise ValueError("probe positions differ or are empty")
    loss = statistics.fmean(p["nll"] for p in b)
    delta = loss - statistics.fmean(p["nll"] for p in a)
    if not math.isfinite(loss) or not math.isfinite(delta):
        raise ValueError("non-finite loss")
    correct = sum(p["top"][0][0] == ref["tokens"][p["pos"] + 1] for p in b)
    agree = sum(p["top"][0][0] == q["top"][0][0] for p, q in zip(a, b))
    return dict(n=len(b), mean_nll=loss, ppl_change_pct=100 * math.expm1(delta),
                correct=correct, agree=agree)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blood", type=Path, help="Compiled Blood KV tool for scoring probes")
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--depths", default="256,1024,2048,4096")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--modes", nargs="+",
                    choices=["auto", "q8", "k8v4", "hk8v4", "q4", "hq4", "hk4v2",
                             "tq3v2", "tq3", "tq4nc", "hq8", "fib3", "f16"],
                    default=["q8", "auto", "f16", "hq8", "tq4nc", "fib3", "tq3v2"],
                    help="First layout is the reference. Use auto to test the engine default.")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    info = dict(model=args.model.name, depths=args.depths, steps=args.steps,
                prompt_sha256=hashlib.sha256(args.prompt_file.read_bytes()).hexdigest(),
                cli_sha256=hashlib.sha256(args.cli.read_bytes()).hexdigest(),
                reference=args.modes[0], results={})
    ref = None
    for layout in args.modes:
        path = args.out / f"{layout}.json"
        env = os.environ.copy()
        if layout == "auto":
            env.pop("RAPTOR_KV_QUANT", None)
        else:
            env["RAPTOR_KV_QUANT"] = layout
        subprocess.run([args.cli.resolve(), "depth-probe", "--backend", "vk", "--model", args.model,
                        "--prompt-file", args.prompt_file, "--steps", str(args.steps),
                        "--depths", args.depths, "--out", path],
                       env=env, check=True)
        data = json.loads(path.read_bytes())
        if ref is None:
            ref = data
        info["results"][layout] = metrics(ref, data, blood=args.blood)
        print(layout, info["results"][layout], flush=True)
    (args.out / "summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
