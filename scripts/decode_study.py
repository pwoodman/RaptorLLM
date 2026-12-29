"""Run a plain Vulkan diagnostic on two independent prompts and a long audit."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


if __package__:
    from .bench_control import reservation
    from .gpu_bench import LEGACY_ENV_PREFIX
else:
    from bench_control import reservation
    from gpu_bench import LEGACY_ENV_PREFIX


PAIR = [
    "Write a detailed tutorial about implementing a thread-safe queue in Rust. Include an example, "
    "a performance discussion and three tests.",
    "Plan a tool-using agent workflow to reconcile a missing invoice across a ticket, an orders table "
    "and a read-only billing API. Write a detailed JSON array of twelve steps with tool names, arguments, "
    "expected observations and fallback decisions. Do not call tools or make changes.",
]


def audit(batches):
    return ["".join(f"Batch {i}: line {i % 7} produced {80 + i % 19} parts with {i % 5} defects.\n"
                    for i in range(batches))
            + "Write a detailed audit of the production records above. Explain each step and give a table "
            "with the totals for each line."]


def summarize(report, rows, tokens, requests):
    header, *groups = report
    if (header["rows"] != rows or header["tokens"] != tokens or len(groups) * rows != requests
            or "vulkan" not in header["backend"].lower()):
        raise ValueError("incomplete or unexpected study")
    seconds = 0.0
    hashes, cached, lengths = [], [], []
    for group in groups:
        if not math.isfinite(group["seconds"]) or group["seconds"] <= 0:
            raise ValueError("invalid duration")
        seconds += group["seconds"]
        for values, name in [(hashes, "token_hashes"), (cached, "cached_tokens"), (lengths, "prompt_lengths")]:
            if len(group[name]) != rows:
                raise ValueError(f"wrong row count in {name}")
            values.extend(group[name])
    if any(cached):
        raise ValueError("prompt reused KV")
    if any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in hashes):
        raise ValueError("invalid output digest")
    return dict(header, hashes=hashes, cached=cached, lengths=lengths, seconds=seconds,
                aggregate_tps=tokens * requests / seconds, groups=groups)


def compare(solo, shared):
    for key in ("model", "backend", "kv", "ctx", "lengths", "tokens", "hashes"):
        if solo[key] != shared[key]:
            raise ValueError(f"comparison disagrees on {key}")
    return 100 * (shared["aggregate_tps"] / solo["aggregate_tps"] - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--long-tokens", type=int, default=256)
    parser.add_argument("--batches", type=int, default=100)
    args = parser.parse_args()
    results = {"exe_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest()}
    env = {k: v for k, v in os.environ.items()
           if k.upper() == "RAPTOR_GPU" or not k.upper().startswith(("RAPTOR_", LEGACY_ENV_PREFIX))}
    with reservation(), tempfile.TemporaryDirectory() as td, args.out.open("x", encoding="utf8") as out:
        prompts = Path(td) / "prompts.json"
        try:
            for label, texts, rows, n in [("solo", PAIR, 1, args.tokens), ("shared", PAIR, 2, args.tokens),
                                          ("long", audit(args.batches), 1, args.long_tokens)]:
                data = json.dumps(texts).encode()
                prompts.write_bytes(data)
                raw = subprocess.check_output([str(args.exe.resolve()), "--model", str(args.model),
                                               "--prompts", str(prompts), "--ctx", str(args.ctx),
                                               "--rows", str(rows), "--tokens", str(n)], env=env)
                report = summarize([json.loads(line) for line in raw.splitlines()], rows, n, len(texts))
                report["input_sha256"] = hashlib.sha256(data).hexdigest()
                results[label] = report
                print(label, round(report["aggregate_tps"], 2), "tokens/s, cached", report["cached"])
            results["combined_gain_pct"] = compare(results["solo"], results["shared"])
            print("combined throughput change", round(results["combined_gain_pct"], 2), "%")
        finally:
            json.dump(results, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
