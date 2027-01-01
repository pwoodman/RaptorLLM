"""Run reproducible, serial Vulkan comparisons with a local Raptor CLI and GGUF."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __package__:
    from . import bench_control as control
else:
    import bench_control as control


EDIT_SOURCE = '''import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path


def read_orders(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for line, row in enumerate(reader, start=2):
            shop = row["shop"].strip()
            if not shop:
                raise ValueError(f"missing shop on line {line}")
            try:
                day = date.fromisoformat(row["day"])
                units = int(row["units"])
                cents = int(row["unit_price_cents"])
            except ValueError as error:
                raise ValueError(f"invalid order on line {line}") from error
            if cents < 0 or units < 1:
                raise ValueError(f"invalid amount on line {line}")
            yield shop, day, units, units * cents


def summarize(orders, first_day, last_day):
    totals = defaultdict(lambda: {"orders": 0, "units": 0, "revenue_cents": 0})
    for shop, day, units, amount in orders:
        if first_day <= day <= last_day:
            bucket = totals[shop]
            bucket["orders"] += 1
            bucket["units"] += units
            bucket["revenue_cents"] += amount
    return [{"shop": shop, **totals[shop]} for shop in sorted(totals)]


def write_report(source, destination, first_day, last_day):
    if last_day < first_day:
        raise ValueError("end date must follow start date")
    report = {
        "start": first_day.isoformat(),
        "end": last_day.isoformat(),
        "shops": summarize(read_orders(source), first_day, last_day),
    }
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\\n")
'''


HEADER = '"""Build a daily revenue report from order records."""'


# Classify the task itself. Cached tokens are an independent measurement.
WORKLOADS = {
    "code": "code", "agent": "json", "cli": "tutorial", "website": "walkthrough",
    "audit": "audit", "edit": "edit", "header": "edit", "copy": "copy",
    "python": "code", "rust_edit": "code", "prose": "prose",
    "context32k": "long-context",
}


def prompt(workload):
    if workload == "context32k":
        return ("Ignore the sample text below.\n" + " blue" * (32768 - 768) + "\n\n" + prompt("prose"))
    if workload == "prose":
        return ("Write a short story in five paragraphs about a night-shift train dispatcher "
                "who discovers that the same passenger has left a different postcard each winter. "
                "Use concrete sensory details, dialogue and a quiet ending. Write only the story.")
    if workload == "rust_edit":
        return ("Write a Rust iterator adapter that emits the first item and then every item "
                "whose group key differs from its predecessor. Avoid cloning items. Include tests.")
    if workload == "python":
        return ("Write only a Python function first_marker(path: str, marker: str) -> int | None. "
                "Scan a UTF-8 file one line at a time and return the one-based number of the first "
                "line containing the marker. Return None when absent. Use a context manager. "
                "No Markdown, examples or explanation.")
    if workload == "copy":
        return ("Return only the following Python source verbatim, no Markdown or explanation.\n\n"
                "def read_values(path: str) -> list[str]:\n"
                '    with open(path, "r", encoding="utf-8") as stream:\n'
                "        return stream.read().splitlines()\n")
    if workload in ("edit", "header"):
        change = ("Rename the Python function summarize to summarize_orders at its definition and call."
                  if workload == "edit" else f"Insert this module docstring as the first line, then a blank line.\n{HEADER}")
        return (change + "\nReturn the entire updated file, keeping everything else exactly unchanged including "
                "whitespace. Output Python only, no Markdown or explanation.\n\n" + EDIT_SOURCE)
    if workload == "agent":
        return ("Plan a tool-using agent workflow to reconcile a missing invoice across a ticket, "
                "an orders table and a read-only billing API. Write a detailed JSON array of twelve "
                "steps with tool names, arguments, expected observations and fallback decisions. "
                "Do not call tools or make changes.")
    if workload == "cli":
        return ("Write a terminal tutorial for auditing a local project's disk use on Linux. "
                "Show ten read-only shell commands, each with sample output, an explanation, and "
                "a note about handling spaces in filenames. Do not run the commands.")
    if workload == "website":
        return ("Write a detailed browser walkthrough for finding a train itinerary on a booking site. "
                "Cover date selection, filter chips, changing the destination, comparing fares and "
                "returning to results. Give twelve numbered steps with the visible page state after "
                "each click. Stop before purchasing.")
    if workload == "code":
        return ("Write a detailed tutorial about implementing a thread-safe queue in Rust. "
                "Include an example, a performance discussion and three tests.")
    if workload != "audit":
        raise ValueError(f"Unknown benchmark workload: {workload}")
    # Exercise actual prompt processing with distinct, deterministic input records.
    records = [f"Batch {i}: line {i % 7} produced {80 + i % 19} parts with {i % 5} defects."
               for i in range(100)]
    return "\n".join(records + [
        "Write a detailed audit of the production records above. Explain each step "
        "and give a table with the totals for each line."])


def parse_run(log, expected="vk"):
    loaded = re.search(r"Loaded .* on (.+?) in (\d+) ms", log)
    timing = re.search(
        r"prompt: (\d+) tok \(cache=(\d+)\) ([\d.]+) tok/s \| decode: (\d+) tok ([\d.]+) tok/s"
        r"(?: \| (?:mtp|drafts): (\d+)/(\d+))?", log)
    if not loaded or not timing:
        raise ValueError("CLI did not report a complete run")
    backend, load = loaded.groups()
    if expected == "vk":
        if not re.search(r"vk|vulkan", backend, re.I) or backend.startswith("llama-"):
            raise ValueError(f"Expected Vulkan, got {backend}")
    elif not backend.startswith(expected + " ("):
        raise ValueError(f"Expected {expected}, got {backend}")
    tokens, cached, pp, output, tg, accepted, drafted = timing.groups()
    result = dict(backend=backend, load_ms=int(load), input_tokens=int(tokens),
                  cached=int(cached), prefill=float(pp), output_tokens=int(output),
                  decode=float(tg), accepted=int(accepted or 0), drafted=int(drafted or 0))
    sources = re.search(r"^\[draft-sources\] (.+)$", log, re.M)
    if sources:
        breakdown = json.loads(sources[1])
        for kind in ("native", "lookup", "drive", "other"):
            counts = breakdown[kind]
            if not 0 <= counts["emitted"] <= counts["accepted"] <= counts["proposed"]:
                raise ValueError("Inconsistent draft counts")
        if sum(c["proposed"] for c in breakdown.values()) != result["drafted"]:
            raise ValueError("Draft total does not match source counts")
        if sum(c["accepted"] for c in breakdown.values()) != result["accepted"]:
            raise ValueError("Accepted total does not match source counts")
        result["draft_sources"] = breakdown
        result["native_drafted"] = breakdown["native"]["proposed"]
    else:
        # Pre-breakdown Qwen CLI profiles report lookup (including Drive)
        # separately. An aggregate without a profile is never sufficient.
        legacy = re.search(r"\[mtp-profile\] lookup_drafted=(\d+) .*?drafted=(\d+) ", log)
        if legacy and int(legacy[2]) == result["drafted"] and "qwen4exp" in backend.lower():
            result["native_drafted"] = result["drafted"] - int(legacy[1])
    placement = re.search(
        r"qwen4exp experts: (\d+) layers in VRAM \((\d+) MiB\), (\d+) in host memory "
        r"\((\d+) MiB, (\d+) with a VRAM cache of (\d+) experts\), (\d+) on the CPU", log)
    official = re.fullmatch(r"vulkan \(llama\.cpp (b\d+), (.+), (\d+) host expert layers\)", backend, re.I)
    if official:
        result.update(official_build=official[1], official_device=official[2], cpu_layers=int(official[3]),
                      mtp_attached=bool(re.search(r"^raptor: official llama\.cpp MTP head attached \(", log, re.M)))
    elif placement:
        result.update(zip(("vram_layers", "vram_mib", "host_layers", "host_mib",
                           "cached_layers", "slots", "cpu_layers"), map(int, placement.groups())))
        allocation = re.search(r"qwen4exp layer cache slots: (\[[0-9, ]+\])", log)
        if allocation:
            result["layer_slots"] = json.loads(allocation[1])
        budgets = re.search(r"qwen4exp expert budgets: VRAM (\d+) MiB, host-visible (\d+) MiB", log)
        if budgets:
            result["vram_budget_mib"], result["host_budget_mib"] = map(int, budgets.groups())
        result["mtp_attached"] = "qwen4exp MTP head attached" in log
    if official or placement:
        result["mtp_warnings"] = [line for line in log.splitlines() if any(
            warning in line for warning in ("MTP head not usable", "verify state not allocated",
                                             "verification allocation failed", "MTP disabled"))]
    return result


def selected_gpu(hw):
    match = re.search(r"^\s*\[\d+\] (.+?) \((?:discrete|integrated), .*\) \*\s*$", hw, re.M)
    if not match:
        raise ValueError("Vulkan GPU selection failed. Check the output of raptor-cli hw.")
    return match[1]


def validate_steps(row):
    """Compare an untruncated solo trace to independent CLI totals."""
    runtime = row["runtime"]
    trace = runtime.get("trace")
    if not trace or trace["dropped_steps"] or trace["handoffs"]:
        raise ValueError("Missing, incomplete or interleaved solo trace")
    steps = trace["steps"]
    if sum(s["committed"] for s in steps) + 1 != row["output_tokens"]:
        raise ValueError("Expected first target token plus all step commitments")
    gate = control.ShadowGate()
    remaining = row["limit"] - 1
    for step in steps:
        n, verified, accepted = (step[k] for k in ("proposed", "verified", "accepted"))
        if not (0 <= accepted <= verified <= n and verified - accepted <= 1
                and (not step.get("recycled") or (n == 0 or n == 1 and step["source"] == "lookup"))
                and step["source"] in step["eligible"] and step["active_slots"] == 1
                and (step["source"] in row["draft_sources"] if n else step["source"] == "plain")
                and step["next"] in (None, "bonus", "correction", "target")
                and int(step["next"] is not None) <= step["committed"]
                and 0 <= step["committed"] <= accepted + 1
                and all(math.isfinite(t) and t >= 0 for t in
                        [step["lookup_ms"], step["verify_ms"], step["restore_ms"], *step["position_ms"]])
                and 0 < step["step_ms"] < math.inf):
            raise ValueError("Invalid step observation")
        available = min(remaining, runtime["ctx"] - step["context"])
        step.update(gate.observe(step, available))
        remaining -= step["committed"]
    for source, totals in row["draft_sources"].items():
        group = [s for s in steps if s["source"] == source]
        for key in ("proposed", "accepted", "verify_ms", "restore_ms"):
            if not math.isclose(sum(s[key] for s in group), totals[key], abs_tol=1e-6):
                raise ValueError(f"{source} trace {key} differs from CLI counters")
        if sum(s["committed"] - int(s["next"] is not None) for s in group) != totals["emitted"]:
            raise ValueError("Draft emissions differ from CLI")
    # Keep unconditional proposal volume separate from the conditional denominator.
    runtime["positions"] = {}
    for source in row["draft_sources"]:
        group = [s for s in steps if s["source"] == source]
        if not group:
            continue
        positions = []
        for i in range(max(s["proposed"] for s in group)):
            serial = [s["position_ms"][i] for s in group if len(s["position_ms"]) > i]
            positions.append(dict(position=i + 1, proposed=sum(s["proposed"] > i for s in group),
                                  verified=sum(s["verified"] > i for s in group),
                                  accepted=sum(s["accepted"] > i for s in group),
                                  serial_ms=sum(serial) if serial else None))
        runtime["positions"][source] = positions
    before, middle, after = map(dict, (trace["before_layers"], trace["prefill_layers"], runtime["layers"]))
    if before.keys() != middle.keys() or middle.keys() != after.keys():
        raise ValueError("Cache layer set changed during generation")
    for stage, a, b in (("prefill", before, middle), ("decode", middle, after)):
        layers = {i: {k: b[i][k] - a[i][k] for k in ("hits", "misses", "fill_bytes")} for i in a}
        if any(v < 0 for layer in layers.values() for v in layer.values()):
            raise ValueError("Expert cache reset during measurement")
        runtime[stage + "_cache"] = layers
    if after and runtime.get("expert_cache") != {
        k: sum(layer[k] for layer in after.values()) for k in ("hits", "misses", "fill_bytes")
    }:
        raise ValueError("Cache totals differ from layer counters")

    # Sum elapsed time before dividing. EOG may be accepted without an emission.
    # Preserve plain steps as a cost reference without reporting draft acceptance.
    runtime["efficiency"] = {}
    if any("recycled" in s for s in steps):
        recycled = [s for s in steps if s.get("recycled")]
        runtime["recycling"] = dict(candidates=len(recycled),
                                    proposed=sum(s["proposed"] for s in recycled),
                                    verified=sum(s["verified"] for s in recycled),
                                    accepted=sum(s["accepted"] for s in recycled))
    for source in sorted({s["source"] for s in steps}):
        group = [s for s in steps if s["source"] == source]
        ms = math.fsum(s["step_ms"] for s in group)
        accepted = sum(s["accepted"] for s in group)
        committed = sum(s["committed"] for s in group)
        runtime["efficiency"][source] = dict(
            steps=len(group), step_ms=ms, accepted=accepted, committed=committed,
            accepted_per_step=accepted / len(group) if source != "plain" else None,
            accepted_per_ms=accepted / ms if source != "plain" else None,
            committed_per_ms=committed / ms,
        )


def model_files(model):
    """Identify adjacent split files without exporting directories."""
    match = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", model.name)
    files = [model]
    if match:
        files = [model.with_name(f"{match[1]}-{i:05}-of-{match[2]}.gguf") for i in range(1, int(match[2])+1)]
    return [{"name": p.name, "bytes": p.stat().st_size} for p in files]


@contextmanager
def experiment(args, header):
    """Optional local history. The caller holds the cross-worktree reservation."""
    summary = {}
    if not args.history:
        yield summary
        return
    # Free VRAM in hw changes between calls. Compare stable settings and prompt
    # digests instead. File metadata flags a possible repeat, not weight identity.
    config = {k: v for k, v in header.items() if k != "hardware"}
    config.update(blocks=args.blocks, idle_timeout=args.idle_timeout,
                  workloads=[(w, hashlib.sha256(prompt(w).encode()).hexdigest()) for w in args.workloads])
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    args.history.parent.mkdir(parents=True, exist_ok=True)
    with args.history.open("a+", encoding="utf-8") as log:
        log.seek(0)
        previous = None
        for line in log:
            entry = json.loads(line)
            if not isinstance(entry, dict) or not {"experiment", "status", "report"} <= entry.keys():
                raise ValueError("Expected a benchmark history file")
            if entry["experiment"] == key and entry["status"] in ("passed", "missed"):
                previous = entry
        if previous and not args.repeat_reason:
            raise ValueError(f"Matching experiment {key[:12]} already {previous['status']} "
                             f"({previous['report']}). Review it or supply --repeat-reason.")

        def save(status, **details):
            entry = dict(experiment=key, report=args.out.name, status=status,
                         utc=datetime.now(timezone.utc).isoformat(), **details)
            print(json.dumps(entry, allow_nan=False), file=log, flush=True)

        save("started", config=config, reason=args.repeat_reason)
        try:
            yield summary
        except BaseException as exc:
            save("interrupted", error=type(exc).__name__, **summary)
            raise
        save("missed" if summary["failures"] else "passed", **summary)


def capture_resources(cmd, env):
    if __package__:
        from .win_resources import capture
    else:
        from win_resources import capture
    return capture(cmd, env=env, timeout=600)


def verify_dflash_limits(log, stats, requested, cutoff, trace=None):
    found = re.search(r"DFlash2 proposal limit (\d+), minimum likelihood ([^\s]+)", log)
    if found:
        limit = int(found[1])
        applied = float(found[2])
    else:
        # No override is logged when the requested limit is already
        # the full checkpoint block minus the anchor.
        attached = re.search(r"DFlash-2 drafter attached .*?block=(\d+)", log)
        if not attached or cutoff is not None or requested != int(attached[1]) - 1:
            raise ValueError("No active DFlash2 proposal controls")
        limit, applied = requested, 0.0
    if requested is not None and requested != limit:
        raise ValueError("DFlash2 proposal limit differs from request")
    if not math.isfinite(applied) or abs(applied - (cutoff or 0.0)) > 1e-7:
        raise ValueError("DFlash2 likelihood differs from request")
    # The solo trace groups DFlash under "other". DFlash runs in this
    # harness exclude separate external draft models and native MTP.
    if trace and any(s["source"] in ("other", "dflash") and s["proposed"] > limit for s in trace["steps"]):
        raise ValueError("DFlash2 proposal count outside active bounds in trace")
    if not 0 < stats["proposed"] <= limit * stats["steps"]:
        raise ValueError("DFlash2 proposal count outside active bounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/release/raptor-cli" +
                                                        (".exe" if os.name == "nt" else "")))
    parser.add_argument("--model", type=Path, required=True, help="GGUF or first shard")
    parser.add_argument("--gpu", required=True, help="Vulkan device name substring or index")
    parser.add_argument("--out", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--capture-dir", type=Path, help="New directory for local per-run stdout and stderr")
    parser.add_argument("--history", type=Path, help="Append results and check for repeats in this local JSONL log")
    parser.add_argument("--repeat-reason", type=str.strip, help="Reason for intentionally repeating a logged trial")
    parser.add_argument("--workloads", nargs="+", choices=list(WORKLOADS), default=["code"])
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--q8-kv", action="store_true", help="Use Q8 KV for both variants")
    parser.add_argument("--host-mib", type=int, help="Qwen4 host-visible expert budget shared by both variants")
    parser.add_argument("--drafts", type=int, choices=[1, 2, 3], help="Maximum MTP draft count for both variants")
    parser.add_argument("--idle-timeout", type=int, help="Wait for idle Windows hardware before each run")
    parser.add_argument("--sample-resources", action="store_true",
                        help="Sample Windows process CPU, GPU and memory through loading and generation")
    parser.add_argument("--measure", action="store_true", help="Collect post-generation cache and draft counters")
    parser.add_argument("--step-trace", action="store_true", help="Bounded per-position diagnostics for both arms")
    parser.add_argument("--cache-ceiling", type=int, choices=range(12, 129), metavar="12..128",
                        help="Upper bound for Qwen cached experts per layer in both arms")
    parser.add_argument("--kernel-profile", action="store_true", help="Save separate Vulkan profiling diagnostics")
    variant = parser.add_mutually_exclusive_group()
    trials = control.TRIALS | control.EXPERIMENTS | control.PERF_TRIALS
    variant.add_argument("--trial", choices=sorted(trials))
    variant.add_argument("--cache-priorities", help="Comma-separated layer scores from expert_profile.py for B")
    variant.add_argument("--drive-pack", type=Path, help="Compare Drive off against a specific .raptor on the same CLI")
    parser.add_argument("--driver", help="GPU driver version for a public pack report")
    variant.add_argument("--gtt", type=int, help="Qwen4 host-visible expert budget in MiB for B")
    variant.add_argument("--no-mtp", action="store_true", help="Disable MTP and prompt lookup for B")
    variant.add_argument("--no-row-tiles", action="store_true", help="Disable the row-tiled int8 matvec for B")
    variant.add_argument("--no-coop", action="store_true", help="Disable Vulkan cooperative matrices for B")
    variant.add_argument("--lookup-block", type=int, choices=[64, 128, 256], help="Long greedy verification rows for B")
    parser.add_argument("--require-mtp", action="store_true", help="Fail if a Qwen4 run loses its MTP verifier")
    parser.add_argument("--blocks", type=int, default=1, help="ABBA repetitions per workload")
    parser.add_argument("--dflash-max-proposals", type=int, help="Bound the candidate Vulkan DFlash2 proposal count")
    parser.add_argument("--dflash-min-likely", type=float, help="Stop the candidate DFlash2 selector at this cumulative probability")
    parser.add_argument("--candidate-dflash", type=Path,
                        help="Require this DFlash GGUF and verified proposals on B, disable DFlash on A")
    parser.add_argument("--paired-dflash", action="store_true",
                        help="Compare two builds with the same Vulkan backend and greedy DFlash draft on both")
    parser.add_argument("--isolate-dflash", action="store_true",
                        help="Same binary and GPU backend on A and B. Plain A, verified DFlash2 B.")
    parser.add_argument("--candidate-runtime", type=Path,
                        help="Use a prepared official Vulkan runtime for B only, recording DLL hashes")
    parser.add_argument("--candidate-cli", type=Path, help="Release binary for B, compared with --cli for A")
    parser.add_argument("--plain", action="store_true", help="Disable drafting and lookup on both binaries")
    parser.add_argument("--raw", action="store_true", help="Send the same prompt text without a chat template")
    parser.add_argument("--min-decode-gain", type=float, metavar="PERCENT",
                        help="Require this output speed gain in every adjacent AB and BA pair")
    parser.add_argument("--require-double", action="store_true",
                        help="Fail unless every adjacent AB or BA pair doubles both fresh input and output")
    parser.add_argument("--require-recovery", action="store_true",
                        help="Require at least 95%% of baseline fresh input and output speed in every AB and BA pair")
    args = parser.parse_args()
    if args.sample_resources and sys.platform != "win32":
        parser.error("--sample-resources needs Windows process counters")
    if args.candidate_runtime:
        if (not args.candidate_cli or args.trial or args.drive_pack
                or args.candidate_dflash or args.q8_kv or args.gtt is not None or args.host_mib is not None
                or args.cache_priorities or args.no_coop or args.no_row_tiles or args.drafts or args.lookup_block):
            parser.error("--candidate-runtime needs --candidate-cli without incompatible executor settings")
        args.candidate_runtime = args.candidate_runtime.resolve(strict=True)
        args.measure = True
    limited_dflash = args.dflash_max_proposals is not None or args.dflash_min_likely is not None
    if limited_dflash:
        if not args.candidate_dflash:
            parser.error("DFlash2 controls require --candidate-dflash")
        if args.dflash_max_proposals is not None and args.dflash_max_proposals < 1:
            parser.error("--dflash-max-proposals must be positive")
        if args.dflash_min_likely is not None and not 0 < args.dflash_min_likely <= 1:
            parser.error("--dflash-min-likely must be in (0, 1]")
    if args.paired_dflash and (args.isolate_dflash or not args.candidate_cli or not args.candidate_dflash):
        parser.error("--paired-dflash needs --candidate-cli and --candidate-dflash without --isolate-dflash")
    if args.isolate_dflash:
        if not args.candidate_dflash:
            parser.error("--isolate-dflash needs --candidate-dflash")
        if args.candidate_cli and args.candidate_cli.resolve() != args.cli.resolve():
            parser.error("--isolate-dflash needs the same executable for both arms")
        args.candidate_cli = args.cli
    if args.candidate_dflash:
        # These trials only change target verification kernels. Keep all
        # other draft sources and precision changes out of the comparison.
        verifier = args.trial in ("vk-verify", "vk-verify-q4k")
        if args.require_mtp or args.plain or args.drive_pack or (args.trial and not verifier) or args.drafts is not None:
            parser.error("--candidate-dflash conflicts with other draft trials")
        args.measure = True
    if args.repeat_reason is not None and (not args.history or not args.repeat_reason):
        parser.error("A nonempty --repeat-reason requires --history")
    if args.history and args.history.resolve() == args.out.resolve():
        parser.error("--history and --out must be distinct files")
    if args.cache_priorities is not None:
        scores = args.cache_priorities.split(",")
        if not all(re.fullmatch(r"[0-9]{2,3}", s) and 50 <= int(s) <= 150 for s in scores):
            parser.error("Invalid cache priorities, expected comma-separated scores in 50..150")
    if args.trial == "balance" and args.host_mib is not None:
        parser.error("Explicit host budgets disable automatic placement")
    if args.trial == "depth-yield" and args.plain:
        parser.error("Depth selection requires drafting")
    if args.require_recovery and (not args.candidate_cli or not args.measure or args.idle_timeout is None):
        parser.error("--require-recovery needs --candidate-cli, --measure and --idle-timeout")
    fixed = (args.trial or "").startswith("fixed-")
    if fixed:
        if args.drafts not in (None, 3) or not args.require_mtp:
            parser.error("Fixed-depth comparisons require --require-mtp and reserve three drafts")
        args.drafts = 3
        args.step_trace = True
    if (args.step_trace or args.trial in control.EXPERIMENTS) and (
            args.require_double or args.require_recovery or args.min_decode_gain is not None):
        parser.error("Run performance gates without step instrumentation")
    if args.step_trace and args.trial == "step-trace":
        parser.error("Use --trial step-trace alone for the overhead comparison")
    lookup_trial = args.trial in ("ranked-lookup", "recycle-miss")
    if lookup_trial:
        args.step_trace = True
    if args.step_trace or args.trial == "step-trace":
        args.measure = True
    if args.trial == "vk-sparse-bt4":
        args.measure = True
    if args.plain and (lookup_trial or args.require_mtp or args.no_mtp
                       or args.drafts or args.lookup_block or args.drive_pack):
        parser.error("--plain conflicts with speculation options")
    gain = args.min_decode_gain
    if gain is not None and (not math.isfinite(gain) or gain < 0):
        parser.error("--min-decode-gain requires a finite, nonnegative percentage")
    if args.kernel_profile and (args.require_double or args.require_recovery or gain is not None):
        parser.error("Serialized kernel profiling cannot be used for throughput targets")
    if args.idle_timeout is not None and args.idle_timeout < 0:
        parser.error("Idle timeout must be non-negative")
    if "context32k" in args.workloads and args.ctx < 32768:
        parser.error("The context32k workload requires a context of at least 32,768 tokens")
    if args.require_mtp and args.no_mtp:
        parser.error("--require-mtp conflicts with --no-mtp")
    if gain is not None and not (args.candidate_cli or args.candidate_dflash or args.drive_pack or args.gtt is not None
                                 or args.trial or args.cache_priorities or args.no_mtp or args.no_row_tiles or args.no_coop or args.lookup_block):
        parser.error("--min-decode-gain needs a candidate binary or B settings")
    if (args.tokens <= 0 or args.blocks <= 0 or args.ctx <= args.tokens
            or any(n is not None and n < 0 for n in (args.gtt, args.host_mib))):
        parser.error("Invalid context, generation limit, block count or memory budget")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("RAPTOR_")}
    common = {}
    if args.step_trace:
        common["RAPTOR_STEP_TRACE"] = "1"
    if args.cache_ceiling:
        common["RAPTOR_CACHE_CEILING"] = str(args.cache_ceiling)
    if args.plain:
        common.update(RAPTOR_DISABLE_MTP="1", RAPTOR_PROMPT_LOOKUP="0", RAPTOR_DRAFT="off",
                      RAPTOR_SELF_DRAFT="0", RAPTOR_ZAYA_DRAFT="0", RAPTOR_DFLASH="0")
    if args.q8_kv:
        common["RAPTOR_KV_QUANT"] = "q8"
    if args.host_mib is not None:
        common["RAPTOR_QWEN4_GTT_EXPERTS_MB"] = str(args.host_mib)
    if args.drafts is not None:
        common["RAPTOR_MTP_DRAFTS"] = str(args.drafts)
    if args.require_mtp:
        env["RAPTOR_MTP_PROFILE"] = "1"
    if args.measure:
        env["RAPTOR_MEASURE"] = "1"
    if args.kernel_profile:
        env["RAPTOR_GPU_PROFILE"] = "1"
    env.update(common)
    cli = [str(args.cli.resolve(strict=True)), "--gpu", args.gpu]
    # Both hardware probes start the CLI and enumerate devices. Keep them
    # out of another run's timing and post-request contention sample.
    with control.reservation(args.idle_timeout or 0):
        hardware = subprocess.run(cli + ["hw"], capture_output=True, env=env, check=True, timeout=60)
        hw = hardware.stdout.decode(errors="replace")
        print(hw, flush=True)
        device = selected_gpu(hw)
        candidate = cli
        candidate_hash = None
        if args.candidate_cli:
            candidate = [str(args.candidate_cli.resolve(strict=True)), *cli[1:]]
            candidate_hash = hashlib.sha256(args.candidate_cli.read_bytes()).hexdigest()
            probe = subprocess.run(candidate + ["hw"], capture_output=True, env=env, check=True, timeout=60)
            if selected_gpu(probe.stdout.decode(errors="replace")) != device:
                raise ValueError("Benchmark binaries selected different GPUs")
    overrides = {}
    metadata = {}
    if args.sample_resources:
        metadata["sample_resources"] = "windows-process"
    for arm, executable in [("control", args.cli), ("candidate", args.candidate_cli)]:
        if executable:
            library = executable.resolve().with_name("raptor_blood.dll")
            if library.is_file():
                metadata[f"{arm}_blood_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
    if args.candidate_runtime:
        libraries = ("ggml-base", "ggml-cpu-haswell", "ggml-vulkan", "ggml", "libomp", "llama", "raptor-stock")
        metadata["official_sha256"] = {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in (args.candidate_runtime / (name + ".dll") for name in libraries)
        }
    if args.candidate_dflash:
        draft = args.candidate_dflash.resolve(strict=True)
        with draft.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        metadata.update(dflash=dict(file=draft.name, bytes=draft.stat().st_size, sha256=digest),
                        variant_a={"RAPTOR_DFLASH": "0"})
        overrides.update(RAPTOR_DFLASH="1", RAPTOR_DFLASH_SAMPLING="greedy")
        if args.paired_dflash:
            metadata["paired_dflash"] = True
            metadata["variant_a"] = overrides.copy()
        if args.dflash_max_proposals is not None:
            overrides["RAPTOR_DFLASH_MAX_PROPOSALS"] = str(args.dflash_max_proposals)
        if args.dflash_min_likely is not None:
            overrides["RAPTOR_DFLASH_MIN_LIKELY"] = str(args.dflash_min_likely)
        env.update(metadata["variant_a"])
    if args.trial:
        overrides.update(trials[args.trial])
        metadata["trial"] = args.trial
        if lookup_trial:
            # Freeze the original recency-only control even on default-on builds.
            metadata["variant_a"] = {"RAPTOR_RECYCLE_MISS": "0"}
            env.update(metadata["variant_a"])
    if args.kernel_profile:
        metadata["kernel_profile"] = True
    if args.drive_pack:
        digest = hashlib.sha256(args.cli.read_bytes()).hexdigest()
        if candidate_hash and candidate_hash != digest:
            parser.error("Pack comparisons require the same executable")
        candidate_hash = digest
        metadata = dict(pack_sha256=hashlib.sha256(args.drive_pack.read_bytes()).hexdigest(),
                         driver=args.driver, variant_a={"RAPTOR_DRAFT": "off"})
        env.update(RAPTOR_DRAFT="off", RAPTOR_MTP_PROFILE="1")
        overrides["RAPTOR_DRAFT"] = "on"
    if args.cache_priorities:
        overrides["RAPTOR_CACHE_PRIORITIES"] = args.cache_priorities
    if args.gtt is not None:
        overrides["RAPTOR_QWEN4_GTT_EXPERTS_MB"] = str(args.gtt)
    if args.no_mtp:
        overrides["RAPTOR_DISABLE_MTP"] = "1"
        overrides["RAPTOR_PROMPT_LOOKUP"] = "0"
    if args.no_row_tiles:
        overrides["RAPTOR_QMV_ROWS"] = "0"
    if args.no_coop:
        overrides["RAPTOR_VK_COOP"] = "0"
    if args.lookup_block:
        overrides["RAPTOR_LOOKUP_BLOCK"] = str(args.lookup_block)
        env["RAPTOR_MTP_PROFILE"] = "1"
    model = args.model.resolve(strict=True)
    paired = bool(args.candidate_cli or overrides)
    if args.plain:
        metadata.update(plain=True, backend="vk", temperature=0, thinking=False, kv="q8" if args.q8_kv else "auto")
    if args.raw:
        metadata["raw"] = True
    if not args.drive_pack and args.driver:
        metadata["driver"] = args.driver
    if gain is not None:
        metadata["min_decode_gain_percent"] = gain
    if args.require_recovery:
        metadata["recovery_min_baseline_fraction"] = 0.95
    if args.require_double and not paired:
        parser.error("--require-double needs a candidate binary or B settings")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    control_backend = "vk"
    if args.isolate_dflash:
        metadata["isolate_dflash"] = True
        metadata["control_plain"] = True
    header = dict(model=model.name, shards=model_files(model), gpu=device, measure=args.measure,
                  split="regression", require_mtp=args.require_mtp, hardware="\n".join(line for line in hw.splitlines() if "binary_present=" not in line),
                  context=args.ctx, flags={"backend": control_backend, "temperature": 0, "thinking": False},
                  tokens=args.tokens, common=common, variant_b=overrides, seed=42,
                  cli_sha256=hashlib.sha256(args.cli.read_bytes()).hexdigest(),
                  candidate_sha256=candidate_hash, require_double=args.require_double, **metadata)
    with (control.reservation(args.idle_timeout or 0), experiment(args, header) as summary,
          args.out.open("x", encoding="utf-8") as f,
          TemporaryDirectory(prefix="raptor-benchmark-prompts-") as prompt_dir):
        def record(row):
            print(json.dumps(row), file=f, flush=True)

        record(header)
        if args.capture_dir:
            args.capture_dir.mkdir(parents=True, exist_ok=False)
        summary["medians"] = []
        failures = summary["failures"] = []
        request_id = 0
        for workload in args.workloads:
            rows = []
            text = prompt(workload)
            prompt_hash = hashlib.sha256(text.encode()).hexdigest()
            prompt_args = ["--prompt", text]
            if workload == "context32k":
                prompt_file = Path(prompt_dir) / "context32k.txt"
                prompt_file.write_bytes(text.encode())
                prompt_args = ["--prompt-file", str(prompt_file)]
            for variant in ("ABBA" if paired else "AA") * args.blocks:
                binary = candidate if variant == "B" else cli
                backend = control_backend
                cmd = binary + ["run", "--model", str(model), "--backend", backend, "--raw" if args.raw else "--no-think",
                             "--temp", "0", "--seed", "42", "--max-ctx", str(args.ctx),
                             "--max-tokens", str(args.tokens)] + prompt_args
                if args.isolate_dflash and variant == "A":
                    cmd.append("--plain")
                if args.candidate_dflash and (args.paired_dflash or variant == "B"):
                    cmd.extend(["--dflash-model", str(draft)])
                if args.drive_pack and variant == "B":
                    cmd.extend(["--drive-pack", str(args.drive_pack)])
                sensors = control.idle(args.idle_timeout) if args.idle_timeout is not None else None
                started_utc = datetime.now(timezone.utc).isoformat()
                start = time.monotonic()
                run_env = env | (overrides if variant == "B" else {})
                if variant == "B" and args.candidate_runtime:
                    run_env["RAPTOR_STOCK_DIR"] = str(args.candidate_runtime)
                if args.sample_resources:
                    proc, resources = capture_resources(cmd, run_env)
                else:
                    proc = subprocess.run(cmd, capture_output=True, timeout=600, env=run_env)
                wall_s = round(time.monotonic() - start, 3)
                finished_utc = datetime.now(timezone.utc).isoformat()
                if args.capture_dir:
                    stem = f"{request_id + 1:03d}-{workload}-{variant}"
                    (args.capture_dir / f"{stem}.out").write_bytes(proc.stdout)
                    (args.capture_dir / f"{stem}.log").write_bytes(proc.stderr)
                log = proc.stderr.decode(errors="replace")
                try:
                    proc.check_returncode()
                    row = parse_run(log, backend)
                    if args.sample_resources:
                        row["resources"] = resources
                    if args.candidate_runtime and variant == "B" and row.get("official_device", "").casefold() != device.casefold():
                        raise ValueError("Official runtime missing or selected a different accelerator")
                    if args.trial == "vk-sparse-bt4":
                        enabled = "sparse attention trial uses four keys per wave tile" in log
                        if "qwen4exp" not in row["backend"] or enabled != (variant == "B"):
                            raise ValueError("Expected the Qwen4 Vulkan Q4 sparse tile for the selected arm")
                    if variant == "B" and args.cache_priorities:
                        sizes = row.get("layer_slots", [])
                        if len(sizes) != len(scores) or len(set(sizes) - {0}) < 2:
                            raise ValueError("No unequal layer allocation observed on the candidate")
                except (ValueError, subprocess.CalledProcessError):
                    print(log[-2500:], file=sys.stderr)
                    raise
                request_id += 1
                row.update(workload=workload, regime=WORKLOADS[workload],
                           overlap="high" if workload in ("copy", "edit", "header") else "fresh",
                           variant=variant, request_id=request_id, order=len(rows), limit=args.tokens,
                           prompt_sha256=prompt_hash,
                           started_utc=started_utc, finished_utc=finished_utc, wall_s=wall_s,
                           stdout_sha256=hashlib.sha256(proc.stdout).hexdigest())
                if sensors:
                    row["before"] = sensors
                    row["after"] = control.sample()
                    row["contended"] = (row["after"]["cpu"] > 55 or row["after"]["gpu"] > 50
                                        or bool(row["after"].get("other_runners")))
                    if row["contended"]:
                        print(f"{workload}: load detected after {variant}, repeat this block", file=sys.stderr)
                        failures.append(f"{workload} request {request_id} contended")
                if args.measure:
                    measured = re.search(r"^\[runtime-measure\] (.+)$", log, re.M)
                    if not measured:
                        raise ValueError("Missing requested runtime measurements")
                    row["runtime"] = json.loads(measured[1])
                    if args.isolate_dflash and variant == "A" and row["drafted"]:
                        raise ValueError("Control unexpectedly drafted tokens")
                    if args.candidate_dflash:
                        attached = bool(re.search(r"DFlash(?:-2)? drafter attached", log))
                        proposals = row["runtime"].get("drafting", {}).get("dflash", {}).get("proposed", 0)
                        expected = args.paired_dflash or variant == "B"
                        if (attached != expected or (proposals > 0) != expected
                                or re.search(r"dflash (?:draft|inject) failed", log, re.I)):
                            raise ValueError("Unexpected DFlash attachment, failure or missing verified proposals")
                        if limited_dflash and variant == "B":
                            verify_dflash_limits(log, row["runtime"]["drafting"]["dflash"],
                                                 args.dflash_max_proposals, args.dflash_min_likely, row["runtime"].get("trace"))
                    if row["runtime"]["dropped"]:
                        raise ValueError("Unexpected prompt trimming")
                    if args.step_trace or (args.trial == "step-trace" and variant == "B"):
                        validate_steps(row)
                        print(workload, variant, "per-source efficiency", row["runtime"]["efficiency"], flush=True)
                        if args.trial == "recycle-miss":
                            counts = row["runtime"].get("recycling")
                            if variant == "B" and counts is None:
                                raise ValueError("Candidate did not report recycling diagnostics")
                            if variant == "A" and counts and counts["candidates"]:
                                raise ValueError("Recycling active on control")
                            print(workload, variant, "recycling", counts, flush=True)
                        if fixed and variant == "B":
                            depths = [s["proposed"] for s in row["runtime"]["trace"]["steps"] if s["source"] == "native"]
                            if max(depths, default=0) != int(args.trial[-1]):
                                raise ValueError("Requested fixed depth not observed")
                if args.kernel_profile:
                    if "raptor GPU profile (dispatches serialized)" not in log:
                        raise ValueError("No Vulkan timestamp report was returned")
                    # Keep only kernel timings, without model or personal paths.
                    name = f"{args.out.name}.{workload}.{len(rows)}.profile"
                    args.out.with_name(name).write_text(log[log.index("raptor GPU profile (dispatches serialized)"):], encoding="utf-8")
                if args.drive_pack:
                    counter = re.search(r"\[raptor-drive\] accepted=(\d+)/(\d+)", log)
                    if variant == "B":
                        if not counter or "[raptor-drive] pack=" + metadata["pack_sha256"] not in log:
                            raise ValueError("Pack was not active or its hash changed")
                        row.update(drive_accepted=int(counter[1]), drive_proposed=int(counter[2]))
                    elif counter:
                        raise ValueError("Drive unexpectedly enabled for the control")
                if workload == "copy":
                    row["correct_copy"] = proc.stdout.decode().replace("\r\n", "\n").strip() == prompt("copy").split("\n\n", 1)[1].strip()
                    if not row["correct_copy"]:
                        failures.append(f"{workload} request {request_id} incorrect copy")
                if not proc.stdout.strip() or row["cached"] or row["output_tokens"] <= 0:
                    raise ValueError("Empty answer or unexpected prompt cache hit")
                if (args.gtt is not None or args.host_mib is not None) and "host_mib" not in row:
                    raise ValueError("GTT test requires Qwen4 placement diagnostics")
                if row["prefill"] <= 0 or row["decode"] <= 0:
                    raise ValueError("Expected positive throughput in both phases")
                if (args.require_double or args.require_recovery or gain is not None) and row["output_tokens"] != args.tokens:
                    raise ValueError("Decode target requires a complete timed generation")
                if args.plain and (row["accepted"] or row["drafted"] or "MTP head attached" in log
                                   or "[raptor-drive] pack=" in log or "[raptor-drive] accepted=" in log):
                    raise ValueError("Unexpected speculation in plain decode")
                if args.no_mtp and (row["drafted"] > 0) != (variant == "A"):
                    raise ValueError("Expected active MTP for A and no drafts for B")
                if args.lookup_block:
                    row["blocks"] = re.findall(r"\[mtp-profile\] block accepted=(\d+/\d+)", log)
                    if workload in ("edit", "header") and variant == "B" and not row["blocks"]:
                        print(f"{workload}: no long matches were verified", file=sys.stderr)
                        failures.append(f"{workload} request {request_id} no verified blocks")
                if workload in ("edit", "header"):
                    answer = proc.stdout.decode().replace("\r\n", "\n").strip()
                    expected = (EDIT_SOURCE.replace("summarize(", "summarize_orders(")
                                if workload == "edit" else HEADER + "\n\n" + EDIT_SOURCE)
                    row["correct_edit"] = answer == expected.strip()
                    if not row["correct_edit"]:
                        print(f"{workload}: output does not match the requested edit", file=sys.stderr)
                        failures.append(f"{workload} request {request_id} incorrect edit")
                record(row)
                print({k: v for k, v in row.items() if k != "runtime"}, flush=True)
                if args.require_mtp and not (row.get("mtp_attached") and row.get("native_drafted", 0) > 0 and not row["mtp_warnings"]):
                    raise ValueError("Qwen4 MTP head or verifier unavailable, or no tokens drafted")
                rows.append(row)
            for v in sorted({r["variant"] for r in rows}):
                group = [r for r in rows if r["variant"] == v]
                medians = {k: statistics.median(r[k] for r in group)
                           for k in ("load_ms", "prefill", "decode", "wall_s")}
                print(workload, v, "medians", medians)
                summary["medians"].append(dict(workload=workload, variant=v, **medians))
            # The hash covers the user's text. A chat template can also
            # interpolate the UTC date before the first token is evaluated.
            if not args.raw and len({r[k][:10] for r in rows for k in ("started_utc", "finished_utc")}) > 1:
                print(f"{workload}: UTC date changed during comparison. Check date-dependent chat templates.", file=sys.stderr)
            if len({(r["input_tokens"], r["output_tokens"], r["stdout_sha256"]) for r in rows}) != 1:
                print(f"{workload}: greedy output or token counts differed", file=sys.stderr)
                failures.append(f"{workload} output or token count mismatch")
            if args.trial == "vk-sparse-bt4":
                placement = {
                    (r["vram_layers"], r["host_layers"], r["cpu_layers"], r["slots"], r["runtime"]["capacity"],
                     r["runtime"]["draft_memory"]["verify_device_bytes"])
                    for r in rows
                }
                if len(placement) != 1:
                    failures.append(f"{workload} sparse trial placement or verifier allocation changed")
            if lookup_trial and not any(
                    r["variant"] == "B" and "lookup" in s["eligible"]
                    for r in rows for s in r["runtime"]["trace"]["steps"]):
                raise ValueError("Lookup unavailable on candidate")
            if args.trial == "recycle-miss" and not any(
                    r["runtime"]["recycling"]["verified"] for r in rows if r["variant"] == "B"):
                print(f"{workload}: no recycled tokens reached verification", file=sys.stderr)
                failures.append(f"{workload} no verified recycling candidates")
            for key in ("token_sha256", "text_sha256"):
                observed = {r["runtime"][key] for r in rows if key in r.get("runtime", {})}
                if len(observed) > 1:
                    print(f"{workload}: {key} differed", file=sys.stderr)
                    failures.append(f"{workload} {key} mismatch")
            if fixed:
                placements = {(r["vram_layers"], r["host_layers"], r["cpu_layers"], r["slots"],
                               tuple(i for i, _ in r["runtime"]["layers"]), r["runtime"]["kv"],
                               r["runtime"]["draft_memory"]["verify_device_bytes"]) for r in rows}
                if len(placements) != 1:
                    print(f"{workload}: unmatched placement or verifier reservation", file=sys.stderr)
                    failures.append(f"{workload} different placement or reservation")
            if paired:
                for metric in ("prefill", "decode"):
                    print(workload, metric, "paired", control.paired(rows, metric))
            if args.require_double or args.require_recovery or gain is not None:
                for i in range(0, len(rows), 2):
                    a, b = sorted(rows[i:i + 2], key=lambda row: row["variant"])
                    if gain is not None:
                        before, after = a["decode"], b["decode"]
                        if before <= 0 or after * 100 < before * (100 + gain):
                            print(f"{workload} pair {i // 2 + 1} decode below +{gain:g}% "
                                  f"({before} -> {after} tok/s)", file=sys.stderr)
                            failures.append(f"{workload} pair {i // 2 + 1} decode below +{gain:g}%")
                    for metric in ("prefill", "decode"):
                        if args.require_recovery and b[metric] < 0.95 * a[metric]:
                            print(f"{workload} pair {i // 2 + 1} {metric} below 95% of baseline "
                                  f"({a[metric]} -> {b[metric]} tok/s)", file=sys.stderr)
                            failures.append(f"{workload} pair {i // 2 + 1} {metric} below recovery gate")
                        if args.require_double and b[metric] < 2 * a[metric]:
                            print(f"{workload} pair {i // 2 + 1} {metric} below 2x "
                                  f"({a[metric]} -> {b[metric]} tok/s)", file=sys.stderr)
                            failures.append(f"{workload} pair {i // 2 + 1} {metric} below 2x")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
