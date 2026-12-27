"""Run reproducible, serial Vulkan comparisons with a local Raptor CLI and GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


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


def prompt(workload):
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
    if workload == "code":
        return ("Write a detailed tutorial about implementing a thread-safe queue in Rust. "
                "Include an example, a performance discussion and three tests.")
    # Exercise actual prompt processing with distinct, deterministic input records.
    records = [f"Batch {i}: line {i % 7} produced {80 + i % 19} parts with {i % 5} defects."
               for i in range(100)]
    return "\n".join(records + [
        "Write a detailed audit of the production records above. Explain each step "
        "and give a table with the totals for each line."])


def parse_run(log):
    loaded = re.search(r"Loaded .* on (.+?) in (\d+) ms", log)
    timing = re.search(
        r"prompt: (\d+) tok \(cache=(\d+)\) ([\d.]+) tok/s \| decode: (\d+) tok ([\d.]+) tok/s"
        r"(?: \| mtp: (\d+)/(\d+))?", log)
    if not loaded or not timing:
        raise ValueError("CLI did not report a complete run")
    backend, load = loaded.groups()
    if not re.search(r"vk|vulkan", backend, re.I):
        raise ValueError(f"Expected Vulkan, got {backend}")
    tokens, cached, pp, output, tg, accepted, drafted = timing.groups()
    result = dict(backend=backend, load_ms=int(load), input_tokens=int(tokens),
                  cached=int(cached), prefill=float(pp), output_tokens=int(output),
                  decode=float(tg), accepted=int(accepted or 0), drafted=int(drafted or 0))
    placement = re.search(
        r"qwen4exp experts: (\d+) layers in VRAM \((\d+) MiB\), (\d+) in host memory "
        r"\((\d+) MiB, (\d+) with a VRAM cache of (\d+) experts\), (\d+) on the CPU", log)
    if placement:
        result.update(zip(("vram_layers", "vram_mib", "host_layers", "host_mib",
                           "cached_layers", "slots", "cpu_layers"), map(int, placement.groups())))
        budgets = re.search(r"qwen4exp expert budgets: VRAM (\d+) MiB, host-visible (\d+) MiB", log)
        if budgets:
            result["vram_budget_mib"], result["host_budget_mib"] = map(int, budgets.groups())
        result["mtp_attached"] = "qwen4exp MTP head attached" in log
        result["mtp_warnings"] = [line for line in log.splitlines() if any(
            warning in line for warning in ("MTP head not usable", "verify state not allocated",
                                             "verification allocation failed", "MTP disabled"))]
    return result


def selected_gpu(hw):
    match = re.search(r"^\s*\[\d+\] (.+?) \((?:discrete|integrated), .*\) \*\s*$", hw, re.M)
    if not match:
        raise ValueError("Vulkan GPU selection failed. Check the output of raptor-cli hw.")
    return match[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/release/raptor-cli" +
                                                        (".exe" if os.name == "nt" else "")))
    parser.add_argument("--model", type=Path, required=True, help="GGUF or first shard")
    parser.add_argument("--gpu", required=True, help="Vulkan device name substring or index")
    parser.add_argument("--out", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--workloads", nargs="+", choices=["code", "audit", "edit", "header", "copy"], default=["code"])
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--q8-kv", action="store_true", help="Use Q8 KV for both variants")
    parser.add_argument("--host-mib", type=int, help="Qwen4 host-visible expert budget shared by both variants")
    parser.add_argument("--drafts", type=int, choices=[1, 2, 3], help="Maximum MTP draft count for both variants")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--drive-pack", type=Path, help="Compare Drive off against a specific .raptor on the same CLI")
    parser.add_argument("--driver", help="GPU driver version for a public pack report")
    variant.add_argument("--gtt", type=int, help="Qwen4 host-visible expert budget in MiB for B")
    variant.add_argument("--no-mtp", action="store_true", help="Disable MTP and prompt lookup for B")
    variant.add_argument("--no-row-tiles", action="store_true", help="Disable the row-tiled int8 matvec for B")
    variant.add_argument("--no-coop", action="store_true", help="Disable Vulkan cooperative matrices for B")
    variant.add_argument("--lookup-block", type=int, choices=[64, 128, 256], help="Long greedy verification rows for B")
    parser.add_argument("--require-mtp", action="store_true", help="Fail if a Qwen4 run loses its MTP verifier")
    parser.add_argument("--blocks", type=int, default=1, help="ABBA repetitions per workload")
    parser.add_argument("--candidate-cli", type=Path, help="Release binary for B, compared with --cli for A")
    parser.add_argument("--require-double", action="store_true",
                        help="Fail unless every adjacent AB or BA pair doubles both fresh input and output")
    args = parser.parse_args()
    if args.require_mtp and args.no_mtp:
        parser.error("--require-mtp conflicts with --no-mtp")
    if (args.tokens <= 0 or args.blocks <= 0 or args.ctx <= args.tokens
            or any(n is not None and n < 0 for n in (args.gtt, args.host_mib))):
        parser.error("Invalid context, generation limit, block count or memory budget")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("OCAK_", "RAPTOR_"))}
    common = {}
    if args.q8_kv:
        common["OCAK_KV_QUANT"] = "q8"
    if args.host_mib is not None:
        common["OCAK_QWEN4_GTT_EXPERTS_MB"] = str(args.host_mib)
    if args.drafts is not None:
        common["OCAK_MTP_DRAFTS"] = str(args.drafts)
    env.update(common)
    cli = [str(args.cli.resolve(strict=True)), "--gpu", args.gpu]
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
    pack_info = {}
    if args.drive_pack:
        digest = hashlib.sha256(args.cli.read_bytes()).hexdigest()
        if candidate_hash and candidate_hash != digest:
            parser.error("Pack comparisons require the same executable")
        candidate_hash = digest
        pack_info = dict(pack_sha256=hashlib.sha256(args.drive_pack.read_bytes()).hexdigest(),
                         driver=args.driver, variant_a={"RAPTOR_DRAFT": "off"})
        env.update(RAPTOR_DRAFT="off", OCAK_MTP_PROFILE="1")
        overrides["RAPTOR_DRAFT"] = "on"
    if args.gtt is not None:
        overrides["OCAK_QWEN4_GTT_EXPERTS_MB"] = str(args.gtt)
    if args.no_mtp:
        overrides["OCAK_DISABLE_MTP"] = "1"
        overrides["OCAK_PROMPT_LOOKUP"] = "0"
    if args.no_row_tiles:
        overrides["OCAK_QMV_ROWS"] = "0"
    if args.no_coop:
        overrides["OCAK_VK_COOP"] = "0"
    if args.lookup_block:
        overrides["OCAK_LOOKUP_BLOCK"] = str(args.lookup_block)
        env["OCAK_MTP_PROFILE"] = "1"
    model = args.model.resolve(strict=True)
    paired = bool(args.candidate_cli or overrides)
    if args.require_double and not paired:
        parser.error("--require-double needs a candidate binary or B settings")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mismatch = False
    with args.out.open("x", encoding="utf-8") as f:
        def record(row):
            print(json.dumps(row), file=f, flush=True)

        record(dict(model=model.name, gpu=device, hardware=hw.split("Strata:")[0], context=args.ctx,
                    tokens=args.tokens, common=common, variant_b=overrides, seed=42,
                    cli_sha256=hashlib.sha256(args.cli.read_bytes()).hexdigest(),
                    candidate_sha256=candidate_hash, require_double=args.require_double, **pack_info))
        for workload in args.workloads:
            rows = []
            for variant in ("ABBA" if paired else "AA") * args.blocks:
                binary = candidate if variant == "B" else cli
                cmd = binary + ["run", "--model", str(model), "--backend", "vk", "--no-think",
                             "--temp", "0", "--seed", "42", "--max-ctx", str(args.ctx),
                             "--max-tokens", str(args.tokens), "--prompt", prompt(workload)]
                if args.drive_pack and variant == "B":
                    cmd.extend(["--drive-pack", str(args.drive_pack)])
                start = time.monotonic()
                proc = subprocess.run(cmd, capture_output=True, timeout=600,
                                      env=env | (overrides if variant == "B" else {}))
                log = proc.stderr.decode(errors="replace")
                try:
                    proc.check_returncode()
                    row = parse_run(log)
                except (ValueError, subprocess.CalledProcessError):
                    print(log[-2500:], file=sys.stderr)
                    raise
                row.update(workload=workload, variant=variant,
                           wall_s=round(time.monotonic() - start, 3),
                           stdout_sha256=hashlib.sha256(proc.stdout).hexdigest())
                if args.drive_pack:
                    counter = re.search(r"\[raptor-drive\] accepted=(\d+)/(\d+)", log)
                    if variant == "B":
                        if not counter or "[raptor-drive] pack=" + pack_info["pack_sha256"] not in log:
                            raise ValueError("Pack was not active or its hash changed")
                        row.update(drive_accepted=int(counter[1]), drive_proposed=int(counter[2]))
                    elif counter:
                        raise ValueError("Drive unexpectedly enabled for the control")
                if workload == "copy":
                    row["correct_copy"] = proc.stdout.decode().replace("\r\n", "\n").strip() == prompt("copy").split("\n\n", 1)[1].strip()
                    mismatch |= not row["correct_copy"]
                if not proc.stdout.strip() or row["cached"] or row["output_tokens"] <= 0:
                    raise ValueError("Empty answer or unexpected prompt cache hit")
                if (args.gtt is not None or args.host_mib is not None) and "host_mib" not in row:
                    raise ValueError("GTT test requires Qwen4 placement diagnostics")
                if args.no_mtp and (row["drafted"] > 0) != (variant == "A"):
                    raise ValueError("Expected active MTP for A and no drafts for B")
                if args.lookup_block:
                    row["blocks"] = re.findall(r"\[mtp-profile\] block accepted=(\d+/\d+)", log)
                    if workload in ("edit", "header") and variant == "B" and not row["blocks"]:
                        print(f"{workload}: no long matches were verified", file=sys.stderr)
                        mismatch = True
                if workload in ("edit", "header"):
                    answer = proc.stdout.decode().replace("\r\n", "\n").strip()
                    expected = (EDIT_SOURCE.replace("summarize(", "summarize_orders(")
                                if workload == "edit" else HEADER + "\n\n" + EDIT_SOURCE)
                    row["correct_edit"] = answer == expected.strip()
                    if not row["correct_edit"]:
                        print(f"{workload}: output does not match the requested edit", file=sys.stderr)
                    mismatch |= not row["correct_edit"]
                record(row)
                print(row, flush=True)
                if args.require_mtp and not (row.get("mtp_attached") and row["drafted"] and not row["mtp_warnings"]):
                    raise ValueError("Qwen4 MTP head or verifier unavailable, or no tokens drafted")
                rows.append(row)
            for v in sorted({r["variant"] for r in rows}):
                group = [r for r in rows if r["variant"] == v]
                print(workload, v, "medians", {k: statistics.median(r[k] for r in group)
                                               for k in ("load_ms", "prefill", "decode", "wall_s")})
            if len({(r["input_tokens"], r["output_tokens"], r["stdout_sha256"]) for r in rows}) != 1:
                print(f"{workload}: greedy output or token counts differed", file=sys.stderr)
                mismatch = True
            if args.require_double:
                for i in range(0, len(rows), 2):
                    a, b = sorted(rows[i:i + 2], key=lambda row: row["variant"])
                    for metric in ("prefill", "decode"):
                        if a[metric] <= 0 or b[metric] < 2 * a[metric]:
                            print(f"{workload} pair {i // 2 + 1} {metric} below 2x "
                                  f"({a[metric]} -> {b[metric]} tok/s)", file=sys.stderr)
                            mismatch = True
    return int(mismatch)


if __name__ == "__main__":
    sys.exit(main())
