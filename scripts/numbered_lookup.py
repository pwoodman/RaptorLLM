"""Run a real-model ABBA trial for verified lookup from numbered OpenCode results."""

import argparse
import json
from pathlib import Path
import time
from urllib.parse import quote

from . import bench_control
from . import validate_windows as windows
from .slot_mtp import request_traces


def numbered_copy():
    """Short lines make consecutive unnumbered spans available only in the new source."""
    lines = ["def total_prices(prices):", "    total = 0"]
    lines += [f'    total += prices["{name}"] * {index}' for index, name in enumerate(
        ("apricot", "basil", "celery", "dates", "elderberry", "fennel", "guava", "hazelnut",
         "iceberg", "jackfruit", "kale", "lemon", "mango", "nutmeg", "oat", "peach",
         "quince", "radish", "spinach", "thyme", "ugli", "vanilla", "walnut", "yam"), 2)]
    lines.append("    return total")
    call_id = "call_numbered_fixture"
    return [
        dict(role="user", content="Read totals.py. Print its entire contents verbatim with the original indentation. "
                                  "Omit line numbers, explanations and code fences."),
        dict(role="assistant", content=None, tool_calls=[dict(id=call_id, type="function",
             function=dict(name="read", arguments='{"path":"totals.py"}'))]),
        dict(role="tool", tool_call_id=call_id, content=f"Read file totals.py, lines 1-{len(lines)}\n" +
             "\n".join(f"{i}: {line}\r" for i, line in enumerate(lines, 1))),
    ], "\n".join(lines)


def greedy(client, model, messages, expected=None):
    payload = windows.payload_for(model, "", messages=messages, max_tokens=512, repeat_penalty=1)
    start = time.perf_counter_ns()
    with client.open("/v1/chat/completions", payload, headers={"x-raptor-source": "chat"}) as response:
        trace_id = response.headers["x-raptor-trace-id"]
        result = json.load(response)
    wall_ms = (time.perf_counter_ns() - start) / 1_000_000
    trace = request_traces(client, [trace_id])[trace_id]
    choice = result["choices"][0]
    text = choice["message"].get("content") or ""
    timing = result["timings"]
    usage = result["usage"]
    parity = trace.get("generated_token_sha256")
    verified = trace.get("numbered_lookup_verifications")
    complete = (text.rstrip("\r\n") == expected if expected is not None else bool(text))
    passed = (bool(parity) and verified is not None and complete
              and usage["prompt_tokens_details"] == {"cached_tokens": 0, "dropped_tokens": 0})
    return dict(trace_id=trace_id, token_sha256=parity, number_verified=verified, passed=passed,
                text=text, usage=usage, timings=timing, wall_ms=wall_ms,
                committed_tokens_per_ms=usage["completion_tokens"] / wall_ms if wall_ms > 0 else None)


def run_arm(args, model, env, name, numbered, index):
    overrides = dict(RAPTOR_NUMBERED_LOOKUP=str(int(numbered)), RAPTOR_LOOKUP_BLOCK="128",
                     RAPTOR_PROMPT_LOOKUP="1", RAPTOR_HYBRID_SOLO="1", RAPTOR_DISABLE_MTP="1",
                     RAPTOR_STEP_TRACE="1", RAPTOR_BENCH_TOKEN_SHA256="1")
    if name == "Qwen":
        overrides["RAPTOR_CACHE_CEILING"] = str(args.qwen_cache_ceiling)
    stem = args.out / f"{name}-{index}-numbered-{int(numbered)}"
    bench_control.idle(args.idle_timeout)
    with windows.desktop(args.folder / "raptor-server.exe", model, env | overrides,
                         args.gpu, 16384, stem.with_suffix(".log")) as (client, mid):
        client(f"/v1/raptor/models/{quote(mid)}/load", {})
        status = client("/v1/raptor/status")
        active = status["active"]
        budget = active["draft_memory"]
        if (not windows.selected_gpu(status, args.gpu) or "vulkan" not in active["backend"].lower()
                or budget.get("lookup_verify_rows", 0) < 64):
            raise RuntimeError("Expected the selected Vulkan GPU and an allocated verifier")
        def placement(active):
            result = {k: active[k] for k in ("allocation", "kv_format", "kv_capacity")}
            result.update({k: active["draft_memory"][k] for k in ("lookup_verify_rows", "verify_device_bytes")})
            return result

        fixed = {"copy": placement(active)}
        messages, expected = numbered_copy()
        copy = greedy(client, mid, messages, expected)
        client(f"/v1/raptor/models/{quote(mid)}/sleep", {})
        client(f"/v1/raptor/models/{quote(mid)}/load", {})
        fixed["fresh"] = placement(client("/v1/raptor/status")["active"])
        fresh = greedy(client, mid, [dict(role="user", content="Explain how deciduous trees respond to shorter autumn days.")])
        edit = windows.opencode_edit(client, mid, args.opencode, stem, 16384)
        passed = (copy["passed"] and fresh["passed"] and edit["passed"] and fresh["number_verified"] == 0
                  and (copy["number_verified"] > 0) == numbered)
        return dict(model=name, numbered=numbered, copy=copy, fresh=fresh, edit=edit, fixed=fixed, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--opencode", type=Path, required=True)
    parser.add_argument("--muse-dir", type=Path)
    parser.add_argument("--qwen-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=("Muse", "Qwen"), default=("Muse", "Qwen"))
    parser.add_argument("--qwen-cache-ceiling", type=int, choices=range(12, 129), default=35, metavar="12..128")
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--idle-timeout", type=int, default=300)
    args = parser.parse_args()
    args.folder = args.folder.resolve(strict=True)
    args.opencode = args.opencode.resolve(strict=True)
    if args.opencode.suffix.lower() != ".exe":
        parser.error("--opencode needs the native opencode.exe")
    args.out.mkdir(parents=True, exist_ok=False)
    passed = True
    with (bench_control.reservation(args.idle_timeout),
          (args.out / "numbered.jsonl").open("x", encoding="utf-8") as report):
        for name, source in (("Muse", args.muse_dir), ("Qwen", args.qwen_dir)):
            if name not in args.models:
                continue
            block = []
            try:
                with windows.library(name, source, args.staging_dir) as (model, env):
                    for index, numbered in enumerate((False, True, True, False)):
                        try:
                            row = run_arm(args, model, env, name, numbered, index)
                        except (OSError, RuntimeError, ValueError) as err:
                            row = dict(model=name, numbered=numbered, error=str(err), passed=False)
                        block.append(row)
                        print(json.dumps(row), file=report, flush=True)
            except FileNotFoundError as err:
                print(json.dumps(dict(model=name, skipped=str(err))), file=report, flush=True)
            complete = len(block) == 4 and all("fixed" in row for row in block)
            comparable = complete and all(row["fixed"] == block[0]["fixed"] for row in block)
            agreement = complete and all(row[case]["token_sha256"] == block[0][case]["token_sha256"]
                                         for case in ("copy", "fresh") for row in block)
            valid = comparable and agreement and all(row["passed"] for row in block)
            passed &= valid
            print(json.dumps(dict(model=name, comparable=comparable, greedy_agreement=agreement, passed=valid)),
                  file=report, flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
