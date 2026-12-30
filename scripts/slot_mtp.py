"""Compare native Qwen MTP at matched placement and verifier allocation on Windows."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
import time
from urllib.parse import quote

from . import bench_control
from . import validate_windows as windows

ENDPOINT = "/v1/chat/completions"
STATUS = "/v1/raptor/status"
TOKENS = 96


def fresh_request(client, model, occupancy, index):
    text = (f"Case {index + 1} of {occupancy}. Write a detailed numbered field guide for a community garden. "
            "Begin with item one and keep writing for at least 300 words.")
    started = time.monotonic()
    first_text = None
    usage = {}
    timing = {}
    chunks = []
    with client.open(ENDPOINT, windows.payload_for(
            model, text, max_tokens=TOKENS, stream=True, stream_options={"include_usage": True}, repeat_penalty=1),
            headers={"x-raptor-source": "chat"}) as response:
        trace = response.headers["x-raptor-trace-id"]
        for event in windows.events(response):
            usage = event.get("usage") or usage
            timing = event.get("timings") or timing
            for choice in event.get("choices", []):
                piece = choice.get("delta", {}).get("content")
                if piece:
                    first_text = first_text or time.monotonic()
                    chunks.append(piece)
    return dict(trace_id=trace, ttft_ms=(first_text - started) * 1000 if first_text else None,
                wall_ms=(time.monotonic() - started) * 1000, usage=usage, timings=timing,
                stdout_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest())


def in_parallel(count, task):
    barrier = Barrier(count + 1, timeout=30)

    def invoke(index):
        barrier.wait()
        return task(index)

    with ThreadPoolExecutor(max_workers=count) as pool:
        jobs = [pool.submit(invoke, index) for index in range(count)]
        start = time.monotonic()
        barrier.wait()
        results = [job.result() for job in jobs]
    return results, (time.monotonic() - start) * 1000


def request_traces(client, trace_ids):
    pending = set(trace_ids)
    if None in pending:
        raise RuntimeError("Missing server trace ID")
    until = time.monotonic() + 10
    traces = {}
    while pending and time.monotonic() < until:
        for trace in client("/v1/raptor/traces")["rows"]:
            if trace["id"] in pending:
                traces[trace["id"]] = trace
                pending.remove(trace["id"])
        if pending:
            time.sleep(.1)
    if pending:
        raise RuntimeError("Incomplete queue and slot telemetry")
    return traces


def attach_traces(client, rows):
    traces = request_traces(client, [row["trace_id"] for row in rows])
    for row in rows:
        trace = traces[row["trace_id"]]
        row["queue_ms"] = trace["queue_wait_ms"]
        row["active_slots"] = trace["active_slots"]
        row["max_slot_decode_rows"] = (trace.get("drafting") or {}).get("max_slot_decode_rows", 0)
        row["token_sha256"] = trace.get("generated_token_sha256")
        if row["queue_ms"] is None or row["active_slots"] is None or not row["token_sha256"]:
            raise RuntimeError("Missing queue, occupancy or greedy token measurement")


def placement(status, log):
    active = status["active"]
    budget = active["draft_memory"]
    reports = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
               if line.startswith("raptor: qwen4exp experts:")]
    if not reports or not budget.get("mtp_loaded") or not budget.get("verify_device_bytes"):
        raise RuntimeError("Native Qwen head, verifier reservation or expert placement is absent")
    return dict(kv_format=active["kv_format"], kv_capacity=active["kv_capacity"],
                allocation=active["allocation"], expert_placement=reports[-1],
                verify_device_bytes=budget["verify_device_bytes"], mtp_device_bytes=budget["mtp_device_bytes"])


def run_arm(args, model, env, occupancy, arm, index):
    log = args.out / f"{occupancy}-{index}-{arm}.log"
    overrides = {"RAPTOR_MTP_DRAFTS": "3", "RAPTOR_HYBRID_SOLO": "0", "RAPTOR_SLOTS_MTP": str(int(arm != "plain")),
                 "RAPTOR_BENCH_TOKEN_SHA256": "1", "RAPTOR_CACHE_CEILING": str(args.cache_ceiling)}
    if arm == "yield":
        overrides["RAPTOR_DEPTH_YIELD"] = "1"
    bench_control.idle(args.idle_timeout)
    with windows.desktop(args.folder / "raptor-server.exe", model, env | overrides,
                         args.gpu, 16384, log) as (client, mid):
        client(f"/v1/raptor/models/{quote(mid)}/load", {})
        status = client(STATUS)
        if not windows.selected_gpu(status, args.gpu):
            raise RuntimeError("The server did not select the requested GPU")
        fixed = placement(status, log)
        requests, elapsed = in_parallel(occupancy, lambda i: fresh_request(client, mid, occupancy, i))
        attach_traces(client, requests)
        edits = []
        edit_ms = None
        if args.opencode:
            edits, edit_ms = in_parallel(occupancy, lambda i: windows.opencode_edit(
                client, mid, args.opencode, args.out / f"{occupancy}-{index}-{arm}-edit-{i}", 16384))
        tokens = sum(row["usage"].get("completion_tokens", 0) for row in requests)
        drafted = sum(row["timings"].get("mtp_drafted", 0) for row in requests)
        expected = all(row["usage"].get("completion_tokens") == TOKENS and row["ttft_ms"] is not None
                       and row["usage"]["prompt_tokens_details"]["dropped_tokens"] == 0
                       and row["usage"]["prompt_tokens_details"]["cached_tokens"] == 0 for row in requests)
        observed_admission = max(row["active_slots"] for row in requests)
        observed_decode = max(row["max_slot_decode_rows"] for row in requests)
        valid_draft_count = drafted == 0 if arm == "plain" else (occupancy > 1 or drafted > 0)
        passed = (observed_admission >= occupancy and observed_decode >= occupancy and expected and valid_draft_count
                  and all(row["passed"] for row in edits))
        return dict(arm=arm, occupancy=occupancy, wall_ms=elapsed, committed_tokens=tokens,
                    committed_tokens_per_ms=tokens / elapsed, native_drafted=drafted,
                    admission_peak=observed_admission, decode_peak=observed_decode,
                    placement=fixed, requests=requests, edit_wall_ms=edit_ms, edits=edits, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--qwen-dir", type=Path)
    parser.add_argument("--staging-dir", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opencode", type=Path)
    parser.add_argument("--idle-timeout", type=int, default=300)
    parser.add_argument("--cache-ceiling", type=int, choices=range(12, 129), default=32, metavar="12..128")
    parser.add_argument("--policy", choices=("native", "yield"), default="native")
    args = parser.parse_args()
    args.folder = args.folder.resolve(strict=True)
    args.out = args.out.resolve()
    if args.opencode:
        args.opencode = args.opencode.resolve(strict=True)
        if args.opencode.suffix.lower() != ".exe":
            parser.error("--opencode needs the native opencode.exe")
    args.out.mkdir(parents=True, exist_ok=False)
    passed = True
    control = "native" if args.policy == "yield" else "plain"
    with (bench_control.reservation(args.idle_timeout),
          windows.library("Qwen", args.qwen_dir, args.staging_dir) as (model, env),
          (args.out / "sessions.jsonl").open("x", encoding="utf-8") as report):
        for occupancy in (1, 2, 4):
            block = []
            for index, arm in enumerate((control, args.policy, args.policy, control)):
                try:
                    row = run_arm(args, model, env, occupancy, arm, index)
                except (OSError, RuntimeError, ValueError) as err:
                    row = dict(arm=arm, occupancy=occupancy, error=str(err), passed=False)
                block.append(row)
                print(json.dumps(row), file=report, flush=True)
            complete = all("placement" in row for row in block)
            comparable = complete and all(row["placement"] == block[0]["placement"] for row in block)
            agreement = complete and all(
                [(request["token_sha256"], request["stdout_sha256"]) for request in row["requests"]] ==
                [(request["token_sha256"], request["stdout_sha256"]) for request in block[0]["requests"]] for row in block)
            block_passed = comparable and agreement and all(row["passed"] for row in block)
            passed &= block_passed
            print(json.dumps(dict(occupancy=occupancy, comparable=comparable, greedy_agreement=agreement,
                                  passed=block_passed)),
                  file=report, flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
