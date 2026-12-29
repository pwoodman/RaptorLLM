"""Exercise a disposable copy of each approved local model on the packaged Vulkan server."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

if __package__:
    from . import bench_control, gpu_bench
else:
    import bench_control
    import gpu_bench

MODELS = {
    "Muse": (
        "models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a",
        [("Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf", 13124419872)],
    ),
    "Qwen": (
        "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL",
        [
            ("Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", 19360743520),
            ("Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf", 11520258240),
        ],
    ),
}


@contextmanager
def library(name):
    sub, files = MODELS[name]
    folder = Path.home() / ".cache/huggingface/hub" / sub
    for filename, size in files:
        src = folder / filename
        if not src.is_file() or src.stat().st_size != size:
            raise FileNotFoundError(f"Missing or incorrect length: {filename}")
    with TemporaryDirectory(prefix="raptor-verify-") as tmp:
        models = Path(tmp) / "models"
        models.mkdir()
        for filename, size in files:
            os.link(folder / filename, models / filename)
            if (models / filename).stat().st_size != size:
                raise ValueError("Isolated file size mismatch")
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith(("RAPTOR_", gpu_bench.LEGACY_ENV_PREFIX))
        }
        env.update(HOME=tmp, USERPROFILE=tmp, LOCALAPPDATA=tmp, RAPTOR_HISTORY_DIR=tmp)
        yield models / files[0][0], env


@contextmanager
def desktop(app, model, env, gpu, ctx, log, count=1):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    def call(path, data=None, stream=False):
        client = build_opener(ProxyHandler({}))
        payload = None if data is None else json.dumps(data).encode()
        req = Request(
            f"http://127.0.0.1:{port}" + path,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with client.open(req, timeout=480) as res:
            if path == "/health":
                return res.status
            if stream:
                for line in res:
                    if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                        continue
                    choices = json.loads(line[5:]).get("choices", [])
                    if choices and choices[0].get("delta", {}).get("content"):
                        return (
                            time.monotonic()
                        )  # Drop the connection after the first text.
                return None
            return json.load(res)

    cmd = [
        app,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--models-dir",
        model.parent,
        "--backend",
        "vk",
        "--gpu",
        gpu,
        "--max-ctx",
        str(ctx),
    ]
    with (
        log.open("xb") as file,
        subprocess.Popen(cmd, env=env, stdout=file, stderr=file) as proc,
    ):
        try:
            for _ in range(150):
                try:
                    call("/health")
                    break
                except URLError:
                    if proc.poll() is not None:
                        raise RuntimeError(
                            "Packaged server exited during initialization"
                        )
                    time.sleep(0.2)
            records = call("/v1/raptor/status")["models"]
            if len(records) != count:
                raise RuntimeError("Unexpected isolated catalogue")
            yield (
                call,
                records[0]["id"] if count == 1 else sorted(r["id"] for r in records),
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)


def check_messages_tool(call, mid, record):
    """Check a declared named tool through the separate Messages request and response types."""
    response = call(
        "/v1/messages",
        {
            "model": mid,
            "max_tokens": 96,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Call lookup with city Paris."}],
            "tools": [
                {
                    "name": "lookup",
                    "description": "Fetch a city record.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ],
            "tool_choice": {"type": "tool", "name": "lookup"},
        },
    )
    tools = [part for part in response["content"] if part["type"] == "tool_use"]
    valid = (
        response.get("stop_reason") == "tool_use"
        and len(tools) == 1
        and tools[0].get("name") == "lookup"
        and tools[0].get("input") == {"city": "Paris"}
    )
    record(
        {
            "task": "messages_tool",
            "passed": valid,
            "call_count": len(tools),
            "stop_reason": response.get("stop_reason"),
        }
    )


def sustained_batch(chat, size, tokens):
    """Include prompt time and queueing. Keep isolated short answers as a separate probe."""
    from threading import Barrier
    ready = Barrier(size + 1, timeout=60)

    def generate(index):
        ready.wait()
        return chat(f"Write a detailed travel diary about day {index + 1} of a hiking trip. "
                    "Continue for at least 300 words. Start immediately with the diary.", max_tokens=tokens)

    with ThreadPoolExecutor(max_workers=size) as pool:
        jobs = [pool.submit(generate, i) for i in range(size)]
        start = time.perf_counter()
        ready.wait()
        results = [job.result() for job in jobs]
        elapsed = time.perf_counter() - start
    counts = [r["usage"]["completion_tokens"] for r in results]
    return dict(task="sustained_batch", clients=size, wall_s=elapsed, output_tokens=counts,
                aggregate_output_per_second=sum(counts) / elapsed,
                cached=[r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in results],
                seconds=[r["seconds"] for r in results],
                passed=all(n == tokens for n in counts) and all(r["text"] for r in results))


def exercise(call, mid, record, contexts, clients, *, repeat_edits=True, batch_tokens=0):
    status = "/v1/raptor/status"
    endpoint = "/v1/chat/completions"

    def payload(text, **opts):
        return (
            dict(
                model=mid,
                messages=[dict(role="user", content=text)],
                protect_context=True,
                temperature=0,
                seed=42,
                max_tokens=64,
                reasoning_effort="off",
                chat_template_kwargs={"enable_thinking": False},
            )
            | opts
        )

    def chat(text, **opts):
        start = time.monotonic()
        data = call(endpoint, payload(text, **opts))
        message = data["choices"][0]["message"]
        usage = data["usage"]
        if usage["prompt_tokens_details"]["dropped_tokens"]:
            raise ValueError("Protected prompt was trimmed")
        return dict(
            text=(message.get("content") or "").strip(),
            usage=usage,
            seconds=time.monotonic() - start,
            calls=message.get("tool_calls", []),
            prompt_ms=data.get("timings", {}).get("prompt_ms"),
        )

    def check(task, result, valid):
        if not valid and not task.startswith("tool_"):
            print(
                task,
                "unexpected generated response",
                ascii(result["text"])[:512],
                flush=True,
            )
        row = dict(
            task=task,
            passed=bool(valid),
            sha256=hashlib.sha256(result["text"].encode()).hexdigest(),
        )
        record(row | {k: v for k, v in result.items() if k not in ("text", "calls")})

    first = chat("Answer with the capital city of France.")
    active = call(status)["active"]
    record(
        dict(
            task="placement",
            passed="vulkan" in active["backend"].lower(),
            active=active,
        )
    )
    check("desktop", first, "paris" in first["text"].lower())
    deep = call("/v1/raptor/deep-dive")
    record(
        dict(
            task="diagnostics",
            passed=bool(
                deep and deep["total_ms"] > 0 and deep["id"] == active["load_id"]
            ),
            startup={k: v for k, v in (deep or {}).items() if k.endswith("_ms")},
        )
    )
    limit = active["max_ctx"]
    big = " large" * (limit + 512)
    for path, body in [
        (endpoint, payload(big, stream=True)),
        (
            "/v1/completions",
            dict(model=mid, prompt=big, protect_context=True, max_tokens=4),
        ),
        (
            "/v1/messages",
            dict(model=mid, messages=[dict(role="user", content=big)], max_tokens=4),
        ),
    ]:
        try:
            call(path, body)
        except HTTPError as exc:
            if exc.code != 400 or b"token" not in exc.read():
                raise
        else:
            raise RuntimeError("Accepted oversized request at " + path)
    record(dict(task="overflow", passed=True))
    for task, prompt, expected in [
        ("math", "Calculate 17 * 19. Return only the integer.", "323"),
        (
            "code",
            "Python: what does sum(x*x for x in range(5)) return? Output just the number.",
            "30",
        ),
        (
            "edit",
            "Rename cat to dog in cat = 17. Output only the edited line without Markdown.",
            "dog = 17",
        ),
        (
            "instruction",
            "Reply with exactly the uppercase word CITRUS and nothing else.",
            "CITRUS",
        ),
    ]:
        r = chat(prompt)
        check(task, r, r["text"] == expected)
    r = chat(
        "Return one JSON object with the single key n and value 7.",
        response_format={"type": "json_object"},
    )
    try:
        correct = json.loads(r["text"]) == {"n": 7}
    except ValueError:
        correct = False
    check("json", r, correct)
    tool = dict(
        name="lookup",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )
    for task, prompt, spec in [
        ("tool_arguments", "Call lookup with city Paris.", tool),
        (
            "tool_strict",
            "Use the lookup tool to fetch the record for Paris. Call the function once with city set to Paris.",
            {
                **tool,
                "description": "Fetch a city record by its English city name.",
                "strict": True,
                "parameters": {**tool["parameters"], "additionalProperties": False},
            },
        ),
    ]:
        r = chat(
            prompt,
            tools=[dict(type="function", function=spec)],
            tool_choice=dict(type="function", function=dict(name="lookup")),
        )
        try:
            fn = r["calls"][0]["function"]
            valid = (
                len(r["calls"]) == 1
                and fn["name"] == "lookup"
                and json.loads(fn["arguments"]) == {"city": "Paris"}
            )
        except (IndexError, KeyError, TypeError, ValueError):
            valid = False
        r["call_count"] = len(r["calls"] or [])
        r["has_text"] = bool(r["text"])
        if not valid:
            # Only synthetic requests run here. Keep the observed response for diagnosis in the local log.
            print(
                task,
                "unexpected generated response",
                ascii(r["text"])[:512],
                ascii(r["calls"])[:512],
                flush=True,
            )
        check(task, r, valid)
    check_messages_tool(call, mid, record)
    r = chat(
        "",
        messages=[
            dict(role="user", content="Remember the number 6729."),
            dict(role="assistant", content="OK"),
            dict(role="user", content="Repeat only the number."),
        ],
    )
    check("multi_turn", r, r["text"] == "6729")
    for n in contexts:
        if n > limit:
            record(dict(task="retrieval", requested=n, skipped="above loaded context"))
            continue
        # The answer only appears near the beginning. An identical request, a
        # suffix edit and an early edit distinguish reuse from stale answers.
        cases = (
            ("fresh", "7341", "Give"),
            ("repeat", "7341", "Give"),
            ("suffix", "7341", "Return"),
            ("early", "8592", "Return"),
        )
        for mode, marker, wording in cases if repeat_edits else cases[:1]:
            prefix = (
                f"Remember the reference number {marker}. Ignore the filler that follows.\n"
                + " blue" * (n - 512)
            )
            r = chat(
                prefix + f"\n{wording} only the reference number from the beginning."
            )
            valid = r["text"] == marker
            if "qwen4exp" in active["backend"].lower() and n >= 4096:
                cached = r["usage"]["prompt_tokens_details"]["cached_tokens"]
                if mode in ("repeat", "suffix"):
                    valid &= cached >= r["usage"]["prompt_tokens"] // 2
                if mode == "early":
                    valid &= cached < 512
            check(f"retrieval_{n}_{mode}", r, valid)
        current = call(status)["active"]
        record(
            dict(
                task="pager",
                requested=n,
                metrics={
                    k: v for k, v in current.items() if k.startswith(("pager_", "kv_"))
                },
            )
        )
    for size in clients:
        start = time.monotonic()

        def one(index):
            marker = str(7300 + index + size * 10)
            r = chat(f"Return exactly this number and nothing else: {marker}")
            return r, marker

        with ThreadPoolExecutor(max_workers=size) as pool:
            group = list(pool.map(one, range(size)))
        elapsed = time.monotonic() - start
        for r, marker in group:
            check(f"parallel_{size}", r, r["text"] == marker)
        record(
            dict(
                task="batch",
                clients=size,
                wall_s=elapsed,
                aggregate_output_per_second=sum(
                    r["usage"]["completion_tokens"] for r, _ in group
                )
                / elapsed,
            )
        )
    if batch_tokens:
        for size in clients:
            record(sustained_batch(chat, size, batch_tokens))
    started = time.monotonic()
    cancel = call(
        endpoint,
        payload("Write 500 lines of descriptive text.", stream=True, max_tokens=512),
        True,
    )
    record(
        dict(
            task="stream",
            passed=cancel is not None,
            first_text_ms=(cancel - started) * 1000 if cancel else None,
        )
    )
    r = chat("What is 2+2? Respond only with the number.")
    check("after_disconnect", r, cancel and r["text"] == "4")
    slept = call("/v1/raptor/models/" + mid + "/sleep", {})
    record(
        dict(
            task="unload",
            passed=slept["status"] == "warm_sleep" and not call(status).get("active"),
        )
    )


def switch_test(a):
    """Measure first load, immediate reuse and two replacements in one process."""
    with library("Muse") as (muse, env), library("Qwen") as (qwen, _):
        for filename, size in MODELS["Qwen"][1]:
            os.link(qwen.parent / filename, muse.parent / filename)
            if (muse.parent / filename).stat().st_size != size:
                raise ValueError("Unexpected shard size")
        bench_control.idle(300)
        env["XDG_CACHE_HOME"] = str(a.out.resolve() / "switch-pipelines")
        with (
            desktop(
                a.folder / "raptor-server.exe",
                muse,
                env,
                a.gpu,
                a.max_ctx,
                a.out / "switch.log",
                count=2,
            ) as (call, ids),
            (a.out / "switch.jsonl").open("x", encoding="utf8") as out,
        ):
            previous = None
            for stage, mid in zip(
                ("first", "repeat", "switch", "reload"),
                (ids[0], ids[0], ids[1], ids[0]),
                strict=True,
            ):
                started = time.monotonic()
                answer = call(
                    "/v1/chat/completions",
                    dict(
                        model=mid,
                        messages=[
                            dict(role="user", content="What is the capital of France?")
                        ],
                        seed=42,
                        max_tokens=48,
                        temperature=0,
                        reasoning_effort="off",
                        chat_template_kwargs={"enable_thinking": False},
                    ),
                )
                elapsed = time.monotonic() - started
                active = call("/v1/raptor/status")["active"]
                passed = (
                    active["id"] == mid
                    and "vulkan" in active["backend"].lower()
                    and "paris"
                    in (answer["choices"][0]["message"]["content"] or "").lower()
                    and (active["load_id"] == previous) == (stage == "repeat")
                )
                print(
                    json.dumps(
                        dict(
                            task=stage,
                            model=mid,
                            load=active["load_id"],
                            seconds=elapsed,
                            usage=answer["usage"],
                            passed=passed,
                        )
                    ),
                    file=out,
                    flush=True,
                )
                previous = active["load_id"]
                if not passed:
                    raise RuntimeError(f"Unexpected model or output during {stage}")
            call("/v1/raptor/models/" + ids[0] + "/sleep", {})
            if call("/v1/raptor/status").get("active"):
                raise RuntimeError("Could not unload after switching")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        default=[2048, 4096, 8192, 16384, 32768, 65536],
    )
    parser.add_argument("--max-ctx", type=int, default=16384)
    parser.add_argument("--batch-tokens", type=int, default=0,
                        help="Also time synchronized longer completions per client")
    parser.add_argument(
        "--clients", type=int, nargs="+", choices=[1, 2, 4, 8], default=[1, 2, 4, 8]
    )
    parser.add_argument(
        "--switch",
        action="store_true",
        help="Also check Muse to Qwen to Muse in a single process",
    )
    parser.add_argument(
        "--single-retrieval",
        action="store_true",
        help="One retrieval per context, skipping repeat and edit probes",
    )
    a = parser.parse_args()
    if a.batch_tokens < 0 or a.batch_tokens > a.max_ctx - 512:
        parser.error("Invalid batch completion length")
    if a.switch and set(a.models) != set(MODELS):
        parser.error("Switching needs both approved models")
    if min(a.contexts + [a.max_ctx]) < 1024:
        parser.error("Minimum context 1024")
    a.out.mkdir(parents=True, exist_ok=False)
    failures = []
    with bench_control.reservation():
        for name in a.models:
            with (a.out / (name + ".jsonl")).open("x", encoding="utf8") as out:

                def record(row, name=name, out=out):
                    if row.get("passed") is False:
                        failures.append((name, row["task"]))
                    print(json.dumps(row), file=out, flush=True)
                    print(name, row["task"], row.get("passed", ""), flush=True)

                try:
                    with library(name) as (model, env):
                        env["XDG_CACHE_HOME"] = str(a.out.resolve() / "pipelines")
                        bench_control.idle(300)
                        cmd = [
                            a.folder / "raptor-cli.exe",
                            "--gpu",
                            a.gpu,
                            "run",
                            "--model",
                            model,
                            "--backend",
                            "vk",
                            "--temp",
                            "0",
                            "--no-think",
                            "--seed",
                            "42",
                            "--max-ctx",
                            str(a.max_ctx),
                            "--max-tokens",
                            "48",
                            "--prompt",
                            "Answer with the capital city of France.",
                        ]
                        proc = subprocess.run(
                            cmd, env=env, capture_output=True, timeout=480, check=True
                        )
                        record(
                            dict(
                                task="cli",
                                passed=b"paris" in proc.stdout.lower()
                                and b"vulkan" in proc.stderr.lower(),
                            )
                        )
                        with desktop(
                            a.folder / "raptor-server.exe",
                            model,
                            env,
                            a.gpu,
                            a.max_ctx,
                            a.out / (name + ".log"),
                        ) as (call, mid):
                            exercise(
                                call,
                                mid,
                                record,
                                a.contexts,
                                a.clients,
                                repeat_edits=not a.single_retrieval,
                                batch_tokens=a.batch_tokens,
                            )
                except Exception as err:
                    record(dict(task="interrupted", passed=False, reason=str(err)))
        if a.switch:
            try:
                switch_test(a)
            except Exception as err:
                failures.append(("switch", str(err)))
    print("Failures", failures)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
