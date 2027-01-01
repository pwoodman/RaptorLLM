"""Exercise the packaged Windows binaries with isolated libraries of approved models."""

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import ProxyHandler, Request, build_opener

if __package__:
    from . import bench_control, gpu_bench
else:
    import bench_control
    import gpu_bench

MUSE_DFLASH = (
    "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 1883980192,
    "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
)
BASELINE_MODELS = ("Muse", "Qwen")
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
    "Ora": (None, [("Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf", 10740545472)]),
}


def isolated_environment(home):
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("RAPTOR_")
           and k.upper() not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    for var in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                "XDG_DATA_HOME", "XDG_STATE_HOME", "HF_HOME", "RAPTOR_HISTORY_DIR", "RAPTORLLM_STATE_DIR"):
        env[var] = home
    return env


@contextmanager
def library(name, source=None, staging=None, *, dflash=None):
    sub, files = MODELS[name]
    if source is None and sub is None:
        raise ValueError(f"{name} requires an explicit model directory")
    folder = source or Path.home() / ".cache/huggingface/hub" / sub
    sources = []
    for filename, size in files:
        # Cache entries may be symlinks to Hugging Face blobs. Validate the approved
        # entry name before linking its actual content into the disposable library.
        src = (folder / filename).resolve(strict=True)
        if not src.is_file() or src.stat().st_size != size:
            raise FileNotFoundError(f"Missing or incorrect length: {filename}")
        sources.append(src)
    with TemporaryDirectory(dir=staging, prefix="raptor-verify-") as tmp:
        models = Path(tmp) / "models"
        models.mkdir()
        for src, (filename, size) in zip(sources, files, strict=True):
            target = models / filename
            os.link(src, target)
            if not target.samefile(src) or target.stat().st_size != size:
                raise ValueError("Isolated file size mismatch")
        if dflash is not None:
            filename, size, digest = MUSE_DFLASH
            if name != "Muse" or dflash.name != filename or not dflash.is_file() or dflash.stat().st_size != size:
                raise ValueError("Expected the approved Muse target and DFlash2 file")
            linked = models / filename
            os.link(dflash.resolve(strict=True), linked)
            with linked.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("Unexpected DFlash2 revision")
        yield models / files[0][0], isolated_environment(tmp)


class LoopbackClient:
    def __init__(self, url, pid):
        self.url = url
        self.pid = pid
        self.management = "/v1/raptor"

    def open(self, path, data=None, timeout=480, headers=None):
        client = build_opener(ProxyHandler({}))
        payload = None if data is None else json.dumps(data).encode()
        return client.open(Request(self.url + path, data=payload,
                                   headers={"Content-Type": "application/json"} | (headers or {})), timeout=timeout)

    def __call__(self, path, data=None, stream=False):
        with self.open(path, data) as res:
            if path == "/health":
                return res.status
            if stream:
                for event in events(res):
                    if any(choice.get("delta", {}).get("content") for choice in event.get("choices", [])):
                        return time.monotonic()  # Disconnect after first text.
                return None
            return json.load(res)


def events(response):
    for line in response:
        if line.startswith(b"data:"):
            if line[5:].strip() == b"[DONE]":
                return
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(f"Streaming API error: {event['error']}")
            yield event
    raise RuntimeError("Stream ended without [DONE]")


@contextmanager
def desktop(app, model, env, gpu, ctx, log, count=1):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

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
        call = LoopbackClient(f"http://127.0.0.1:{port}", proc.pid)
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
            else:
                raise RuntimeError("Packaged server did not become healthy")
            records = call(f"{call.management}/status")["models"]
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


def payload_for(mid, text, **options):
    return dict(model=mid, messages=[dict(role="user", content=text)], max_tokens=64,
                protect_context=True, temperature=0, seed=42, reasoning_effort="off",
                chat_template_kwargs={"enable_thinking": False}) | options


def package_routes(call, mid, gpu, record):
    for path in ("/", "/ui"):
        try:
            with call.open(path):
                raise RuntimeError(f"Unexpected browser page {path}")
        except HTTPError as err:
            if err.code != 404:
                raise
            err.close()
    status = call("/v1/raptor/status")
    records = call("/v1/models")["data"]
    names = [item["id"] for item in records]
    record(dict(task="model_metadata", passed=bool(records) and all(
        item.get("owned_by") == "raptorllm" and isinstance(item.get("raptor"), dict)
        and set(item) == {"id", "object", "owned_by", "raptor"} for item in records)))
    record(dict(task="package_routes", passed=call("/health") == 200 and names == [mid]
                and selected_gpu(status, gpu), discovered=names, gpu_devices=status["gpu_devices"]))

    endpoint = "/v1/chat/completions"
    try:
        call(endpoint, payload_for("unknown-local-test-model", "Return the word violet."))
    except HTTPError as err:
        record(dict(task="unknown_model", passed=err.code == 404, status=err.code))
        err.close()
    else:
        record(dict(task="unknown_model", passed=False))
    schema = dict(type="object", properties={"code": {"type": "string", "enum": ["COBALT-729"]}},
                  required=["code"], additionalProperties=False)
    response_format = dict(type="json_schema", json_schema=dict(name="fixture", strict=True, schema=schema))
    response = call(endpoint, payload_for(mid, "Return an object with code COBALT-729.", response_format=response_format))
    content = response["choices"][0]["message"]["content"]
    try:
        strict_answer = json.loads(content) == {"code": "COBALT-729"}
    except (TypeError, ValueError):
        strict_answer = False
    record(dict(task="strict_schema", passed=strict_answer, reply=content))

    tool = dict(type="function", function=dict(name="lookup", description="Look up the fixture city", strict=True,
                parameters=dict(type="object", properties={"city": {"type": "string"}},
                                required=["city"], additionalProperties=False)))
    prompt = "Use lookup for Paris. Return only the code from the result."
    choice = dict(type="function", function=dict(name="lookup"))
    pieces = {}
    finish = None
    with call.open(endpoint, payload_for(mid, prompt, stream=True, tools=[tool], tool_choice=choice)) as stream:
        for event in events(stream):
            for item in event.get("choices", []):
                finish = item.get("finish_reason") or finish
                for delta in item.get("delta", {}).get("tool_calls", []):
                    part = pieces.setdefault(delta["index"], dict(id="", name="", arguments=""))
                    part["id"] += delta.get("id") or ""
                    part["name"] += delta.get("function", {}).get("name") or ""
                    part["arguments"] += delta.get("function", {}).get("arguments") or ""
    part = pieces.get(0, {})
    try:
        valid = (set(pieces) == {0} and finish == "tool_calls" and bool(part["id"])
                 and part["name"] == "lookup" and json.loads(part["arguments"]) == {"city": "Paris"})
    except (KeyError, ValueError):
        valid = False
    record(dict(task="streamed_tool", passed=valid, finish=finish, pieces=pieces))
    if valid:
        messages = [
            dict(role="user", content=prompt),
            dict(role="assistant", content=None, tool_calls=[
                dict(id=part["id"], type="function", function={key: part[key] for key in ("name", "arguments")})]),
            dict(role="tool", tool_call_id=part["id"], content='{"code":"COBALT-729"}'),
        ]
        reply = call(endpoint, payload_for(mid, "", messages=messages, tools=[tool], tool_choice="none"))
        content = reply["choices"][0]["message"].get("content") or ""
        record(dict(task="tool_result_roundtrip", passed="COBALT-729" in content, reply=content,
                    exact=content.strip() == "COBALT-729"))


def selected_gpu(status, expected):
    devices = [device for device in status.get("gpu_devices", []) if device.get("selected")]
    return len(devices) == 1 and devices[0]["name"].casefold() == expected.casefold()


def opencode_request(call, mid, exe, out, ctx, fixture, prompt, *, edit=False):
    home = fixture.parent.parent
    model = f"raptorllm/{mid}"
    cfg = home / "opencode.json"
    access = {"*": "deny", str(fixture): "allow", fixture.as_posix(): "allow", fixture.name: "allow"}
    permission = {"*": "deny", "read": access}
    if edit:
        permission["edit"] = access
    cfg.write_text(json.dumps({
        "enabled_providers": ["raptorllm"], "model": model, "permission": permission,
        "provider": {"raptorllm": {
            "npm": "@ai-sdk/openai-compatible", "name": "Raptor fixture",
            "options": {"baseURL": f"{call.url}/v1", "apiKey": "local-fixture"},
            "models": {mid: {"name": mid, "limit": {"context": ctx, "output": 512 if edit else 256}}},
        }},
    }), encoding="utf-8")
    inherited = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "PROGRAMFILES", "PROGRAMDATA"}
    env = {k: v for k, v in os.environ.items() if k.upper() in inherited}
    for name in ("HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME",
                 "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        env[name] = str(home)
    env.update(OPENCODE_CONFIG=str(cfg), OPENCODE_DISABLE_AUTOUPDATE="true",
               OPENCODE_DISABLE_MODELS_FETCH="true", OPENCODE_DISABLE_DEFAULT_PLUGINS="true",
               OPENCODE_DISABLE_LSP_DOWNLOAD="true", NO_PROXY="127.0.0.1,localhost")
    started = time.monotonic()
    proc = subprocess.run([exe, "run", "--standalone", "--format", "json", "--model", model, prompt],
                          env=env, cwd=fixture.parent, capture_output=True, timeout=240)
    elapsed = time.monotonic() - started
    out.with_suffix(".out").write_bytes(proc.stdout)
    out.with_suffix(".err").write_bytes(proc.stderr)
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith(b"{")]
    return proc.returncode, elapsed, rows


def opencode_tool(call, mid, exe, out, ctx):
    with TemporaryDirectory(prefix="raptor-opencode-") as tmp:
        fixture = Path(tmp) / "workspace" / "fixture.txt"
        fixture.parent.mkdir()
        fixture.write_text("ROBIN-483\n", encoding="utf-8")
        rc, seconds, rows = opencode_request(call, mid, exe, out, ctx, fixture,
                                              "Use the Read tool on fixture.txt in the current folder. "
                                              "Respond with only the code from that file.")
        read = [i for i, row in enumerate(rows) if row.get("type") == "tool_use"
                and row.get("part", {}).get("tool") == "read"
                and row["part"].get("state", {}).get("status") == "completed"
                and "ROBIN-483" in row["part"]["state"].get("output", "")]
        following = rows[read[0] + 1:] if read else ()
        reply = "".join(row.get("part", {}).get("text", "") for row in following if row.get("type") == "text")
        return dict(task="opencode_read", passed=rc == 0 and bool(read) and reply.strip() == "ROBIN-483",
                    rc=rc, seconds=seconds, tool_calls=len(read), reply=reply)


def opencode_edit(call, mid, exe, out, ctx):
    before = b'def total_price(unit_price, quantity):\n    return unit_price + quantity\n'
    after = before.replace(b" + ", b" * ")
    with TemporaryDirectory(prefix="raptor-opencode-edit-") as tmp:
        fixture = Path(tmp) / "workspace" / "prices.py"
        fixture.parent.mkdir()
        fixture.write_bytes(before)
        rc, seconds, rows = opencode_request(
            call, mid, exe, out, ctx, fixture,
            "Read prices.py, then edit only its return line so total_price multiplies the two arguments. "
            "Use the editing tool to update prices.py. Leave the function name and arguments intact.",
            edit=True)
        answer = fixture.read_bytes()
        out.with_suffix(".diff.txt").write_text(
            f"Expected exact bytes {after!r}\nObserved bytes {answer[:4096]!r}\n", encoding="utf-8")
        # Check byte equality before execution. Only the predetermined fixture can run.
        executed = False
        if answer == after:
            scope = {}
            exec(compile(answer, "prices.py", "exec"), {"__builtins__": {}}, scope)
            total_price = scope["total_price"]
            executed = all(total_price(price, quantity) == expected
                           for price, quantity, expected in ((7, 3, 21), (17, 0, 0), (-3, 4, -12)))
        tools = [row["part"]["tool"] for row in rows if row.get("type") == "tool_use"
                 and row["part"].get("state", {}).get("status") == "completed"]
        counts = [row["part"].get("tokens", {}).get("output")
                  for row in rows if row.get("type") == "step_finish"]
        tokens = sum(counts) if counts and all(isinstance(n, int) for n in counts) else None
        passed = rc == 0 and executed and "read" in tools and any(t in tools for t in ("edit", "apply_patch", "write"))
        return dict(task="opencode_edit", passed=passed, exact=answer == after, executable_check=executed,
                    tools=tools, rc=rc, seconds=seconds, output_tokens=tokens,
                    output_tokens_per_ms=tokens / (seconds * 1000) if passed and tokens is not None and seconds else None)


def compare_logprobs(baseline, candidate):
    count_a = baseline["usage"]["prompt_tokens"]
    count_b = candidate["usage"]["prompt_tokens"]
    if count_a != count_b:
        return dict(classification="prompt_token_count_changed", prompt_tokens=[count_a, count_b])
    choices = [result["choices"][0] for result in (baseline, candidate)]
    streams = [choice["logprobs"]["content"] for choice in choices]
    if not all(streams):
        raise ValueError("Missing greedy log probabilities")
    for index, rows in enumerate(zip(*streams)):
        a, b = rows
        if a["bytes"] == b["bytes"]:
            continue
        leaders = [row["top_logprobs"] for row in rows]
        margin = [top[0]["logprob"] - top[1]["logprob"] if len(top) >= 2 else None for top in leaders]
        leaders_changed = all(top for top in leaders) and leaders[0][0]["bytes"] != leaders[1][0]["bytes"]
        return dict(classification="top_rank_changed" if leaders_changed else "selected_token_changed",
                    first_token=index + 1, baseline=a, candidate=b, top_two_logprob_margin=margin)
    if len(streams[0]) != len(streams[1]):
        return dict(classification="completion_length_changed", completion_tokens=[len(stream) for stream in streams],
                    finish_reason=[choice["finish_reason"] for choice in choices])
    return dict(classification="identical_greedy_token_bytes", completion_tokens=len(streams[0]))


def plain_parity(a, name, model, env, mid, record):
    """Catch the first token difference with matching preceding token bytes, without drafting."""
    scenarios = ("audit", "code")
    results = {}
    overrides = {"DISABLE_MTP": "1", "PROMPT_LOOKUP": "0", "DRAFT": "off"}
    env = env | {"RAPTOR_" + key: value for key, value in overrides.items()}
    for arm, folder in (("baseline", a.compare_plain_to), ("candidate", a.folder)):
        bench_control.idle(300)
        engine = folder / "raptor-server.exe"
        trial = env.copy()
        if arm == "baseline":
            trial.pop("RAPTOR_STOCK_DIR", None)
        with desktop(engine, model, trial, a.gpu, a.max_ctx, a.out / f"{name}-plain-{arm}.log") as (client, found):
            if found != mid:
                raise ValueError(f"Unexpected model for the {arm} server")
            for index, workload in enumerate(scenarios):
                body = payload_for(mid, gpu_bench.prompt(workload), logprobs=True, top_logprobs=4, max_tokens=96,
                                   repeat_penalty=1)
                result = client("/v1/chat/completions", body)
                active = client(f"{client.management}/status")["active"]
                backend = active["backend"].lower() if active else ""
                if "vulkan" not in backend or (a.official_runtime and
                        (arm == "candidate") != ("vulkan (llama.cpp b13865," in backend)):
                    raise RuntimeError(f"{arm} logprob diagnostic used unexpected backend {backend!r}")
                results[arm, workload] = result
                report = dict(task="plain_logprobs", arm=arm, workload=workload, active=active, response=result)
                (a.out / f"{name}-plain-{arm}-{index}.json").write_text(json.dumps(report), encoding="utf-8")
                client(f"{client.management}/models/{quote(mid)}/sleep", {})
    for workload in scenarios:
        result = compare_logprobs(results["baseline", workload], results["candidate", workload])
        record(dict(task="plain_logprob_diff", workload=workload, **result))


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


def exercise(call, mid, record, contexts, clients, *, repeat_edits=True, batch_tokens=0, expected_backend="vulkan"):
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

    def retrieval(text):
        started = time.monotonic()
        first = None
        answer = []
        usage = {}
        timings = {}
        body = payload(text, stream=True, stream_options={"include_usage": True})
        with call.open(endpoint, body) as response:
            for event in events(response):
                usage = event.get("usage") or usage
                timings = event.get("timings") or timings
                for choice in event.get("choices", []):
                    content = choice.get("delta", {}).get("content")
                    if content:
                        first = first or time.monotonic()
                        answer.append(content)
        if usage["prompt_tokens_details"]["dropped_tokens"]:
            raise ValueError("Protected retrieval prompt was trimmed")
        return dict(text="".join(answer).strip(), usage=usage, seconds=time.monotonic() - started,
                    ttft_ms=(first - started) * 1000 if first is not None else None,
                    prompt_ms=timings.get("prompt_ms"))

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
            passed=expected_backend in active["backend"].lower(),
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
            r = retrieval(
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
    unload_start = time.monotonic()
    slept = call("/v1/raptor/models/" + mid + "/sleep", {})
    record(
        dict(
            task="unload",
            sleep_ms=(time.monotonic() - unload_start) * 1000,
            passed=slept["status"] == "warm_sleep" and not call(status).get("active"),
        )
    )


def model_source(args, name):
    return getattr(args, f"{name.lower()}_dir")


def memory_delta(baseline, current):
    return {key: current[key] - old if old is not None and current.get(key) is not None else None
            for key, old in baseline.items()}


def memory_probe(pid):
    command = r"""
$ErrorActionPreference = 'Stop'
$proc = Get-Process -Id $args[0]
$gpu = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
    Where-Object Name -Like ("pid_" + $proc.Id + "_*"))
$data = @{private_bytes = $proc.PrivateMemorySize64; dedicated_bytes = $null; shared_bytes = $null}
if ($gpu.Count -gt 0) {
    $data.dedicated_bytes = ($gpu | Measure-Object DedicatedUsage -Sum).Sum
    $data.shared_bytes = ($gpu | Measure-Object SharedUsage -Sum).Sum
}
$data | ConvertTo-Json -Compress
"""
    # Only the owned server PID is inserted into the generated command.
    if type(pid) is not int or pid <= 0:
        raise ValueError("Expected a positive process ID")
    command = command.replace("$args[0]", str(pid))
    result = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", command], timeout=30)
    return json.loads(result)


def soak(call, ids, ctx, hours, memory_budget, baseline, record):
    end = time.monotonic() + hours * 3600
    path = "/v1/chat/completions"
    status = "/v1/raptor/status"
    cycle = 0
    previous_load = None
    while time.monotonic() < end:
        cycle += 1
        for index, mid in enumerate((ids[0], ids[1], ids[0])):
            marker = str(50000 + cycle * 3 + index)
            prompt = f"Remember the number {marker}." + " blue" * (ctx - 1024)
            prompt += "\nReturn only the number you were asked to remember."
            started = time.monotonic()
            response = call(path, payload_for(mid, prompt))
            usage = response["usage"]
            loaded = call(status)["active"]
            found = (response["choices"][0]["message"]["content"] or "").strip()
            record(dict(task="soak_long", model=mid, cycle=cycle, usage=usage,
                        seconds=time.monotonic() - started, load_id=loaded["load_id"],
                        passed=found == marker and loaded["id"] == mid
                        and "vulkan" in loaded["backend"].lower() and loaded["load_id"] != previous_load
                        and usage["prompt_tokens_details"]["dropped_tokens"] == 0))
            previous_load = loaded["load_id"]
            abort = call(path, payload_for(mid, "Write at least a hundred numbered lines about gardening.",
                                           stream=True, max_tokens=512), stream=True)
            started = time.monotonic()
            reply = call(path, payload_for(mid, "Reply only with the capital city of France."))
            record(dict(task="soak_disconnect_recovery", model=mid, cycle=cycle,
                        seconds=time.monotonic() - started, passed=abort is not None
                        and "paris" in (reply["choices"][0]["message"]["content"] or "").lower()))
        call(f"/v1/raptor/models/{quote(ids[0])}/sleep", {})
        unloaded = not call(status).get("active")
        memory = memory_probe(call.pid)
        delta = memory_delta(baseline, memory)
        record(dict(task="soak_post_unload", cycle=cycle, memory=memory, delta=delta,
                    passed=unloaded and None not in delta.values()
                    and max(delta.values()) <= memory_budget * 1024**2))


def native_window(a, model, mid, env, record, expected_backend="vulkan"):
    report = a.out / (mid + "-desktop.json")
    cmd = [a.folder / "RaptorLLM.exe", "--gpu", a.gpu, "--max-ctx", str(a.max_ctx),
           "--models-dir", model.parent, "--smoke-model", mid, "--smoke-report", report]
    started = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, timeout=480)
    report.with_suffix(".out").write_bytes(proc.stdout)
    report.with_suffix(".err").write_bytes(proc.stderr)
    data = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {}
    marks = [data.get(key) for key in ("stop_ack_ms", "prefill_drain_ms", "retry_ready_ms")]
    usage = data.get("retry_usage") or {}
    prompt = usage.get("prompt_tokens_details", {})
    if model.with_name(MUSE_DFLASH[0]).is_file():
        record(dict(task="native_dflash", passed=b"DFlash-2 drafter attached" in proc.stderr))
    record(dict(task="native_window", seconds=time.monotonic() - started, report=data,
                passed=proc.returncode == 0 and data.get("error") == "" and data.get("unloaded") is True
                and data.get("version") == (a.folder / "version.txt").read_text(encoding="utf-8").strip()
                and data.get("model") == mid and expected_backend in data.get("backend", "").lower()
                and selected_gpu(data, a.gpu) and "hello" in data.get("reply", "").lower()
                and "cobalt" in data.get("retry_reply", "").lower() and usage.get("prompt_tokens", 0) >= 4096
                and prompt.get("cached_tokens") == 0 and prompt.get("dropped_tokens") == 0
                and data.get("stopped_decode") is True and all(isinstance(v, (int, float)) for v in marks)
                and 0 <= marks[0] <= marks[2] and 0 <= marks[1] <= marks[2]))


def switch_test(a):
    """Measure first load, immediate reuse and two replacements in one process."""
    with (library("Muse", a.muse_dir, a.staging_dir) as (muse, env),
          library("Qwen", a.qwen_dir, a.staging_dir) as (qwen, _)):
        for filename, size in MODELS["Qwen"][1]:
            os.link(qwen.parent / filename, muse.parent / filename)
            if (muse.parent / filename).stat().st_size != size:
                raise ValueError("Unexpected shard size")
        bench_control.idle(300)
        env["XDG_CACHE_HOME"] = str(a.out.resolve() / "switch-pipelines")
        expected_backend = "vulkan"
        if a.official_runtime:
            env["RAPTOR_STOCK_DIR"] = str(a.official_runtime)
            expected_backend = "vulkan (llama.cpp b13865,"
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
            failures = []

            def record(row):
                print(json.dumps(row), file=out, flush=True)
                if not row.get("passed"):
                    failures.append(row["task"])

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
                    and expected_backend in active["backend"].lower()
                    and "paris"
                    in (answer["choices"][0]["message"]["content"] or "").lower()
                    and (active["load_id"] == previous) == (stage == "repeat")
                )
                record(dict(task=stage, model=mid, backend=active["backend"], load=active["load_id"], seconds=elapsed,
                            usage=answer["usage"], passed=passed))
                previous = active["load_id"]
                if not passed:
                    raise RuntimeError(f"Unexpected model or output during {stage}")
            started = time.monotonic()
            call("/v1/raptor/models/" + ids[0] + "/sleep", {})
            sleep_ms = (time.monotonic() - started) * 1000
            if call("/v1/raptor/status").get("active"):
                raise RuntimeError("Could not unload after switching")
            baseline = memory_probe(call.pid)
            record(dict(task="short_switch_post_unload", sleep_ms=sleep_ms, memory=baseline, passed=True))
            if a.soak_hours:
                soak(call, ids, a.max_ctx, a.soak_hours, a.post_unload_budget_mib, baseline, record)
            if failures:
                raise RuntimeError(f"Switch or soak checks failed: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-window", action="store_true",
                        help="Include packaged desktop, hardware, memory and API route checks with the default runtime")
    parser.add_argument("--official-runtime", type=Path,
                        help="Load the pinned Vulkan runtime and check desktop, CLI and API identity")
    parser.add_argument("--muse-dflash", type=Path, help="Verify and stage the approved DFlash2 file for Muse only")
    parser.add_argument("--muse-dir", type=Path, help="Directory containing the approved Muse file")
    parser.add_argument("--qwen-dir", type=Path, help="Directory containing both approved Qwen shards")
    parser.add_argument("--ora-dir", type=Path, help="Directory containing the approved Muse Ora file")
    parser.add_argument("--staging-dir", type=Path, help="Existing directory on the model volume for temporary hard links")
    parser.add_argument("--opencode", type=Path,
                        help="Installed OpenCode executable. Enables native window and OpenCode package acceptance.")
    parser.add_argument("--coding-edits", action="store_true",
                        help="Run and score an actual OpenCode file edit with an executable check")
    parser.add_argument("--compare-plain-to", type=Path,
                        help="Directory with a prior packaged server for separate greedy logprob diagnostics")
    parser.add_argument("--soak-hours", type=float, default=0,
                        help="Run repeated long prompts, model switches and disconnects after the short switch test")
    parser.add_argument("--post-unload-budget-mib", type=int, default=512,
                        help="Allowed increase in each memory counter over the short switch baseline")
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=BASELINE_MODELS
    )
    parser.add_argument(
        "--contexts",
        type=int,
        nargs="+",
        default=[2048, 4096, 8192, 16384, 32768, 65536],
    )
    parser.add_argument("--max-ctx", type=int, default=16384)
    parser.add_argument("--reservation-timeout", type=int, default=0,
                        help="Seconds to wait for the shared GPU reservation before starting validation")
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
    if a.official_runtime:
        if a.muse_dflash:
            parser.error("The official runtime does not support an external draft")
        a.official_runtime = a.official_runtime.resolve(strict=True)
        if not (a.official_runtime / "raptor-stock.dll").is_file():
            parser.error("Expected the directory prepared by official_runtime.py")
    if a.muse_dflash and ("Muse" not in a.models or a.compare_plain_to or a.switch):
        parser.error("--muse-dflash requires Muse and a separate run from plain or switch tests")
    if a.reservation_timeout < 0:
        parser.error("Expected a nonnegative reservation timeout")
    if a.batch_tokens < 0 or a.batch_tokens > a.max_ctx - 512:
        parser.error("Invalid batch completion length")
    if a.switch and not set(BASELINE_MODELS).issubset(a.models):
        parser.error("Switching needs the Muse and Qwen baseline models")
    if "Ora" in a.models and a.ora_dir is None:
        parser.error("--models Ora needs --ora-dir")
    if not 0 <= a.soak_hours < float("inf") or a.post_unload_budget_mib < 0:
        parser.error("Expected a finite soak duration and nonnegative memory budget")
    if a.soak_hours and not a.switch:
        parser.error("The soak uses the short switch baseline. Pass --switch.")
    if a.coding_edits and not a.opencode:
        parser.error("--coding-edits needs --opencode")
    a.folder = a.folder.resolve(strict=True)
    a.out = a.out.resolve()
    if a.compare_plain_to:
        a.compare_plain_to = a.compare_plain_to.resolve(strict=True)
    if a.opencode:
        a.opencode = a.opencode.resolve(strict=True)
        if a.opencode.suffix.lower() != ".exe":
            parser.error("--opencode needs the native opencode.exe")
    if min(a.contexts + [a.max_ctx]) < 1024:
        parser.error("Minimum context 1024")
    failures = []
    check_package = bool(a.native_window or a.opencode or a.official_runtime)
    with bench_control.reservation(a.reservation_timeout):
        a.out.mkdir(parents=True, exist_ok=False)
        if check_package:
            bench_control.idle(300)
            artifacts = ("RaptorLLM.exe", "raptor-cli.exe", "raptor-server.exe")
            hashes = {name: hashlib.sha256((a.folder / name).read_bytes()).hexdigest() for name in artifacts}
            with TemporaryDirectory(prefix="raptor-hardware-") as home:
                hw = subprocess.run([a.folder / "raptor-cli.exe", "--gpu", a.gpu, "hw", "--measure"],
                                    env=isolated_environment(home), capture_output=True, timeout=90, check=True)
            (a.out / "hardware.txt").write_bytes(hw.stdout)
            selected = [line for line in hw.stdout.decode(errors="replace").splitlines()
                        if line.strip().endswith("*") and a.gpu.casefold() in line.casefold()]
            if len(selected) != 1:
                raise RuntimeError("CLI hardware report did not select the requested GPU")
            (a.out / "package.json").write_text(json.dumps(
                dict(windows=platform.platform(), gpu=a.gpu, sha256=hashes, idle=bench_control.sample())),
                encoding="utf-8")
        for name in a.models:
            with (a.out / (name + ".jsonl")).open("x", encoding="utf8") as out:

                def record(row, name=name, out=out):
                    if row.get("passed") is False:
                        failures.append((name, row["task"]))
                    print(json.dumps(row), file=out, flush=True)
                    print(name, row["task"], row.get("passed", ""), flush=True)

                def attempt(task, check, *args):
                    try:
                        check(*args)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as err:
                        record(dict(task=task, passed=False, reason=str(err)))

                try:
                    draft = a.muse_dflash if name == "Muse" else None
                    with library(name, model_source(a, name), a.staging_dir, dflash=draft) as (model, env):
                        env["XDG_CACHE_HOME"] = str(a.out.resolve() / "pipelines")
                        bench_control.idle(300)
                        mid = model.name.removesuffix(".gguf").split("-00001-of-")[0]
                        if draft:
                            env["RAPTOR_DFLASH_SAMPLING"] = "greedy"
                        expected_backend = "vulkan"
                        if a.official_runtime:
                            env["RAPTOR_STOCK_DIR"] = str(a.official_runtime)
                            expected_backend = "vulkan (llama.cpp b13865,"
                        if check_package or draft:
                            attempt("native_window", native_window, a, model, mid, env, record, expected_backend)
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
                        if draft:
                            cmd.extend(["--dflash-model", model.with_name(draft.name)])
                        proc = subprocess.run(
                            cmd, env=env, capture_output=True, timeout=480
                        )
                        (a.out / (name + "-cli.out")).write_bytes(proc.stdout)
                        (a.out / (name + "-cli.err")).write_bytes(proc.stderr)
                        record(
                            dict(
                                task="cli",
                                passed=proc.returncode == 0 and b"paris" in proc.stdout.lower()
                                and b" on " + expected_backend.encode() in proc.stderr.lower() and model.name.encode() in proc.stderr
                                and (not draft or b"DFlash-2 drafter attached" in proc.stderr)
                                and (name != "Qwen" or b"MTP head attached" in proc.stderr),
                            )
                        )
                        with desktop(
                            a.folder / "raptor-server.exe",
                            model,
                            env,
                            a.gpu,
                            a.max_ctx,
                            a.out / (name + ".log"),
                            count=2 if draft else 1,
                        ) as (call, discovered):
                            expected = sorted([mid, draft.stem]) if draft else mid
                            if discovered != expected:
                                raise RuntimeError(f"Expected {expected}, discovered {discovered}")
                            if check_package or draft:
                                attempt("package_routes", package_routes, call, mid, a.gpu, record)
                            if draft:
                                active = call("/v1/raptor/status").get("active") or {}
                                memory = active.get("draft_memory") or {}
                                record(dict(task="api_dflash", passed=active.get("id") == mid
                                            and (memory.get("dflash_device_bytes") or 0) > 0))
                            if a.opencode:
                                attempt("opencode_read", lambda: record(
                                    opencode_tool(call, mid, a.opencode, a.out / (name + "-opencode"), a.max_ctx)
                                ))
                                if a.coding_edits:
                                    attempt("opencode_edit", lambda: record(
                                        opencode_edit(call, mid, a.opencode, a.out / (name + "-edit"), a.max_ctx)
                                    ))
                            if check_package and call("/v1/raptor/status").get("active"):
                                record(dict(task="api_loaded", memory=memory_probe(call.pid)))
                            exercise(
                                call,
                                mid,
                                record,
                                a.contexts,
                                a.clients,
                                expected_backend=expected_backend,
                                repeat_edits=not a.single_retrieval,
                                batch_tokens=a.batch_tokens,
                            )
                            if check_package:
                                record(dict(task="api_post_unload", memory=memory_probe(call.pid),
                                            passed=not call("/v1/raptor/status").get("active")))
                        if a.opencode:
                            record(dict(task="post_process_idle", **bench_control.idle(120)))
                        if a.compare_plain_to:
                            attempt("plain_logprobs", plain_parity, a, name, model, env, mid, record)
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
