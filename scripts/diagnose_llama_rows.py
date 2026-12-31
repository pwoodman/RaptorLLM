"""Compare forced-prefix Muse logits on serial and batched HIP or CUDA execution.

Run on Windows with NumPy, a matching rll ABI 2 library and the verify_prompt
example from raptor-tok. This numerical diagnostic never times throughput.
"""
import argparse
from contextlib import contextmanager, ExitStack
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

if __package__:
    from . import bench_control, gpu_bench, validate_windows
else:
    import bench_control
    import gpu_bench
    import validate_windows


def token_hash(ids):
    return hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def session(library, vendor, model, draft, ctx, vocab):
    """Use a single loaded context and one CPU logits buffer per decode."""
    import numpy as np

    with ExitStack() as stack:
        sdk = os.environ.get(vendor.upper() + "_PATH")
        paths = [library.parent]
        if sdk:
            paths.extend(Path(sdk) / sub for sub in ("bin/x64", "bin"))
        for path in paths:
            if path.is_dir():
                stack.enter_context(os.add_dll_directory(str(path.resolve())))
        dll = c.CDLL(str(library))
        if dll.rll_abi() != 2:
            raise RuntimeError("Expected rll ABI 2")
        ptr, num, string, token = c.c_void_p, c.c_int, c.c_char_p, c.c_uint32
        dll.rll_open.argtypes = [ptr, string, string, string, string, num, num, num, ptr]
        dll.rll_decode.argtypes = [ptr, num, ptr, num, num, ptr]
        dll.rll_close.argtypes = [ptr]
        dll.rll_close.restype = None
        dll.rll_error.restype = string
        dll.rll_device.argtypes = [ptr]
        dll.rll_device.restype = string
        if draft:
            dll.rll_history.argtypes = [ptr, ptr]
        engine = ptr()
        backend = b"ROCm" if vendor == "hip" else b"CUDA"
        memory = (c.c_uint64 * 6)()
        if dll.rll_open(c.byref(engine), os.fsencode(model), os.fsencode(draft) if draft else None,
                        backend, None, ctx, vocab, 15, memory):
            raise RuntimeError(dll.rll_error())
        stack.callback(dll.rll_close, engine)

        def decode(pos, ids, verify=False):
            n = len(ids)
            rows = n if verify else 1
            out = np.empty((rows, vocab), np.float32)
            if dll.rll_decode(engine, pos, (token * n)(*ids), n, rows, out.ctypes.data):
                raise RuntimeError(dll.rll_error())
            if not np.isfinite(out).all():
                raise ValueError(f"Nonfinite logits at position {pos}")
            if draft and verify:
                # Resolve pending verification to the anchor. The next reverse
                # block starts before that row and discards the anchor as well.
                committed = dll.rll_history(engine, c.byref(ptr()))
                if committed != pos + 1:
                    raise RuntimeError(f"Expected {pos + 1} paired history rows, got {committed}")
            return out

        yield decode, dll.rll_device(engine).decode(), list(memory)


def compare(decode, prompt, count, width):
    """Regenerate serial KV, then replace disjoint blocks from right to left."""
    import numpy as np

    for start in range(0, len(prompt), 512):
        first = decode(start, prompt[start:start + 512])[0]
    serial = [first]
    forced = [int(first.argmax())]
    for index in range(count - 1):
        row = decode(len(prompt) + index, [forced[index]])[0]
        serial.append(row)
        forced.append(int(row.argmax()))

    rows = []
    # Everything preceding a block is still serial. Feed the last generated
    # token as padding when available, but never score beyond the requested run.
    for start in reversed(range(0, count - 1, width)):
        block = forced[start:start + width]
        batched = decode(len(prompt) + start, block, verify=True)
        for offset, row in enumerate(batched):
            index = start + offset + 1
            if index >= count:
                break
            ref = serial[index]
            delta = row - ref
            i, k = forced[index], int(row.argmax())
            top = np.partition(ref, -2)[-2:]
            rows.append(dict(index=index, offset=offset, batch_rows=len(block), serial=i, batch=k,
                             serial_margin=float(top[1] - top[0]), max_abs=float(np.abs(delta).max()),
                             rms=float(np.sqrt(np.mean(delta ** 2))), serial_gap=float(ref[i] - ref[k]),
                             batch_gap=float(row[k] - row[i])))
    rows.sort(key=lambda item: item["index"])
    mismatch = [r["index"] for r in rows if r["serial"] != r["batch"]]
    return dict(width=width, serial_sha256=token_hash(forced), mismatches=mismatch,
                max_abs=max(r["max_abs"] for r in rows), median_rms=statistics.median(r["rms"] for r in rows),
                rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path, help="raptor_llama.dll")
    parser.add_argument("--vendor", required=True, choices=["hip", "cuda"])
    parser.add_argument("--prompt-helper", type=Path, required=True, help="verify_prompt.exe")
    parser.add_argument("--muse-dir", required=True, type=Path)
    parser.add_argument("--draft", type=Path, help="Optional approved Muse DFlash2 checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="New local JSON report")
    parser.add_argument("--widths", nargs="+", type=int, default=[16, 8, 4, 2], choices=range(2, 17))
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Report already exists")
    if os.name != "nt":
        parser.error("GPU idle checks and DLL loading require Windows")
    if not 2 <= args.tokens < args.ctx <= 2**31 - 1:
        parser.error("Invalid token or context count")
    library = args.library.resolve(strict=True)
    helper = args.prompt_helper.resolve(strict=True)
    text = gpu_bench.prompt("code")
    for key in list(os.environ):
        if key.upper().startswith(("RAPTOR_", "LLAMA_", "GGML_", gpu_bench.LEGACY_ENV_PREFIX)):
            del os.environ[key]
    with validate_windows.library("Muse", args.muse_dir, dflash=args.draft) as (model, env):
        draft = model.with_name(args.draft.name) if args.draft else None
        encoded = json.loads(subprocess.check_output([helper, model, text], env=env, timeout=120))
        prompt, vocab = encoded["ids"], encoded["vocab"]
        if not prompt or not 2 <= vocab <= 2**31 - 1 or any(i < 0 or i >= vocab for i in prompt):
            raise ValueError("Invalid vocabulary or prompt IDs")
        if len(prompt) + args.tokens > args.ctx:
            raise ValueError("Prompt and requested output exceed context capacity")
        report = dict(vendor=args.vendor, context=args.ctx, output_tokens=args.tokens,
                      input_tokens=len(prompt), input_sha256=token_hash(prompt), model=model.name,
                      model_bytes=model.stat().st_size, draft=draft.name if draft else None,
                      draft_sha256=validate_windows.MUSE_DFLASH[2] if draft else None,
                      library_sha256=file_hash(library), renderer_sha256=file_hash(helper), results=[])
        with bench_control.reservation(1800):
            bench_control.idle(300)
            with session(library, args.vendor, model, draft, args.ctx, vocab) as (decode, device, memory):
                report.update(device=device, allocation_bytes=memory)
                for width in args.widths:
                    result = compare(decode, prompt, args.tokens, width)
                    if report["results"] and result["serial_sha256"] != report["results"][0]["serial_sha256"]:
                        raise RuntimeError("Serial reference changed across widths")
                    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)
                    report["results"].append(result)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
