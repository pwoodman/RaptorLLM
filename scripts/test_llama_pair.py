"""Check paired target/draft rewind, shortlist and graph changes using synthetic weights."""
import argparse
import ctypes as c
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .test_llama_backend import bench_control, fixture
else:
    from test_llama_backend import bench_control, fixture


def check(library, vendor, root):
    import numpy as np

    model, draft = root / "synthetic.gguf", root / "dflash-synthetic.gguf"
    fixture(model, False, "memory", large=True)
    fixture(draft, True, "outside", large=True)
    paths = [library.parent]
    sdk = os.getenv(vendor.upper() + "_PATH")
    if sdk:
        paths.extend(Path(sdk) / sub for sub in ("bin/x64", "bin"))
    handles = [os.add_dll_directory(str(path)) for path in paths if os.name == "nt" and path.is_dir()]
    dll = c.CDLL(str(library))
    ptr, num, string, token = c.c_void_p, c.c_int, c.c_char_p, c.c_uint32
    dll.rll_open.argtypes = [ptr, string, string, string, string, num, num, num, ptr]
    dll.rll_history.argtypes = [ptr, ptr]
    dll.rll_decode.argtypes = [ptr, num, ptr, num, num, ptr]
    dll.rll_greedy.argtypes = [ptr, num, ptr, num, ptr]
    dll.rll_propose.argtypes = [ptr, num, token, ptr, num]
    dll.rll_shortlist.argtypes = [ptr, token]
    dll.rll_shortlist.restype = None
    dll.rll_close.argtypes = [ptr]
    dll.rll_close.restype = None
    dll.rll_error.restype = string
    ctx = ptr()
    backend = b"ROCm" if vendor == "hip" else b"CUDA"
    vocab = 202048
    if dll.rll_open(c.byref(ctx), os.fsencode(model), os.fsencode(draft), backend, None, 2048, vocab, 15, (c.c_uint64*6)()):
        raise RuntimeError(dll.rll_error())

    def prefill(pos, ids):
        result = np.empty(vocab, np.float32)
        if dll.rll_decode(ctx, pos, (token*len(ids))(*ids), len(ids), 1, result.ctypes.data):
            raise RuntimeError(dll.rll_error())
        return result

    def propose(pos, limit):
        dll.rll_shortlist(ctx, limit)
        predicted = (token*15)()
        if dll.rll_propose(ctx, pos, 294, predicted, 15) != 15:
            raise RuntimeError(dll.rll_error())
        expected = 293 if limit else 150000
        if list(predicted) != [expected] * 15:
            raise AssertionError((limit, list(predicted)))

    try:
        prefix = [293] * 20
        suffix = [294] * 5
        prefill(0, prefix + [7] * 12)
        for limit in (0, 128000, 0):
            propose(32, limit)
        # End a request with 15 uncommitted verification rows. Only the
        # anchor can be included when borrowing the previous token IDs.
        if dll.rll_greedy(ctx, 32, (token*16)(294, *([150000]*15)), 16, (token*16)()):
            raise RuntimeError(dll.rll_error())
        ids = c.POINTER(token)()
        n = dll.rll_history(ctx, c.byref(ids))
        if n != 33 or ids[:n] != prefix + [7] * 12 + [294]:
            raise AssertionError(("unsafe history", n))
        warm = prefill(len(prefix), suffix)
        propose(25, 128000)
        cold = prefill(0, prefix + suffix)
        propose(25, 0)
        np.testing.assert_allclose(warm, cold, rtol=0.002, atol=0.002)
        changed = prefill(0, [294] * 20 + suffix)
        if np.allclose(changed, cold, rtol=0.002, atol=0.002):
            raise AssertionError("fixture did not exercise prior KV")
        print(vendor, "paired prefix and shortlist passed", float(np.abs(warm - cold).max()))
    finally:
        dll.rll_close(ctx)
        for handle in handles:
            handle.close()


def check_server(server, vendor, gpu, root):
    """Check catalogue pairing, warm turns and unload through an isolated API."""
    if __package__:
        from .validate_windows import desktop, isolated_environment
    else:
        from validate_windows import desktop, isolated_environment

    target = root / "models" / "synthetic-1B-UD-IQ3_XXS.gguf"
    draft = target.parent / "extra" / "dflash-synthetic-1B-INT4-Q4_K.gguf"
    draft.parent.mkdir(parents=True)
    fixture(target, False, "AB")
    fixture(draft, True, "A")
    env = isolated_environment(str(root))
    env.update(RAPTOR_LLAMA_BACKEND="auto", RAPTOR_LLAMA_PREFIX="1")
    mid = target.stem
    with desktop(server, target, env, gpu, 2048, root / "server.log", count=2) as (call, ids):
        status = "/v1/raptor/status"
        catalog = {m["id"]: m["companions"] for m in call(status)["models"]}
        if mid not in ids or catalog.get(mid) != [draft.stem]:
            raise AssertionError(catalog)
        request = dict(prompt="prefix test " * 10 + "test", model=mid, max_tokens=35,
                       temperature=0, seed=42, repeat_penalty=1)
        hits = []
        for warm in (False, True, True):
            result = call("/v1/completions", request)
            active = call(status)["active"]
            if (not active["backend"].startswith(f"llama-{vendor} (")
                    or not active["draft_memory"]["dflash_device_bytes"]):
                raise AssertionError(active)
            hits.append(result["timings"]["cache_n"])
            if (hits[-1] > 0) != warm or result["choices"][0]["text"] != ("AB" * 18)[:35]:
                raise AssertionError((hits, result))
        call(f"/v1/raptor/models/{mid}/sleep", {})
        if call(status).get("active"):
            raise AssertionError("paired model did not unload")
        print(vendor, "server cached tokens", hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("vendor", choices=("hip", "cuda"))
    parser.add_argument("--server", type=Path, help="Also test automatic pairing and warm API requests")
    parser.add_argument("--gpu", default="0", help="GPU selected by the packaged server")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, bench_control.reservation(1800):
        check(args.library.resolve(), args.vendor, Path(tmp))
        if args.server:
            check_server(args.server.resolve(), args.vendor, args.gpu, Path(tmp))
