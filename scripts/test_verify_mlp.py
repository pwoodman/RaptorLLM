"""Exercise the HIP/CUDA verifier with a synthetic quantized dense model.

Put the pinned llama.cpp gguf-py directory on PYTHONPATH, then pass the path
to the built raptor_llama library and hip or cuda. No external model is loaded.
"""
import argparse
import ctypes as c
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import bench_control
else:
    import bench_control


TYPES = ("IQ2_S", "IQ3_S", "IQ3_XXS", "Q4_K")
# Warm both shapes, then alternate. The unsupported final width must fall back.
WIDTHS = (8, 8, 8, 16, 16, 16, 8, 16, 8, 16, 7)
VOCAB = 260


def fixture(path):
    import gguf
    import numpy as np

    dim, hidden = 1280, 256
    rng = np.random.default_rng(4218)
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_tokenizer_model("llama")
    writer.add_token_list(["<unk>", "<s>", "</s>", "<mask>"] + [f"<0x{i:02X}>" for i in range(256)])
    writer.add_token_types([2, 3, 3, 3] + [6] * 256)
    writer.add_token_scores([0.] * VOCAB)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_context_length(2048)
    writer.add_embedding_length(dim)
    writer.add_block_count(len(TYPES))
    writer.add_head_count(dim // 64)
    writer.add_head_count_kv(dim // 64)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_feed_forward_length(hidden)
    writer.add_tensor("token_embd.weight", rng.standard_normal((VOCAB, dim), dtype=np.float32))
    writer.add_tensor("output.weight", rng.standard_normal((VOCAB, dim), dtype=np.float32) / np.float32(dim ** 0.5))
    writer.add_tensor("output_norm.weight", np.ones(dim, np.float32))
    for layer, name in enumerate(TYPES):
        prefix = f"blk.{layer}."
        for part in ("attn", "ffn"):
            writer.add_tensor(prefix + part + "_norm.weight", np.ones(dim, np.float32))
        for part in ("attn_q", "attn_k", "attn_v", "attn_output"):
            writer.add_tensor(prefix + part + ".weight", np.zeros((dim, dim), np.float32))
        writer.add_tensor(prefix + "ffn_down.weight", rng.standard_normal((dim, hidden), dtype=np.float32) / 32)
        typ = gguf.GGMLQuantizationType[name]
        # Five K blocks per row exercise both the loop and an incomplete
        # warp tile. Keep the half scales finite with independent gate/up.
        scale = {"IQ2_S": 0.001, "IQ3_S": 0.0004, "IQ3_XXS": 0.0004, "Q4_K": 0.00022}[name]
        blocks = dim // gguf.GGML_QUANT_SIZES[typ][0]
        scale /= blocks ** 0.5
        for part in ("ffn_gate", "ffn_up"):
            raw = rng.integers(0, 256, (hidden * blocks, gguf.GGML_QUANT_SIZES[typ][1]), dtype=np.uint8)
            raw[:, :2].view(np.float16)[:] = scale
            if name == "Q4_K":
                raw[:, 2:4].view(np.float16)[:] = 7.5 * scale
            writer.add_tensor(prefix + part + ".weight", raw.reshape(hidden, -1), raw_dtype=typ)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def worker(library, vendor, dest):
    import numpy as np

    with TemporaryDirectory() as directory:
        target = Path(directory) / "synthetic-mlp.gguf"
        fixture(target)
        paths = [library.parent]
        if vendor == "hip" and "HIP_PATH" in os.environ:
            paths += [Path(os.environ["HIP_PATH"]) / part for part in ("bin/x64", "bin")]
        if vendor == "cuda" and "CUDA_PATH" in os.environ:
            paths += [Path(os.environ["CUDA_PATH"]) / part for part in ("bin/x64", "bin")]
        handles = [os.add_dll_directory(str(p)) for p in paths if os.name == "nt" and p.is_dir()]
        lib = c.CDLL(str(library))
        lib.rll_error.restype = c.c_char_p
        lib.rll_open.argtypes = [c.POINTER(c.c_void_p)] + [c.c_char_p]*4 + [c.c_int]*3 + [c.c_void_p]
        lib.rll_decode.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_int, c.c_int, c.c_void_p]
        lib.rll_close.argtypes = [c.c_void_p]
        lib.rll_close.restype = None
        ctx = c.c_void_p()
        backend = b"ROCm" if vendor == "hip" else b"CUDA"
        if lib.rll_open(c.byref(ctx), os.fsencode(target), None, backend, None, 2048, VOCAB, 15, (c.c_uint64*6)()):
            raise RuntimeError(lib.rll_error())
        try:
            logits = np.empty((sum(WIDTHS), VOCAB), np.float32)
            pos = 0
            for width in WIDTHS:
                ids = np.arange(pos + 4, pos + width + 4, dtype=np.uint32)
                if lib.rll_decode(ctx, pos, ids.ctypes.data, width, width, logits[pos:].ctypes.data):
                    raise RuntimeError(lib.rll_error())
                pos += width
            np.save(dest, logits)
        finally:
            lib.rll_close(ctx)
            for handle in handles:
                handle.close()


def main():
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("vendor", choices=("hip", "cuda"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.library.resolve(), args.vendor, args.worker)
    with TemporaryDirectory() as root, bench_control.reservation(1800):
        def run(name, mlp, graphs):
            dest = Path(root) / f"{name}.npy"
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("RAPTOR_", "OCAK_", "GGML_"))}
            env.update(HOME=root, RAPTOR_MODELS_DIR=root, RAPTORLLM_STATE_DIR=root, RAPTOR_LLAMA_VERBOSE="1",
                       RAPTOR_VERIFY_MLP=str(int(mlp)), RAPTOR_VERIFY_GRAPHS=str(int(graphs)), RAPTOR_VERIFY_TRACE="1")
            if not graphs:
                env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
            cmd = [sys.executable, __file__, str(args.library.resolve()), args.vendor, "--worker", str(dest)]
            result = subprocess.run(cmd, capture_output=True, env=env, timeout=180)
            log = result.stderr.decode(errors="replace").lower()
            if result.returncode:
                raise RuntimeError(log[-3500:])
            for width in (8, 16):
                for typ in TYPES:
                    expected = mlp and width == 8
                    if (f"raptor_verify_mlp width={width} type={typ.lower()}" in log) != expected:
                        raise AssertionError(f"{name} unexpected dispatch for {typ} at {width}\n{log[-1800:]}")
                for action in ("capture", "replay"):
                    if (f"raptor_verify_graph width={width} {action}" in log) != graphs:
                        raise AssertionError(f"{name} unexpected graph {action} at {width}\n{log[-1800:]}")
            if "raptor_verify_mlp width=7 " in log:
                raise AssertionError("unsupported width reached fused kernel")
            values = np.load(dest)
            if not np.isfinite(values).all() or np.std(values) < 0.1:
                raise AssertionError("invalid logits")
            return values

        reference = run("reference", False, False)
        fused = run("fused", True, False)
        replay = run("graphs", True, True)
        error = np.linalg.norm(fused - reference) / np.linalg.norm(reference)
        print(args.vendor, TYPES, "relative error", error, "maximum error", np.max(np.abs(fused - reference)))
        if error > 0.002:
            raise AssertionError("fused logits diverged")
        np.testing.assert_allclose(fused, reference, rtol=0.002, atol=0.015)
        np.testing.assert_allclose(replay, fused, rtol=1e-5, atol=1e-5)
        for candidate in (fused, replay):
            np.testing.assert_array_equal(candidate.argmax(axis=1), reference.argmax(axis=1))
        print("Verified fused 8-position dispatch, graph replay, greedy IDs and 7/16-position fallback.")


if __name__ == "__main__":
    main()
