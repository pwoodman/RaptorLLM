"""Isolated native ABI probe for the official adapter. Only synthetic weights."""
import ctypes as c
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest


def tiny_decoder(path):
    """GGUF v3, one F32 causal layer with predictable token transitions."""
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    def table(kind, entries):
        return struct.pack("<IIQ", 9, kind, len(entries)) + b"".join(entries)

    vocab = ["<unk>", "<s>", "</s>", "▁"] + [chr(i) for i in range(97, 123)] + [".", ","]
    metadata = {
        "general.architecture": struct.pack("<I", 8) + string("llama"),
        "tokenizer.ggml.model": struct.pack("<I", 8) + string("llama"),
        "tokenizer.ggml.tokens": table(8, list(map(string, vocab))),
        "tokenizer.ggml.scores": table(6, [bytes(4)] * 32),
        "tokenizer.ggml.token_type": table(5, [struct.pack("<i", i) for i in [2, 3, 3] + [1] * 29]),
        "llama.attention.layer_norm_rms_epsilon": struct.pack("<If", 6, 1e-5),
    }
    for key, value in {"context_length": 512, "embedding_length": 32, "feed_forward_length": 32,
                       "block_count": 1, "attention.head_count": 1, "attention.head_count_kv": 1}.items():
        metadata["llama." + key] = struct.pack("<II", 4, value)

    projection = struct.pack("<1024f", *(float(i // 32 == i % 32) for i in range(1024)))
    norm = struct.pack("<32f", *([1.] * 32))
    # Low IDs repeat for lookup tests. High IDs advance after each step
    # so Drive can match a new suffix after its plain-token warmup.
    output = [0.] * 1024
    for token in range(32):
        successor = token if token < 10 else (token + 1 if token < 31 else 10)
        output[successor * 32 + token] = 1.
    layers = {"token_embd": projection, "output_norm": norm, "output": struct.pack("<1024f", *output)}
    for key in ["attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down"]:
        layers["blk.0." + key] = norm if key.endswith("norm") else projection

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(layers), len(metadata)))
    for key, raw in metadata.items():
        header.extend(string(key) + raw)
    offset = 0
    for key, raw in layers.items():
        shape = [32] if len(raw) == len(norm) else [32, 32]
        header.extend(string(key + ".weight") + struct.pack("<I", len(shape)))
        header.extend(struct.pack("<" + "Q" * len(shape), *shape) + struct.pack("<IQ", 0, offset))
        offset += len(raw)
    header.extend(bytes(-len(header) % 32))
    path.write_bytes(header + b"".join(layers.values()))


u32 = c.c_uint32
token_ptr = c.POINTER(u32)
row_ptr = c.POINTER(c.c_float)
handle = c.c_void_p
index_ptr = c.POINTER(c.c_int)
Row = c.c_float * 32


class CpuSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(sys.argv[1]).resolve(strict=True)
        if sys.platform == "win32":
            cls.omp = c.CDLL(str(root / "libomp.dll"), winmode=0x900)
            cls.api = c.CDLL(str(root / "raptor-stock.dll"), winmode=0x900)
            cpu = root / "ggml-cpu-haswell.dll"
        else:
            cls.api = c.CDLL(str(root / "libraptor-stock.so"))
            cpu = root / "libggml-cpu-haswell.so"
        api = cls.api
        for function in ("enable_vulkan", "control", "predict", "rollback", "hidden"):
            getattr(api, "stock_" + function)
        api.stock_init_cpu.argtypes = [c.c_char_p]
        if api.stock_init_cpu(str(cpu).encode()) != 1386502:
            raise RuntimeError("unexpected adapter revision")
        api.stock_device.restype = c.c_char_p
        api.stock_device.argtypes = [u32]
        if api.stock_device(0) is not None:
            raise RuntimeError("CPU registration loaded Vulkan")
        cls.root = root
        api.stock_open.argtypes = [c.c_char_p, u32, u32, u32, c.c_int, u32, index_ptr, index_ptr]
        api.stock_open.restype = handle
        api.stock_close.argtypes = [handle]
        api.stock_close.restype = None
        api.stock_reset.argtypes = [handle]
        api.stock_reset.restype = None
        api.stock_decode.argtypes = [handle, token_ptr, u32, u32, row_ptr, u32, row_ptr]
        api.stock_can_verify.argtypes = [handle]
        api.stock_verify.argtypes = [handle, token_ptr, u32, u32, c.POINTER(row_ptr), u32]
        api.stock_trim.argtypes = [handle, u32]
        api.stock_control.argtypes = [handle, handle, handle]
        api.stock_control.restype = None

    def test_cpu_libraries_resolve_to_the_verified_directory(self):
        # Check actual loader resolution in this fresh process. A matching
        # module name in another installation must never pass this check.
        if sys.platform == "win32":
            kernel = c.WinDLL("kernel32", use_last_error=True)
            kernel.GetModuleHandleW.argtypes = [c.c_wchar_p]
            kernel.GetModuleHandleW.restype = handle
            kernel.GetModuleFileNameW.argtypes = [handle, c.c_wchar_p, u32]
            kernel.GetModuleFileNameW.restype = u32
            self.assertFalse(kernel.GetModuleHandleW("ggml-vulkan.dll"))
            for name in ("libomp.dll", "ggml-base.dll", "ggml.dll", "llama.dll", "ggml-cpu-haswell.dll"):
                module = kernel.GetModuleHandleW(name)
                self.assertTrue(module, name)
                path = c.create_unicode_buffer(32768)
                self.assertIn(kernel.GetModuleFileNameW(module, path, len(path)), range(1, len(path)))
                self.assertTrue(Path(path.value).samefile(self.root / name), path.value)
        else:
            paths = {Path(fields[5]) for line in Path("/proc/self/maps").read_text().splitlines()
                     if len(fields := line.split(maxsplit=5)) == 6 and fields[5].startswith("/")}
            self.assertFalse(any(path.name == "libggml-vulkan.so" for path in paths))
            for name in ("libggml-base.so.1", "libggml.so.1", "libllama.so.1", "libggml-cpu-haswell.so"):
                self.assertEqual({path for path in paths if path.name == name}, {self.root / name})

    def test_invalid_settings_before_io(self):
        for device, ctx, batch, host in [(0, 1, 1, 0), (2**32-1, 1, 1, 1),
                                         (2**32-1, 0, 1, 0), (2**32-1, 1, 0, 0)]:
            width, error = c.c_int(0), c.c_int(0)
            self.assertFalse(self.api.stock_open(b"", device, ctx, batch, 8, host, c.byref(width), c.byref(error)))
            self.assertEqual(error.value, 1)

    def test_synthetic_decode_verify_cancel_and_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.gguf"
            tiny_decoder(path)
            width, error = c.c_int(0), c.c_int(0)
            session = self.api.stock_open(str(path).encode(), 2**32-1, 256, 256, 32, 0, c.byref(width), c.byref(error))
            self.assertTrue(session, f"stock_open failed at stage {error.value}")
            try:
                row = Row()
                self.assertEqual(self.api.stock_decode(session, (u32*3)(1, 4, 5), 3, 0, row, 32, None), 0)
                self.assertTrue(all(map(math.isfinite, row)))
                self.assertEqual(max(range(32), key=row.__getitem__), 5)
                self.assertEqual(self.api.stock_can_verify(session), 1)
                # Propose a matching first token and a rejected second one.
                rows = [Row() for _ in range(3)]
                outputs = (row_ptr*3)(*rows)
                batch = (u32*3)(5, 5, 8)
                self.assertEqual(self.api.stock_verify(session, batch, 1, 3, outputs, 32), -106)
                self.assertEqual(self.api.stock_verify(session, batch, 3, 255, outputs, 32), -100)
                self.assertEqual(self.api.stock_verify(session, batch, 3, 3, (row_ptr*3)(), 32), -102)
                self.assertEqual(self.api.stock_verify(session, batch, 3, 3, outputs, 31), -101)
                self.assertEqual(self.api.stock_verify(session, batch, 3, 3, outputs, 32), 0)
                self.assertEqual([max(range(32), key=r.__getitem__) for r in rows], [5, 5, 8])
                self.assertNotEqual(self.api.stock_trim(session, 3), 0)
                self.assertNotEqual(self.api.stock_trim(session, 6), 0)
                self.assertEqual(self.api.stock_trim(session, 5), 0)
                self.assertNotEqual(self.api.stock_trim(session, 5), 0)
                corrected = Row()
                self.assertEqual(self.api.stock_decode(session, (u32*1)(5), 1, 5, corrected, 32, None), 0)
                self.api.stock_reset(session)
                expected = Row()
                fresh = (u32*6)(1, 4, 5, 5, 5, 5)
                self.assertEqual(self.api.stock_decode(session, fresh, 6, 0, expected, 32, None), 0)
                for actual, reference in zip(corrected, expected):
                    self.assertAlmostEqual(actual, reference, places=5)
                self.api.stock_reset(session)
                abort = c.CFUNCTYPE(c.c_bool, handle)(lambda _: True)
                self.api.stock_control(session, abort, None)
                self.assertEqual(self.api.stock_decode(session, fresh, 6, 0, row, 32, None), 2)
                self.api.stock_control(session, None, None)
                self.api.stock_reset(session)
                self.assertEqual(self.api.stock_decode(session, fresh, 6, 0, row, 32, None), 0)
                self.assertEqual(list(row), list(expected))
                self.assertEqual(self.api.stock_verify(session, batch, 3, 6, outputs, 32), 0)
                self.api.stock_reset(session)
                self.assertNotEqual(self.api.stock_trim(session, 7), 0)
                self.assertEqual(self.api.stock_decode(session, fresh, 6, 0, row, 32, None), 0)
                self.assertEqual(list(row), list(expected))
            finally:
                self.api.stock_close(session)


if __name__ == "__main__":
    if sys.argv[1] == "--fixture":
        tiny_decoder(Path(sys.argv[2]))
    else:
        unittest.main(argv=sys.argv[:1])
