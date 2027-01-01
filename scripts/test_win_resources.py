"""Synthetic Python child only. No model loading or accelerator work."""
import ctypes as c
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts import win_resources as w


def child(code, timeout=10):
    return w.capture([sys.executable, "-I", "-c", code], env=os.environ.copy(), timeout=timeout)


class WinResourcesTests(unittest.TestCase):
    def test_child_output_and_exit_status(self):
        proc, report = child("import sys; sys.stdout.buffer.write(b'\\xff'*200000); "
                             "sys.stderr.buffer.write(b'warn'); sys.exit(7)")
        self.assertEqual((proc.stdout, proc.stderr, proc.returncode), (b"\xff"*200000, b"warn", 7))
        json.dumps(report, allow_nan=False)
        for name, metric in report["metrics"].items():
            self.assertEqual(name in report["missing"], metric["samples"] == 0)
            self.assertEqual(name in report["missing"], metric["peak"] is None)

    def test_timeout_terminates_child(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            child("import time; time.sleep(30)", timeout=0.25)

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_host_sampling(self):
        proc, report = child("import time; memory = bytearray(10_000_000); time.sleep(2)")
        self.assertEqual(proc.returncode, 0)
        self.assertGreaterEqual(report["samples"], 2, report)
        for name in ("private_bytes", "working_set_bytes"):
            self.assertGreater(report["metrics"][name]["peak"], 10_000_000, report)
        self.assertIsNotNone(report["metrics"]["cpu_pct"]["mean"], report)

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_absent_gpu_counters_do_not_disable_host(self):
        with patch.object(w, "read_gpu", side_effect=OSError("GPU counters unavailable")):
            proc, report = child("import time; time.sleep(0.75)")
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(set(w.GPU) <= set(report["missing"]))
        self.assertTrue(any("unavailable" in error for error in report["errors"]))
        self.assertGreater(report["metrics"]["working_set_bytes"]["peak"], 0)

    def test_wildcard_filters_exact_pid_and_status(self):
        items = (w.Item * 5)(
            w.Item("pid_123_luid_a", w.Value(0, 99)),
            w.Item("pid_12_luid_a", w.Value(0, 0)),
            w.Item("pid_12_luid_b", w.Value(1, 14)),
            w.Item("pid_12_luid_c", w.Value(5, 71)),
            w.Item("pid_12_luid_d", w.Value(0, float("nan"))),
        )

        def read(counter, flags, size, count, buf):
            if buf is None:
                c.cast(size, c.POINTER(w.DWORD))[0] = c.sizeof(items)
                return 0x800007D2
            c.cast(count, c.POINTER(w.DWORD))[0] = len(items)
            c.memmove(buf, items, c.sizeof(items))
            return 0

        self.assertEqual(w.formatted(read, None, "pid_12_"), [0, 14])
        self.assertEqual(w.formatted(read, None, "pid_1_"), [])

    def test_gpu_rate_needs_two_samples_and_uses_busiest_engine(self):
        def read(counter, flags, size, count, buf):
            raise AssertionError("Only simulated counter values are allowed")

        def functions(library, name, *types):
            if name == "PdhGetFormattedCounterArrayW":
                return read
            return lambda *args: 0

        # Both memory counters are gauges. Utilization needs two observations.
        mock_data = [[10, 12], [0], [32.5, 48.0], [7, 10], [1, 20]]
        errors = set()
        values = {key: [] for key in w.GPU}
        with (patch.object(w.c, "WinDLL", create=True), patch.object(w, "function", functions),
              patch.object(w, "formatted", side_effect=mock_data) as reader, w.ExitStack() as stack):
            sample = w.read_gpu(stack, 31, errors)
            sample(values)
            self.assertEqual(values["gpu_pct"], [])
            sample(values)
            self.assertTrue(all(call.args[2] == "pid_31_" for call in reader.call_args_list))
        self.assertFalse(errors)
        self.assertEqual(values, {"gpu_pct": [48.0], "dedicated_bytes": [22, 17], "shared_bytes": [0, 21]})


if __name__ == "__main__":
    unittest.main()
