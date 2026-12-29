import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import tune_placement as tune
    from .tune_placement import candidates, choose
else:
    import tune_placement as tune
    from tune_placement import candidates, choose


class PlacementTest(unittest.TestCase):
    def test_calibration_excludes_concurrent_runs_and_overrides(self):
        self.assertEqual(tune.LEGACY_ENV_PREFIX.encode("ascii"), bytes([79, 67, 65, 75, 95]))
        invocations = []
        overrides = []

        def fake(cmd, env, **kwargs):
            invocations.append(cmd[-1])
            overrides.append(env.get("RAPTOR_CPU_FFN"))
            self.assertFalse(any(k.upper().startswith(tune.LEGACY_ENV_PREFIX) for k in env))
            self.assertFalse(any(k.upper() in ("RAPTOR_MTP_FROM", "RAPTOR_DRAFT") for k in env))
            with self.assertRaises(OSError), tune.bench_control.reservation():
                self.fail("calibration released the GPU reservation early")
            if cmd[-1] == "hw":
                return subprocess.CompletedProcess(cmd, 0, b"[0] GPU (discrete, subgroup=32) *", b"")
            log = b"Loaded test on Vulkan in 100 ms\nprompt: 30 tok (cache=0) 120 tok/s | decode: 96 tok 30 tok/s"
            return subprocess.CompletedProcess(cmd, 0, b"test", log)

        with tempfile.TemporaryDirectory() as d:
            args = ["tune", "--cli", __file__, "--model", __file__, "--gpu", "GPU",
                    "--out", str(Path(d) / "result.json")]
            with (patch.object(sys, "argv", args),
                  patch.dict(os.environ, {"RAPTOR_MTP_FROM": "stale", "rApToR_DRAFT": "on",
                                          tune.LEGACY_ENV_PREFIX + "MTP_FROM": "stale",
                                          tune.LEGACY_ENV_PREFIX.lower() + "DRAFT": "on"}),
                  patch.object(tune, "candidates", return_value={"test_override": {"RAPTOR_CPU_FFN": "1"}}),
                  patch.object(tempfile, "gettempdir", return_value=d), patch.object(subprocess, "run", fake),
                  patch("sys.stdout")):
                tune.main()
                self.assertTrue(Path(args[-1]).is_file())
                with tune.bench_control.reservation():
                    pass
            self.assertEqual(invocations[0], "hw")
            self.assertGreater(len(invocations), 1)
            self.assertIn(None, overrides)
            self.assertIn("1", overrides)

    def test_no_forced_cpu_without_spill(self):
        for layout in ({}, {"dense_spill": False}, {"host_layers": 0, "cpu_layers": 0}):
            self.assertEqual(candidates(layout), {})
        self.assertIn("split_ffn", candidates({"dense_spill": True}))
        self.assertIn("cpu_overflow", candidates({"host_layers": 10, "cpu_layers": 0}))
        partial = dict(host_layers=15, cpu_layers=0, host_mib=6240, vram_layers=25, slots=31)
        self.assertNotIn("more_cache", candidates(dict(partial, host_budget_mib=6500)))
        self.assertNotIn("balance", candidates(partial))
        plans = candidates(dict(partial, host_budget_mib=14500), balance=True)
        self.assertEqual(plans["balance"], {"RAPTOR_CACHE_BALANCE": "1"})
        self.assertNotIn("balance", candidates(dict(partial, cpu_layers=2), balance=True))
        self.assertEqual(plans["more_cache"], {"RAPTOR_QWEN4_GTT_EXPERTS_MB": "7072"})

    def test_balance_needs_an_observed_placement_change(self):
        rows = [dict(work="code", policy=policy, cached=0, sha256="ok", input_tokens=10,
                     output_tokens=96, prefill=rate, decode=rate, host_layers=15, slots=34, cpu_layers=0)
                for policy, rate in [("auto", 10), ("balance", 12)] for _ in range(2)]
        self.assertEqual(choose(rows, ["code"], 2)[0], "auto")
        for entry in rows[2:]:
            entry.update(host_layers=16, slots=46)
        self.assertEqual(choose(rows, ["code"], 2)[0], "balance")
        rows[-1]["slots"] = 34
        self.assertEqual(choose(rows, ["code"], 2)[0], "auto")

    def test_recommendation_needs_all_samples_and_identical_text(self):
        workloads = ["code", "audit"]
        rows = [dict(work=work, policy=p, cached=0, sha256=work, input_tokens=70,
                     output_tokens=96, prefill=speed, decode=speed)
                for work in workloads for p, speed in [("auto", 10), ("host_gpu", 13)] for _ in range(2)]
        self.assertEqual(choose(rows, workloads, 2)[0], "host_gpu")
        self.assertEqual(choose(rows[:-1], workloads, 2)[0], "auto")
        for change in (dict(cached=1), dict(error="oom"), dict(sha256="bad"), dict(decode=5),
                       dict(output_tokens=32), dict(mtp_attached=False), dict(prefill=6)):
            self.assertEqual(choose(rows[:-1] + [rows[-1] | change], workloads, 2)[0], "auto")
