import unittest

if __package__:
    from .tune_placement import candidates, choose
else:
    from tune_placement import candidates, choose


class PlacementTest(unittest.TestCase):
    def test_no_forced_cpu_without_spill(self):
        for layout in ({}, {"dense_spill": False}, {"host_layers": 0, "cpu_layers": 0}):
            self.assertEqual(candidates(layout), {})
        self.assertIn("split_ffn", candidates({"dense_spill": True}))
        self.assertIn("cpu_overflow", candidates({"host_layers": 10, "cpu_layers": 0}))
        partial = dict(host_layers=15, cpu_layers=0, host_mib=6240, vram_layers=25, slots=31)
        self.assertNotIn("more_cache", candidates(dict(partial, host_budget_mib=6500)))
        plans = candidates(dict(partial, host_budget_mib=14500))
        self.assertEqual(plans["more_cache"], {"OCAK_QWEN4_GTT_EXPERTS_MB": "7072"})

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
