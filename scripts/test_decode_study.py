import unittest

from scripts.decode_study import compare, summarize
from scripts.expert_profile import priorities


class DiagnosticTests(unittest.TestCase):
    def test_priorities_favor_boundary_reuse(self):
        lines = [line for i in range(64) for line in ["0 1", f"1 {i % 4}"]]
        a, b = priorities(lines, 2, 4, 2)
        self.assertLess(a, b)
        self.assertEqual(priorities(["0 1", "1 1"] * 32, 2, 4, 2), [100, 100])
        for bad in [lines[:-1], lines[1:], lines[:16], ["0 1 1", "1 2 3"] * 32]:
            with self.assertRaises(ValueError):
                priorities(bad, 2, 4, 2)

    def test_no_average_of_rates_or_credit_for_partial_work(self):
        header = dict(rows=1, tokens=96, backend="Vulkan", model="test", kv="q4", ctx=16384)
        first = dict(seconds=1, token_hashes=["a" * 64], cached_tokens=[0], prompt_lengths=[42])
        last = dict(first, seconds=3, token_hashes=["b" * 64])
        solo = summarize([header, first, last], 1, 96, 2)
        self.assertEqual(solo["aggregate_tps"], 48)
        for report in [[header, first], [header, first, dict(last, cached_tokens=[16])],
                       [header, first, dict(last, seconds=float("nan"))]]:
            with self.assertRaises(ValueError):
                summarize(report, 1, 96, 2)
        shared = summarize([dict(header, rows=2),
                            dict(seconds=2, token_hashes=solo["hashes"], cached_tokens=[0, 0],
                                 prompt_lengths=[42, 42])], 2, 96, 2)
        self.assertEqual(compare(solo, shared), 100)
        for change in [dict(hashes=shared["hashes"][::-1]), dict(kv="q8"), dict(lengths=[42, 41])]:
            with self.assertRaises(ValueError):
                compare(solo, dict(shared, **change))
