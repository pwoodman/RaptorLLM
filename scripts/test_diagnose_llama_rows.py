"""CPU tests for the forced-prefix comparison and mismatch reporting."""
import unittest

from scripts import diagnose_llama_rows as probe

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "NumPy required for logits")
class RowComparison(unittest.TestCase):
    def test_replays_only_serial_prefixes_and_reports_partial_blocks(self):
        history = []
        calls = []

        def record(pos, ids, verify=False):
            if verify:
                self.assertTrue(all(serial for _, serial in history[:pos]))
                calls.append((pos, ids))
            history[pos:] = [(token, not verify) for token in ids]
            logits = np.zeros((len(ids) if verify else 1, 3), dtype=np.float32)
            logits[:, 1] = 2
            if verify and pos == 518:
                logits[1, 2] = 3
            return logits

        result = probe.compare(record, [2] * 514, 7, 4)
        self.assertEqual(calls, [(518, [1] * 3), (514, [1] * 4)])
        self.assertEqual(result["mismatches"], [6])
        self.assertEqual(result["serial_sha256"], probe.token_hash([1] * 7))
        self.assertEqual([r["index"] for r in result["rows"]], list(range(1, 7)))
        mismatch = result["rows"][-1]
        self.assertEqual(mismatch["serial_gap"], 2)
        self.assertEqual(mismatch["batch_gap"], 1)
        self.assertEqual(mismatch["max_abs"], 3)

    def test_logits_can_differ_without_token_changes(self):
        def scores(pos, ids, verify=False):
            out = np.zeros((len(ids) if verify else 1, 2), dtype=np.float32)
            out[:, 0] = 3 if verify else 2
            return out

        result = probe.compare(scores, [0], 2, 16)
        self.assertEqual(result["mismatches"], [])
        self.assertEqual(result["max_abs"], 1)
        self.assertEqual(len(result["rows"]), 1)


if __name__ == "__main__":
    unittest.main()
