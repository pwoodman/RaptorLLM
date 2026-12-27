"""Offline checks for independent pack releases."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import drafters as d


class DrafterTests(unittest.TestCase):
    def test_version_order_and_paths(self):
        self.assertGreater(d.version("1.12.0"), d.version("1.9.1"))
        for bad in ("1", "2.3.a", "01.2.3", "../1.2.3"):
            with self.assertRaises(ValueError):
                d.version(bad)

    def test_benchmark_uses_only_drive_proposals(self):
        rows = [dict(variant=v, workload="code", cached=0, output_tokens=3, input_tokens=9,
                     stdout_sha256="f" * 64, prefill=4, decode=t, accepted=99, drafted=100,
                     drive_accepted=1, drive_proposed=2) for v, t in zip("ABBA", [10, 20, 18, 14])]
        result = d.measure(rows, "code")
        self.assertEqual((result["baseline"], result["output"]), (12, 19))
        self.assertEqual(d.acceptance(result), "2/4 (50.0%)")
        self.assertTrue(result["matched"])
        rows[-1]["stdout_sha256"] = "a" * 64
        self.assertFalse(d.measure(rows, "code")["matched"])
        for damaged in (rows[:-1], rows[::-1][1:], [dict(r, cached=1) for r in rows]):
            with self.assertRaises(ValueError):
                d.measure(damaged, "code")

    def test_bad_measurement_cannot_relabel_another_pack(self):
        src = next((d.ROOT / "models").glob("*/*/pack.raptor")).parent
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "sample" / "1.0.0"
            folder.mkdir(parents=True)
            for name in ("details.json", "pack.raptor", "runs.jsonl"):
                (folder / name).write_bytes((src / name).read_bytes())
            d.load(folder)
            with (folder / "pack.raptor").open("ab") as file:
                file.write(b" ")
            with self.assertRaises(ValueError):
                d.load(folder)

    def test_preserves_installer_and_never_reuses_changed_version(self):
        entry = d.load(next((d.ROOT / "models").glob("*/*/pack.raptor")).parent)
        tag = d.tag(entry)
        existing = [[dict(tag_name=tag, draft=False, assets=[
            dict(name=tag + ".raptor", digest="sha256:" + entry["sha256"])])]]
        with patch.object(d.subprocess, "check_output", return_value=json.dumps(existing)), \
                patch.object(d.subprocess, "run") as release:
            d.publish([entry], "0" * 40)
            release.assert_not_called()
            changed = copy.copy(entry)
            changed["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                d.publish([changed], "0" * 40)
            release.assert_not_called()
            with patch.object(d.subprocess, "check_output", return_value="[]"):
                d.publish([entry], "0" * 40)
                self.assertIn("--latest=false", release.call_args.args[0])
