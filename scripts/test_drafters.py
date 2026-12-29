"""Offline checks for independent pack releases."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import drafters as d


class DrafterTests(unittest.TestCase):
    def test_v1_and_v2_pack_validation(self):
        target = dict(arch="fixture", moe=False, vocab=32, fingerprint="a" * 64)
        v1 = dict(version=1, target=target, rules=[([1, 2, 3], [4])])
        v2 = dict(version=2, target=target, rules=[([1, 2], [3, 4])], profiles=[11], caps=[1, 2, 3, 5])
        for pack in (v1, v2):
            d.validate_pack(pack, 100)
        d.validate_pack(dict(v2, template_sha256="b" * 64), 100)
        for value in ("Z" * 64, "bad", 123):
            with self.assertRaises(ValueError):
                d.validate_pack(dict(v2, template_sha256=value), 100)
        for change in (dict(profiles=[]), dict(profiles=[99]), dict(caps=[1, 2, 3, 6]),
                       dict(rules=[([1, 2], [32])]), dict(version=3)):
            with self.assertRaises(ValueError):
                d.validate_pack(dict(v2, **change), 100)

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
        src = d.ROOT / "models/muse-glimmer-1-5-30b/1.0.0"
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

    def test_new_qwen_report_requires_native_proposals(self):
        source = d.ROOT / "models/qwen4-35b-a3b/1.0.0"
        d.load(source)
        with TemporaryDirectory() as temp:
            folder = Path(temp) / source.parent.name / "1.0.1"
            folder.mkdir(parents=True)
            for name in ("details.json", "pack.raptor", "runs.jsonl"):
                (folder / name).write_bytes((source / name).read_bytes())
            with self.assertRaisesRegex(ValueError, "did not contribute"):
                d.load(folder)
            report = folder / "runs.jsonl"
            header, *rows = map(json.loads, report.read_text(encoding="utf-8").splitlines())
            for r in rows:
                r["draft_sources"] = {"native": {"proposed": r["drafted"]}}
            def save():
                report.write_text("\n".join(map(json.dumps, [header, *rows])), encoding="utf-8")
            save()
            d.load(folder)
            rows[-1]["draft_sources"]["native"]["proposed"] = 0
            save()
            with self.assertRaisesRegex(ValueError, "did not contribute"):
                d.load(folder)

    def test_rejects_failed_results_before_publication(self):
        entry = d.load(next((d.ROOT / "models").glob("*/*/pack.raptor")).parent)
        for task, field in [(t, "matched") for t in d.TASKS] + [("copy", "correct")]:
            bad = copy.deepcopy(entry)
            bad[task][field] = False
            with patch.object(d.subprocess, "check_output") as lookup, patch.object(d.subprocess, "run") as publish:
                with self.assertRaises(ValueError):
                    d.publish([entry, bad], "0" * 40)
                lookup.assert_not_called()
                publish.assert_not_called()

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
