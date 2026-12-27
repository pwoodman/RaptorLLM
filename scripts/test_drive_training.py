import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.drive_training import DOMAINS, PARTS, bounds, bundled_study, curriculum, metrics, partition, prepare, reject_reuse, report, sha, summarize


def observations(test):
    return [dict(id=t["id"], family=t["family"], domain=t["domain"], arm=arm, valid=True,
                 tokens_sha256="tokens", text_sha256="text", cache=0, output=100,
                 proposed=0 if arm == "off" else 80, accepted=0 if arm == "off" else 75)
            for t in test for arm in ("off", "baseline", "candidate")]


class SplitTests(unittest.TestCase):
    def test_grouped_deterministic_full_coverage(self):
        rows = curriculum()
        parts = partition(rows)
        self.assertEqual(parts, partition(reversed(rows)))
        self.assertEqual(sum(map(len, parts.values())), len(rows))
        owners = {}
        for part, tasks in parts.items():
            self.assertEqual({t["domain"] for t in tasks}, set(DOMAINS))
            for row in tasks:
                self.assertEqual(owners.setdefault(row["family"], part), part)
        self.assertNotEqual(parts, partition(rows, 7))

    def test_retired_prompts_never_reenter_study(self):
        old = partition(curriculum())
        study = partition(bundled_study(), 123)
        retired = {r["family"] for r in old["test"]}
        self.assertFalse(retired.intersection(r["family"] for r in bundled_study()))
        from scripts.drive_curriculum import evaluation
        retired.update(r["family"] for r in evaluation())
        self.assertFalse(retired.intersection(r["family"] for r in bundled_study()))
        self.assertEqual(partition(bundled_study(), 42), study)
        for domain in DOMAINS:
            families = {r["family"] for r in study["test"] if r["domain"] == domain}
            self.assertGreaterEqual(len(families), 100)
            for part in ("train", "dev"):
                original = {r["id"] for r in old[part] if r["domain"] == domain}
                expanded = {r["id"] for r in study[part] if r["domain"] == domain}
                self.assertTrue(original < expanded)
                self.assertGreaterEqual(len(expanded - original), 8)

    def test_retired_file_quarantine(self):
        old = partition(curriculum())["test"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            path.write_text(json.dumps(old))
            reject_reuse(bundled_study(), [path])
            for key in ("family", "prompt", "id"):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "retired"):
                    reject_reuse([dict(bundled_study()[0], **{key: old[0][key].upper()})], [path])

    def test_conflicts(self):
        rows = curriculum()
        for bad in (dict(id=rows[0]["id"]), dict(domain="other"), dict(family=" "),
                    dict(split="train"), dict(prompt="  " + rows[0]["prompt"].swapcase())):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                partition(rows + [dict(rows[1], **{"id": "extra", "prompt": "fresh prompt", **bad})])
        rows[0]["prompt"] = 'Find "kiwi" in tray 9'
        rows[1]["prompt"] = 'Find "pear" in tray 13'
        with self.assertRaisesRegex(ValueError, "value variants"):
            partition(rows)

    def test_pin_families(self):
        pinned = [dict(r, split=p) for p, tasks in partition(curriculum()).items() for r in tasks]
        self.assertEqual(partition(pinned, 13), partition(pinned, 28))
        alias = dict(pinned[0], id="variant", prompt="A translation", split="test")
        with self.assertRaises(ValueError):
            partition(pinned + [alias])

    def test_frozen_manifest_and_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            split = root / "split"
            manifest = prepare(curriculum(), split, 42)
            self.assertEqual(set(manifest["sha256"]), set(PARTS))
            (root / "pack").write_bytes(b"test")
            (root / "frozen.json").write_text(json.dumps(dict(pack="pack", sha256=sha(b"test"), split=manifest["sha256"])))
            rows = observations(json.loads((split / "test.json").read_bytes()))
            (root / "results.jsonl").write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(set(report(root, split)), set(DOMAINS))
            self.assertIn("Held-out Drive results", (root / "report.md").read_text(encoding="utf-8"))
            (split / "test.json").write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError, "partition changed"):
                report(root, split)
            (root / "pack").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "pack changed"):
                report(root, split)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.test = partition(curriculum())["test"]
        self.rows = observations(self.test)

    def test_no_inflation_from_repeated_turns(self):
        score = summarize(self.rows, self.test)
        for item in score.values():
            self.assertTrue(item["screen"])
            self.assertFalse(item["sustained"])
        rows = [dict(self.rows[1], accepted=0), dict(self.rows[1], proposed=1, accepted=1)]
        self.assertEqual(metrics(rows)["mean_rate"], .5)
        self.assertEqual(bounds(rows, 100)["mean_rate"], .5)

    def test_zero_coverage_is_undefined(self):
        off = metrics(self.rows[::3])
        self.assertIsNone(off["token_rate"])
        self.assertIsNone(off["mean_rate"])
        self.assertEqual(off["output_share"], 0)
        empty = [dict(r, accepted=0, proposed=0) for r in self.rows]
        for d in summarize(empty, self.test).values():
            self.assertEqual(d["proposals_needed"], 100)
            self.assertEqual(d["families_reached"], 0)
            self.assertFalse(d["sustained"])

    def test_malformed_pairs(self):
        for bad in (self.rows[:-1], self.rows + [self.rows[1]], [dict(self.rows[0], cache=4)] + self.rows[1:]):
            with self.assertRaises(ValueError):
                summarize(bad, self.test)

    def test_abstention_and_divergence_fail(self):
        for change in (dict(text_sha256="bad"), dict(valid=False), dict(accepted=51, proposed=51)):
            rows = copy.deepcopy(self.rows)
            for r in rows:
                if r["arm"] == "candidate":
                    r.update(change)
            self.assertFalse(any(item["screen"] for item in summarize(rows, self.test).values()))
