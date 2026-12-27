"""Offline coverage for timing gates and calibration. No model access."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import bench_control as c
from . import tune_runtime as t
from . import validate_windows as verify


def comparison():
    return [
        dict(
            workload="code",
            variant=v,
            prefill=501,
            decode=110 if v == "B" else 100,
            cached=0,
            contended=False,
            runtime={"dropped": 0, "ctx": 16384, "kv": "q8"},
            input_tokens=100,
            output_tokens=96,
            stdout_sha256="a" * 64,
            native_drafted=10,
            mtp_attached=True,
            mtp_warnings=[],
        )
        for v in "ABBA" * 3
    ]


class Calibration(unittest.TestCase):
    def test_blocks(self):
        rows = comparison()
        self.assertIsNone(c.paired(rows[:4], "decode")["interval95"])
        result = c.paired(rows, "decode")
        self.assertAlmostEqual(result["interval95"][0], 0.10)
        with self.assertRaises(ValueError):
            c.paired(rows[1:], "decode")

    def test_rejects_invalid_winners(self):
        self.assertAlmostEqual(t.qualify(comparison(), ["code"], True), 0.10)
        for field, value in [
            ("decode", 95),
            ("stdout_sha256", "bad"),
            ("output_tokens", 90),
            ("cached", 1),
            ("contended", True),
            ("native_drafted", 0),
            ("mtp_attached", False),
            ("decode", float("nan")),
            ("runtime", {"dropped": 1, "ctx": 16384, "kv": "q8"}),
            ("runtime", {"dropped": 0, "ctx": 8192, "kv": "q8"}),
            ("runtime", {"dropped": 0, "ctx": 16384, "kv": "q4"}),
            ("variant", "A"),
            ("prefill", 0),
            ("mtp_warnings", ["rejected"]),
            ("prefill", 10),
        ]:
            rows = comparison()
            rows[2][field] = value
            self.assertIsNone(t.qualify(rows, ["code"], True), field)

    def test_can_target_prefill_without_sacrificing_decode(self):
        rows = comparison()
        for r in rows:
            r["prefill"], r["decode"] = r["decode"], r["prefill"]
        self.assertIsNone(t.qualify(rows, ["code"], True))
        self.assertAlmostEqual(
            t.qualify(rows, ["code"], True, objective="prefill"), 0.10
        )
        rows[2]["decode"] = 200
        self.assertIsNone(t.qualify(rows, ["code"], True, objective="prefill"))

    def test_profile_validation(self):
        key = {
            "gpu": "example",
            "driver": "a",
            "model_revision": "b",
            "cli_sha256": "c",
            "ctx": 16384,
        }
        profile = {
            "identity": copy.copy(key),
            "winner": "depth-2",
            "scores": {"depth-2": 0.08},
        }
        self.assertEqual(t.options(profile, key), {"OCAK_MTP_DRAFTS": "2"})
        with self.assertRaises(ValueError):
            t.options(profile | {"scores": {}}, key)
        for field in key:
            with self.assertRaises(ValueError):
                t.options(profile, key | {field: "changed"})
        for bad in ["mixed", "q8", "unknown"]:
            with self.assertRaises(ValueError):
                t.options(profile | {"winner": bad}, key)

    def test_another_runner_is_busy_even_between_processes(self):
        with patch.object(
            c,
            "sample",
            return_value={"cpu": 1, "gpu": 0, "dedicated_bytes": 0, "other_runners": 1},
        ):
            with self.assertRaises(RuntimeError):
                c.idle(0)

    def test_busy_refusal(self):
        with patch.object(
            c, "sample", return_value=dict(cpu=95, gpu=0, dedicated_bytes=0)
        ):
            with self.assertRaises(RuntimeError):
                c.idle(0)


class IsolatedLibrary(unittest.TestCase):
    def test_requires_complete_pair_and_only_links_approved_files(self):
        fixture = ("test-snapshot", [("first.gguf", 4), ("second.gguf", 3)])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(Path, "home", return_value=Path(tmp)),
            patch.dict(verify.MODELS, {"synthetic": fixture}),
            patch.dict(os.environ, {"RAPTOR_DRAFT": "on", "OCAK_GPU": "wrong"}),
        ):
            folder = Path(tmp) / ".cache/huggingface/hub" / fixture[0]
            folder.mkdir(parents=True)
            (folder / "first.gguf").write_bytes(b"test")
            (folder / "second.gguf.part").write_bytes(b"abc")
            (folder / "unrelated.gguf").write_bytes(b"abc")
            for data in [None, b"ab"]:
                if data is not None:
                    (folder / "second.gguf").write_bytes(data)
                with self.assertRaises(FileNotFoundError), verify.library("synthetic"):
                    self.fail("accepted missing or truncated shard")
            (folder / "second.gguf").write_bytes(b"abc")
            with verify.library("synthetic") as (model, env):
                self.assertEqual(model.name, "first.gguf")
                self.assertEqual(
                    sorted(p.name for p in model.parent.iterdir()),
                    ["first.gguf", "second.gguf"],
                )
                self.assertNotIn("OCAK_GPU", env)
                self.assertNotIn("RAPTOR_DRAFT", env)
                self.assertEqual(Path(env["USERPROFILE"]), model.parent.parent)
            self.assertFalse(model.exists())
            self.assertEqual((folder / "first.gguf").read_bytes(), b"test")

    def test_messages_tool_requires_one_correct_call(self):
        part = {"type": "tool_use", "name": "lookup", "input": {"city": "Paris"}}
        for parts, expected in [
            ([part], True),
            ([], False),
            ([part, part], False),
            ([part | {"input": {"city": "Rome"}}], False),
        ]:

            def fake(path, req, parts=parts):
                self.assertEqual(path, "/v1/messages")
                self.assertEqual(req["tool_choice"], {"type": "tool", "name": "lookup"})
                return {"stop_reason": "tool_use", "content": parts}

            out = []
            verify.check_messages_tool(fake, "test", out.append)
            self.assertEqual(out[0]["passed"], expected)

    def test_dropped_tokens_are_never_accepted(self):
        def fake_call(path, data):
            return {
                "choices": [{"message": {"content": "Paris"}}],
                "usage": {"prompt_tokens_details": {"dropped_tokens": 1}},
            }

        with self.assertRaisesRegex(ValueError, "trimmed"):
            verify.exercise(fake_call, "fake", self.fail, [], [])


class SustainedBatchTests(unittest.TestCase):
    def test_counts_actual_tokens_and_rejects_short_responses(self):
        def chat(text, max_tokens):
            n = max_tokens - int("day 2 " in text)
            return dict(text="sample", seconds=.2, usage=dict(
                completion_tokens=n, prompt_tokens_details=dict(cached_tokens=16)))

        self.assertTrue(verify.sustained_batch(chat, 1, 64)["passed"])
        group = verify.sustained_batch(chat, 2, 64)
        self.assertFalse(group["passed"])
        self.assertEqual(group["output_tokens"], [64, 63])
        self.assertAlmostEqual(group["aggregate_output_per_second"] * group["wall_s"], 127)
