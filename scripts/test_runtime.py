"""Offline coverage for timing gates and calibration. No model access."""

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import bench_control as c
from . import numbered_lookup as lookup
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


class GreedyDiagnostics(unittest.TestCase):
    def test_compare_reports_the_first_rank_change_after_a_shared_prefix(self):
        def step(token, alternative):
            best = dict(bytes=[token], logprob=-0.6)
            other = dict(bytes=[alternative], logprob=-0.8)
            return best | {"top_logprobs": [best, other]}

        def response(tokens, prompt=100):
            return dict(usage={"prompt_tokens": prompt},
                        choices=[dict(logprobs={"content": tokens}, finish_reason="length")])

        prefix = step(7, 8)
        control = response([prefix, step(9, 10)])
        candidate = response([prefix, step(10, 9)])
        diff = verify.compare_logprobs(control, candidate)
        self.assertEqual(diff["classification"], "top_rank_changed")
        self.assertEqual(diff["first_token"], 2)
        self.assertAlmostEqual(diff["top_two_logprob_margin"][0], 0.2)
        self.assertEqual(verify.compare_logprobs(control, control)["classification"], "identical_greedy_token_bytes")
        self.assertEqual(verify.compare_logprobs(control, response([prefix]))["classification"], "completion_length_changed")
        self.assertEqual(verify.compare_logprobs(control, response([prefix], 101))["classification"], "prompt_token_count_changed")

    def test_numbered_trial_requires_fresh_exact_output_and_token_evidence(self):
        from io import BytesIO
        from types import SimpleNamespace

        messages, expected = lookup.numbered_copy()
        self.assertEqual(messages[-2]["tool_calls"][0]["id"], messages[-1]["tool_call_id"])
        self.assertTrue(messages[-1]["content"].splitlines()[1].startswith("1: def "))
        body = dict(choices=[{"message": {"content": expected + "\n"}}], timings={},
                    usage={"completion_tokens": 203, "prompt_tokens_details": {"cached_tokens": 0, "dropped_tokens": 0}})
        trace = {"id": "fake", "generated_token_sha256": "a" * 64, "numbered_lookup_verifications": 3}

        def response(*args, **kwargs):
            self.assertEqual(kwargs["headers"], {"x-raptor-source": "chat"})
            self.assertEqual(args[1]["messages"], messages)
            stream = BytesIO(json.dumps(body).encode())
            stream.headers = {"x-raptor-trace-id": "fake"}
            return stream

        with patch.object(lookup, "request_traces", return_value={"fake": trace}):
            client = SimpleNamespace(open=response)
            result = lookup.greedy(client, "synthetic", messages, expected)
            self.assertTrue(result["passed"])
            self.assertEqual(result["token_sha256"], "a" * 64)
            self.assertEqual(result["number_verified"], 3)
            body["usage"]["prompt_tokens_details"]["cached_tokens"] = 16
            self.assertFalse(lookup.greedy(client, "synthetic", messages, expected)["passed"])


class Calibration(unittest.TestCase):
    def test_calibration_skips_experimental_kernels_unless_requested(self):
        for mode in ([], ["--require-mtp"]):
            with tempfile.TemporaryDirectory() as tmp:
                args = [
                    "tune_runtime.py", "--cli", "cli", "--model", "model",
                    "--gpu", "gpu", "--driver", "driver", "--directory", str(Path(tmp) / "trial"),
                    *mode,
                ]
                with (
                    patch.object(t.sys, "argv", args),
                    patch.object(t, "identity", return_value={"gpu": "gpu"}),
                    patch.object(t.subprocess, "run", return_value=t.subprocess.CompletedProcess([], 1)) as run,
                    patch("sys.stdout"),
                ):
                    self.assertEqual(t.main(), 2)
                trials = [cmd[cmd.index("--trial") + 1] for (cmd,), _ in run.call_args_list]
                self.assertTrue(trials)
                self.assertFalse(any(name.startswith("vk-") or name == "single-off" for name in trials))
                self.assertTrue(set(trials).isdisjoint(c.PERF_TRIALS))

    def test_kernel_profiles_are_opt_in_and_device_bound(self):
        key = {"gpu": "gpu-a", "driver": "one"}
        for name in ("vk-dot", "vk-verify", "vk-verify-q4k", "vk-rank", "vk-rank-depth-1"):
            profile = dict(identity=key, winner=name, scores={name: 0.05})
            self.assertEqual(t.options(profile, key), c.TRIALS[name])
            with self.assertRaises(ValueError):
                t.options(profile, dict(key, driver="two"))
            self.assertFalse(any("KV_QUANT" in k for k in c.TRIALS[name]))
        self.assertEqual(t.options(dict(identity=key, winner=None), key), {})

    def test_sparse_attention_profile_requires_long_prefill(self):
        name = "vk-sparse-bt4"
        for ctx, objective in ((16384, "prefill"), (32768, "decode"), (32768, "prefill")):
            key = {"gpu": "gpu-a", "ctx": ctx}
            profile = dict(identity=key, winner=name, scores={name: 0.18}, objective=objective)
            if ctx == 32768 and objective == "prefill":
                self.assertEqual(t.options(profile, key), {"RAPTOR_VK_SPARSE_BT4": "1"})
            else:
                with self.assertRaises(ValueError):
                    t.options(profile, key)

    def test_sparse_calibration_uses_the_long_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = [
                "tune_runtime.py", "--cli", "cli", "--model", "model", "--gpu", "gpu",
                "--driver", "driver", "--directory", str(Path(tmp) / "trial"), "--require-mtp",
                "--ctx", "32768", "--objective", "prefill", "--trials", "vk-sparse-bt4",
            ]
            with (
                patch.object(t.sys, "argv", args),
                patch.object(t, "identity", return_value={"gpu": "gpu", "ctx": 32768}),
                patch.object(t.subprocess, "run", return_value=t.subprocess.CompletedProcess([], 1)) as run,
                patch("sys.stdout"),
            ):
                self.assertEqual(t.main(), 2)
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--workloads") + 1:cmd.index("--trial")], ["context32k"])
            self.assertIn("--require-mtp", cmd)

    def test_screen_only_rejects_and_never_promotes(self):
        rows = comparison()
        self.assertTrue(t.improved_in_both_orders(rows[:4], "decode"))
        self.assertIsNone(t.qualify(rows[:4], ["code"], True))
        rows[2]["decode"] = 100
        self.assertFalse(t.improved_in_both_orders(rows[:4], "decode"))
        self.assertIsNone(t.qualify(rows, ["code"], True))
        rows = comparison()
        rows[-1]["runtime"]["token_sha256"] = "changed"
        self.assertIsNone(t.qualify(rows, ["code"], True))

    def test_kernel_calibration_runs_confirmation_only_after_wins(self):
        for wins in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "trial"
                args = [
                    "tune_runtime.py", "--cli", "cli", "--model", "model",
                    "--gpu", "gpu", "--driver", "driver", "--directory", str(out),
                    "--trials", "vk-verify-q4k",
                ]
                blocks = []

                def measure(cmd, **kwargs):
                    count = int(cmd[cmd.index("--blocks") + 1])
                    blocks.append(count)
                    rows = comparison()[:4 * count]
                    if not wins:
                        rows[2]["decode"] = 99
                    path = Path(cmd[cmd.index("--out") + 1])
                    with path.open("x", encoding="utf8") as f:
                        print("{}", file=f)
                        for task in ("audit", "code"):
                            for row in rows:
                                print(json.dumps(row | {"workload": task}), file=f)
                    return t.subprocess.CompletedProcess(cmd, 0)

                with (
                    patch.object(t.sys, "argv", args),
                    patch.object(t, "identity", return_value={"gpu": "gpu"}),
                    patch.object(t.subprocess, "run", side_effect=measure),
                ):
                    self.assertEqual(t.main(), 0 if wins else 2)
                self.assertEqual(blocks, [1, 2] if wins else [1])
                profile = json.loads((out / "profile.json").read_text())
                self.assertEqual(profile["winner"], "vk-verify-q4k" if wins else None)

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
        self.assertEqual(t.options(profile, key), {"RAPTOR_MTP_DRAFTS": "2"})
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
    def test_soak_cannot_count_an_absent_counter_as_memory_recovery(self):
        self.assertEqual(verify.memory_delta({"shared": 100, "gpu": None, "host": 6, "zero": 3},
                                             {"shared": None, "gpu": 0, "host": 8, "zero": 0}),
                         {"shared": None, "gpu": None, "host": 2, "zero": -3})

    def test_memory_probe_requires_a_single_owned_pid(self):
        with patch.object(verify.subprocess, "check_output", return_value=b'{"shared_bytes":1344}') as sample:
            for pid in [0, -1, "7", True, None]:
                with self.assertRaises(ValueError):
                    verify.memory_probe(pid)
            sample.assert_not_called()
            self.assertEqual(verify.memory_probe(7), {"shared_bytes": 1344})
            self.assertIn("Get-Process -Id 7", sample.call_args.args[0][-1])

    def test_switch_validation_accepts_a_pinned_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raptor-stock.dll").write_bytes(b"synthetic")
            args = ["validate_windows", "--folder", tmp, "--out", str(root / "report"),
                    "--gpu", "fixture", "--switch", "--official-runtime", tmp]
            for invocation in [args, args[:-2] + ["--native-window"]]:
                with patch("sys.argv", invocation), patch.object(c, "reservation", side_effect=PermissionError("busy")):
                    with self.assertRaises(PermissionError):
                        verify.main()
                self.assertFalse((root / "report").exists())

    def test_busy_validation_preserves_the_output_path_for_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report"
            args = ["validate_windows", "--folder", tmp, "--out", str(out), "--gpu", "fixture"]
            for extra, timeout in [([], 0), (["--reservation-timeout", "90"], 90)]:
                with (
                    self.subTest(timeout=timeout),
                    patch("sys.argv", args + extra),
                    patch.object(c, "reservation", side_effect=PermissionError("busy")) as reserve,
                ):
                    with self.assertRaises(PermissionError):
                        verify.main()
                    reserve.assert_called_once_with(timeout)
                    self.assertFalse(out.exists())

    def test_requires_complete_pair_and_only_links_approved_files(self):
        fixture = ("test-snapshot", [("first.gguf", 4), ("second.gguf", 3)])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(Path, "home", return_value=Path(tmp)),
            patch.dict(verify.MODELS, {"synthetic": fixture}),
            patch.dict(os.environ, {"RAPTOR_DRAFT": "on", "RAPTOR_GPU": "wrong"}),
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
                self.assertNotIn("RAPTOR_GPU", env)
                self.assertNotIn("RAPTOR_DRAFT", env)
                self.assertEqual(Path(env["USERPROFILE"]), model.parent.parent)
            self.assertFalse(model.exists())
            self.assertEqual((folder / "first.gguf").read_bytes(), b"test")

    def test_dflash_is_opt_in_verified_and_muse_only(self):
        fixture = (None, [("target.gguf", 4)])
        spec = ("dflash-test.gguf", 5, hashlib.sha256(b"draft").hexdigest())
        with (tempfile.TemporaryDirectory() as tmp, patch.object(verify, "MUSE_DFLASH", spec),
              patch.dict(verify.MODELS, {"Muse": fixture, "Qwen": fixture})):
            root = Path(tmp)
            (root / "target.gguf").write_bytes(b"test")
            draft = root / spec[0]
            draft.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "revision"), verify.library("Muse", root, dflash=draft):
                self.fail("accepted wrong content")
            draft.write_bytes(b"draft")
            with self.assertRaisesRegex(ValueError, "Muse"), verify.library("Qwen", root, dflash=draft):
                self.fail("accepted wrong target")
            with verify.library("Muse", root) as (model, _):
                self.assertFalse(model.with_name(draft.name).exists())
            with verify.library("Muse", root, dflash=draft) as (model, _):
                self.assertTrue(model.with_name(draft.name).samefile(draft))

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
