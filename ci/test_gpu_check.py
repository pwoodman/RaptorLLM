"""Offline checks for the synthetic GPU helper's safety policy."""
import subprocess
import stat
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ci import gpu_check, model_scope


class GpuCheckTests(unittest.TestCase):
    @patch("ci.gpu_check.subprocess.run")
    def test_rejected_inputs_run_nothing(self, execute):
        for args in (["--bench"], ["--synthetic", "extra"], ["--backend", "hip"],
                     ["--shard2", "bad"], ["--model", "unapproved.gguf"]):
            self.assertEqual(gpu_check.run(args), 2)
        execute.assert_not_called()

    @patch.dict("os.environ", {"RAPTOR_MODELS_DIR": "/unapproved", "RAPTOR_DRAFT_MODEL": "/draft"})
    @patch("ci.gpu_check.subprocess.run")
    def test_serial_commands_and_isolation(self, execute):
        calls = []

        def fake(command, env, **kwargs):
            calls.append((command, dict(env)))
            return subprocess.CompletedProcess(command, 0, "Vulkan 1.3+ devices\n")

        execute.side_effect = fake
        self.assertEqual(gpu_check.run(["--synthetic"]), 0)
        self.assertEqual(len(calls), 5)
        self.assertIn("raptor-cli", calls[1][0])
        for command, env in calls:
            self.assertNotIn("RAPTOR_MODELS_DIR", env)
            self.assertNotIn("RAPTOR_DRAFT_MODEL", env)
            self.assertNotEqual(env["HOME"], "/unapproved")
            if command[1] == "test":
                self.assertEqual(command[-1], "--test-threads=1")
        self.assertEqual(calls[3][1]["RAPTOR_KV_QUANT"], "q4")
        self.assertEqual(calls[4][1]["RAPTOR_KV_QUANT"], "k8v4")

    @patch("ci.gpu_check.subprocess.run")
    def test_missing_vulkan_fails_before_tests(self, execute):
        execute.return_value = subprocess.CompletedProcess([], 0, "Vulkan: unavailable\n")
        self.assertEqual(gpu_check.run(["--synthetic"]), 1)
        self.assertEqual(execute.call_count, 2)

    @patch("ci.gpu_check.subprocess.run")
    def test_command_failure_is_returned(self, execute):
        execute.side_effect = subprocess.CalledProcessError(7, ["cargo"])
        self.assertEqual(gpu_check.run(["--synthetic"]), 7)

    def test_nightly_selects_synthetic_only_without_arguments(self):
        wrapper = (Path(__file__).resolve().parent / "nightly_gpu_check.sh").read_text(encoding="utf-8")
        self.assertIn('[ "$#" -gt 0 ] || set -- --synthetic', wrapper)
        self.assertIn('ci/gpu_check.sh "$@"', wrapper)

    @patch("ci.gpu_check.subprocess.run")
    def test_no_arguments_runs_synthetic(self, execute):
        execute.return_value = subprocess.CompletedProcess([], 0, "Vulkan 1.3+ devices\n")
        self.assertEqual(gpu_check.run([]), 0)
        self.assertEqual(execute.call_count, 5)

    @patch("ci.gpu_check.scoped_model", return_value=0)
    @patch("ci.gpu_check.approved_files")
    @patch("ci.gpu_check.subprocess.run")
    def test_explicit_model_uses_scoped_count(self, execute, validate, scope):
        execute.return_value = subprocess.CompletedProcess([], 0, "Vulkan 1.3+ devices\n")
        self.assertEqual(gpu_check.run(["--model", "/approved", "--backend", "vk"]), 0)
        validate.assert_called_once_with("/approved", None)
        args, = scope.call_args.args
        self.assertEqual(args[:2], ["--model", "/approved"])
        self.assertIn("count-test --model", args[-3])
        self.assertEqual(args[-1], "vk")

    def test_model_names_sizes_and_shards(self):
        with patch.dict(model_scope.SIZES, {
            model_scope.MUSE: 3, model_scope.QWEN1: 4, model_scope.QWEN2: 5
        }), patch.object(Path, "lstat", autospec=True) as metadata:
            metadata.side_effect = lambda path: SimpleNamespace(st_mode=stat.S_IFREG, st_size=model_scope.SIZES[path.name])
            root = Path.cwd() / "synthetic-inputs"
            muse = root / model_scope.MUSE
            one = root / model_scope.QWEN1
            two = root / model_scope.QWEN2
            self.assertEqual(model_scope.approved_files(muse), [muse])
            self.assertEqual(model_scope.approved_files(one, two), [one, two])
            other_dir = root / "other"
            other = other_dir / model_scope.QWEN2
            with self.assertRaises(ValueError):
                model_scope.approved_files(one, other)
            for model, shard in ((one, None), (muse, two), (root / "other.gguf", None)):
                with self.assertRaises(ValueError):
                    model_scope.approved_files(model, shard)
            metadata.side_effect = lambda path: SimpleNamespace(st_mode=stat.S_IFREG, st_size=1)
            with self.assertRaises(ValueError):
                model_scope.approved_files(one, two)
            with self.assertRaises(ValueError):
                model_scope.approved_files(muse, require_qwen=True)

    @patch("ci.model_scope.subprocess.call", return_value=0)
    @patch("ci.model_scope.stage_files")
    @patch("ci.model_scope.approved_files")
    @patch.dict("os.environ", {"RAPTOR_DRAFT_MODEL": "/draft", "RAPTOR_MODELS_DIR": "/unapproved"})
    def test_scope_isolates_model_and_overrides(self, validate, stage, execute):
        muse = Path.cwd() / model_scope.MUSE
        validate.return_value = [muse]
        self.assertEqual(model_scope.main(["--model", str(muse), "--", "tool", "arg"]), 0)
        stage.assert_called_once()
        command, = execute.call_args.args
        env = execute.call_args.kwargs["env"]
        self.assertEqual(command, ["tool", "arg"])
        self.assertNotIn("RAPTOR_DRAFT_MODEL", env)
        self.assertNotEqual(env["RAPTOR_MODELS_DIR"], "/unapproved")
        self.assertEqual(Path(env["RAPTOR_APPROVED_MODEL"]).name, model_scope.MUSE)

    @unittest.skipUnless(hasattr(model_scope.os, "O_NOFOLLOW"), "requires no-follow opens")
    @patch("ci.model_scope.os.open")
    @patch("ci.model_scope.shutil.disk_usage", return_value=SimpleNamespace(free=1 << 40))
    def test_staging_rejects_symlink_metadata(self, disk_usage, open_source):
        source = Path.cwd() / model_scope.MUSE
        with patch.object(Path, "lstat", return_value=SimpleNamespace(st_mode=stat.S_IFLNK, st_size=3)):
            with self.assertRaises(ValueError):
                model_scope.stage_files([source], Path.cwd())
        open_source.assert_not_called()


if __name__ == "__main__":
    unittest.main()
