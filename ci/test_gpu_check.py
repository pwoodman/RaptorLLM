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
                     ["--shard2", "bad"], ["--model", "unapproved.gguf"],
                     ["--gpu", "  ", "--vendor", "amd"], ["--gpu", "0"], ["--vendor", "amd"],
                     ["--model", "unapproved.gguf", "--backend", "hip", "--gpu", "0", "--vendor", "amd"],
                     ["--model", "unapproved.gguf", "--gpu", "0", "--vendor", "amd"]):
            self.assertEqual(gpu_check.run(args), 2)
        execute.assert_not_called()

    @patch.dict("os.environ", {"RAPTOR_MODELS_DIR": "/unapproved", "RAPTOR_DRAFT_MODEL": "/draft",
                               "RAPTOR_GPU": "untrusted"})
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
            self.assertNotIn("RAPTOR_GPU", env)
            self.assertNotEqual(env["HOME"], "/unapproved")
            if command[1] == "test":
                self.assertEqual(command[-1], "--test-threads=1")
        self.assertEqual(calls[3][1]["RAPTOR_KV_QUANT"], "q4")
        self.assertEqual(calls[4][1]["RAPTOR_KV_QUANT"], "k8v4")

    @patch("ci.gpu_check.subprocess.run")
    def test_explicit_vendor_selectors_survive_isolation(self, execute):
        passed = ("running 1 test\n"
                  "test tests::vk_moe_topk_softmax_matches_cpu ... ok\n"
                  "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n")
        for selector, vendor, index, vendor_id, hw in (
            ("Radeon", "amd", 0, "1002", "Vulkan 1.3+ devices\n  [0] AMD Radeon RX (discrete, subgroup=32) *\n"),
            ("RTX", "nvidia", 1, "10de", "Vulkan 1.3+ devices\n  [0] AMD Radeon (discrete, subgroup=32)\n"
                    "  [1] NVIDIA RTX (discrete, subgroup=32) *\n"),
            ("1", "nvidia", 1, "10de", "Vulkan 1.3+ devices\n  [0] AMD Radeon (discrete, subgroup=32)\n"
                  "  [1] NVIDIA RTX (discrete, subgroup=32) *\n"),
        ):
            with self.subTest(selector=selector):
                execute.reset_mock()
                execute.side_effect = lambda command, **kwargs: subprocess.CompletedProcess(
                    command, 0, passed if command[1] == "test" else hw,
                    f"RAPTOR_GPU_CHECK vendor={vendor_id} type=discrete index={index}\n" if command[1] == "test" else None,
                )
                self.assertEqual(gpu_check.run(["--synthetic", "--gpu", selector, "--vendor", vendor]), 0)
                self.assertEqual(execute.call_count, 2)
                for call in execute.call_args_list:
                    self.assertEqual(call.kwargs["env"]["RAPTOR_GPU"], selector)
                test_command = execute.call_args_list[-1].args[0]
                self.assertEqual(test_command, [
                    "cargo", "test", "--offline", "--locked", "--release", "-p", "raptor-vk", "--lib",
                    "tests::vk_moe_topk_softmax_matches_cpu", "--", "--exact", "--nocapture", "--test-threads=1",
                ])
                self.assertNotIn("--workspace", test_command)
                self.assertNotIn("raptor-hip", test_command)

    @patch("ci.gpu_check.subprocess.run")
    def test_requested_device_must_be_marked_and_match(self, execute):
        for hw in ("Vulkan 1.3+ devices\n  [0] AMD Radeon (discrete, subgroup=32) *\n",
                   "Vulkan 1.3+ devices\n  [1] NVIDIA RTX (discrete, subgroup=32)\n",
                   "Vulkan 1.3+ devices\n  [0] NVIDIA RTX 4060 (discrete, subgroup=32) *\n"
                   "  [1] NVIDIA RTX 5060 (discrete, subgroup=32)\n"):
            with self.subTest(hw=hw):
                execute.reset_mock()
                execute.return_value = subprocess.CompletedProcess([], 0, hw)
                self.assertEqual(gpu_check.run(["--synthetic", "--gpu", "RTX", "--vendor", "nvidia"]), 1)
                self.assertEqual(execute.call_count, 1)

    @patch("ci.gpu_check.subprocess.run")
    def test_selected_fixture_requires_exactly_one_executed_pass(self, execute):
        hw = "Vulkan 1.3+ devices\n  [1] NVIDIA RTX (discrete, subgroup=32) *\n"
        for output in ("", "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored;\n",
                       "running 1 test\ntest result: ok. 1 passed; 0 failed; 0 ignored;\n",
                       "running 1 test\ntest tests::vk_moe_topk_softmax_matches_cpu ... ignored\n"
                       "test result: ok. 0 passed; 0 failed; 1 ignored;\n"):
            with self.subTest(output=output):
                execute.reset_mock()
                execute.side_effect = lambda command, **kwargs: subprocess.CompletedProcess(
                    command, 0, output if command[1] == "test" else hw,
                    "RAPTOR_GPU_CHECK vendor=10de type=discrete index=1\n" if command[1] == "test" else None,
                )
                self.assertEqual(gpu_check.run(["--synthetic", "--gpu", "1", "--vendor", "nvidia"]), 1)
                self.assertEqual(execute.call_count, 2)

    @patch("ci.gpu_check.subprocess.run")
    def test_selected_fixture_rejects_wrong_or_missing_identity(self, execute):
        hw = "Vulkan 1.3+ devices\n  [1] NVIDIA RTX (discrete, subgroup=32) *\n"
        passed = ("running 1 test\n"
                  "test tests::vk_moe_topk_softmax_matches_cpu ... ok\n"
                  "test result: ok. 1 passed; 0 failed; 0 ignored;\n")
        good = "RAPTOR_GPU_CHECK vendor=10de type=discrete index=1\n"
        for marker in ("", good + good, "RAPTOR_GPU_CHECK vendor=1002 type=discrete index=1\n",
                       "RAPTOR_GPU_CHECK vendor=10de type=other index=1\n",
                       "RAPTOR_GPU_CHECK vendor=10de type=discrete index=0\n",
                       "RAPTOR_GPU_CHECK vendor=10de type=discrete\n"):
            with self.subTest(marker=marker):
                execute.reset_mock()
                execute.side_effect = lambda command, **kwargs: subprocess.CompletedProcess(
                    command, 0, passed if command[1] == "test" else hw,
                    marker if command[1] == "test" else None,
                )
                self.assertEqual(gpu_check.run(["--synthetic", "--gpu", "1", "--vendor", "nvidia"]), 1)

    def test_numeric_selector_is_always_an_index(self):
        hw = "  [0] NVIDIA RTX 5060 (discrete, subgroup=32) *\n"
        self.assertEqual(gpu_check.selected_device_index(hw, "0"), 0)
        self.assertIsNone(gpu_check.selected_device_index(hw, "5060"))

    def test_full_hw_rows_with_optional_free_memory(self):
        hw = (
            "Vulkan 1.3+ devices (select with --gpu <index|name> or RAPTOR_GPU):\n"
            "  [0] AMD Example (discrete, subgroup=64, vram=16.00 GiB)\n"
            "  [1] NVIDIA Example (discrete, subgroup=32, vram=24.00 GiB, 20.50 GiB free) *\n"
        )
        self.assertEqual(gpu_check.selected_device_index(hw, "1"), 1)
        self.assertEqual(gpu_check.selected_device_index(hw, "NVIDIA Example"), 1)
        self.assertIsNone(gpu_check.selected_device_index(hw, "AMD Example"))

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
