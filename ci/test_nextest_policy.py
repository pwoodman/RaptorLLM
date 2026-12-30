"""Keep nextest's process-level GPU exclusion aligned with source mutexes."""
import re
import unittest
from pathlib import Path

from ci.run_nextest import isolated_environment
from ci.smoke_windows import smoke_environment

ROOT = Path(__file__).resolve().parent.parent


class NextestPolicyTests(unittest.TestCase):
    def test_gpu_mutex_users_belong_to_exclusive_group(self):
        config = (ROOT / ".config/nextest.toml").read_text(encoding="utf-8")
        self.assertRegex(config, r"gpu-exclusive\s*=\s*\{\s*max-threads\s*=\s*1\s*\}")
        self.assertIn("test-group = 'gpu-exclusive'", config)
        pattern = re.search(r"filter = 'test\(/(.+)/\)'", config)
        self.assertIsNotNone(pattern)
        matcher = re.compile(pattern.group(1))
        users = []
        for path in (ROOT / "crates").rglob("*.rs"):
            source = path.read_text(encoding="utf-8")
            for lock in re.finditer(r"\bGPU_TEST_LOCK\s*\.\s*lock\s*\(", source):
                functions = list(re.finditer(r"\b(?:async\s+)?fn\s+(\w+)\s*\(", source[:lock.start()]))
                self.assertTrue(functions, f"{path}: GPU lock outside a function")
                name = functions[-1].group(1)
                users.append(name)
                self.assertRegex(name, matcher, f"{path}: {name} is not serialized by nextest")
        self.assertTrue(users, "No GPU lock users found")

    def test_model_paths_and_overrides_are_isolated(self):
        old_models = "O" + "CAK_MODELS_DIR"
        env = isolated_environment({"HOME": "/original", "USERPROFILE": "/original", "RAPTOR_TEST_MODEL": "/model",
                                    old_models: "/models", "HF_TOKEN": "token"}, Path("/sandbox"))
        self.assertNotIn("RAPTOR_TEST_MODEL", env)
        self.assertNotIn(old_models, env)
        self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(env["HOME"], str(Path("/sandbox")))
        self.assertEqual(env["HF_HOME"], str(Path("/sandbox")))

    def test_windows_smoke_environment_excludes_aliases_and_isolates_profile(self):
        legacy = "o" + "CaK_"
        original = {
            "raptor_API_KEY": "secret", legacy + "API_KEY": "legacy-secret",
            legacy + "MODELS_DIR": "/real-models", "raptorllm_state_dir": "/real-state",
            "userprofile": "/real-home", "appdata": "/real-appdata",
            "HOMEDRIVE": "C:", "HOMEPATH": "\\Users\\real", "hf_token": "token",
            "HUGGING_FACE_HUB_TOKEN": "token", "PATH": "/tools",
        }
        env = smoke_environment(original, Path("/sandbox"))
        self.assertEqual(env["PATH"], "/tools")
        for key in original:
            if key != "PATH":
                self.assertNotIn(key, env)
        for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "RAPTORLLM_STATE_DIR",
                    "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CONFIG_HOME",
                    "XDG_CACHE_HOME", "XDG_DATA_HOME"):
            self.assertEqual(env[key], str(Path("/sandbox")))

    def test_workflow_runs_tests_through_isolation(self):
        for name in ("ci.yml", "packages.yml"):
            text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
            self.assertNotIn("cargo nextest run", text)
            self.assertNotIn("cargo test --doc", text)
            self.assertIn("ci/run_nextest.py", text)


if __name__ == "__main__":
    unittest.main()
