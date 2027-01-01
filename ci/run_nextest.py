"""Run model-free CI tests with an isolated profile and no model overrides."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def isolated_environment(environ, home):
    isolated = ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
                "XDG_DATA_HOME", "XDG_STATE_HOME", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE",
                "RAPTORLLM_STATE_DIR")
    excluded = set(isolated) | {"HOMEDRIVE", "HOMEPATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}
    env = {key: value for key, value in environ.items()
           if not key.upper().startswith("RAPTOR_") and key.upper() not in excluded}
    original_home = Path((environ.get("USERPROFILE") if os.name == "nt" else environ.get("HOME")) or str(Path.home()))
    for name, default in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        env[name] = str(Path(environ.get(name) or original_home / default).resolve())
    for name in isolated:
        env[name] = str(home)
    return env


def main():
    with TemporaryDirectory(prefix="raptor-ci-home-") as home:
        args = sys.argv[1:]
        command = ["cargo", "test", "--doc", *args[1:]] if args[:1] == ["--doc"] else ["cargo", "nextest", "run", *args]
        return subprocess.call(command, env=isolated_environment(os.environ, Path(home)))


if __name__ == "__main__":
    sys.exit(main())
