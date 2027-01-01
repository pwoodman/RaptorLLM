"""Build an exact release candidate's native Linux packages on Render."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.request import urlretrieve
from zipfile import ZipFile

from render import Retry, TaskContext, Workflows

if __package__:
    from .setup_blood import setup as setup_blood
else:
    from setup_blood import setup as setup_blood

ROOT = Path(__file__).resolve().parents[1]
RUST = "1.97.0"
TARGET = "x86_64-unknown-linux-gnu"
GLSLANG = "16.7.0"
GLSLANG_SHA256 = "ee144a7353953a92ab4f80847d352697fb5124b0b103a912ea6b005083f7d1ef"

app = Workflows(default_retry=Retry(max_retries=0, wait_duration_ms=1000), default_timeout=3600, default_plan="4c-16g")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build_revision():
    # During local workflow validation the repository still has its Git metadata.
    return os.environ.get("RENDER_GIT_COMMIT") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10).strip()


def prepare_tools(scratch, env):
    shaders = scratch / "glslang.zip"
    urlretrieve(
        f"https://github.com/KhronosGroup/glslang/releases/download/{GLSLANG}/glslang-{GLSLANG}-linux-x86_64-release.zip",
        shaders,
    )
    if digest(shaders) != GLSLANG_SHA256:
        raise RuntimeError("Unexpected glslang archive digest")
    validator = scratch / "glslangValidator"
    with ZipFile(shaders) as archive:
        with archive.open("bin/glslang") as source, validator.open("wb") as dest:
            shutil.copyfileobj(source, dest)
    validator.chmod(0o755)
    tools = scratch / "cargo-home"
    env.update(CARGO_HOME=str(tools), RUSTUP_HOME=str(scratch / "rustup-home"))
    env["PATH"] = os.pathsep.join([str(scratch), str(tools / "bin"), env["PATH"]])
    installer = scratch / "rustup-init"
    urlretrieve(f"https://static.rust-lang.org/rustup/dist/{TARGET}/rustup-init", installer)
    installer.chmod(0o755)
    subprocess.run([installer, "-y", "--no-modify-path", "--profile", "minimal",
                    "--default-toolchain", RUST, "--default-host", TARGET], env=env, check=True, timeout=300)
    subprocess.run([validator, "--version"], env=env, check=True, timeout=10)


@app.task(plan="flex", timeout_seconds=30)
def revision(ctx: TaskContext) -> dict:
    return {"revision": build_revision(), "platform": platform.platform()}


def package_build(expected_revision, packages):
    source = build_revision()
    if source != expected_revision:
        raise RuntimeError(f"Expected {expected_revision} but Render registered {source}")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Render package build needs Linux x86-64")
    version = (ROOT / "drive/version.txt").read_text(encoding="utf-8").strip()
    started = time.monotonic()
    with TemporaryDirectory(prefix="raptor-render-") as temp:
        scratch = Path(temp)
        target = scratch / "target"
        packages = packages or scratch / "packages"
        notices = scratch / "THIRD-PARTY-LICENSES.txt"
        env = os.environ.copy()
        env.update(GITHUB_SHA=source, CARGO_TARGET_DIR=str(target), CARGO_PROFILE_RELEASE_DEBUG="0")
        prepare_tools(scratch, env)
        setup_blood(scratch / "blood", env)
        subprocess.run(["cargo", f"+{RUST}", "build", "--locked", "--release", "-p", "raptor-app", "-p", "raptor-package",
                        "--features", "raptor-app/blood,raptor-package/blood"],
                       cwd=ROOT, env=env, check=True)
        binaries = target / "release"
        subprocess.run([binaries / "raptor-notices", notices], cwd=ROOT, env=env, check=True)
        subprocess.run([binaries / "raptor-package", "linux", binaries, notices, packages],
                       cwd=ROOT, env=env, check=True)
        deb, = packages.glob("*.deb")
        arch, = packages.glob("*.pkg.tar.gz")
        subprocess.run(["dpkg-deb", "--info", deb], check=True)
        subprocess.run(["tar", "-tzf", arch], check=True)
        return {"revision": source, "version": version, "platform": platform.platform(),
                "build_seconds": round(time.monotonic() - started, 1),
                "packages": {package.name: {"sha256": digest(package), "bytes": package.stat().st_size}
                             for package in (deb, arch)}}


@app.task
def linux_packages(ctx: TaskContext, expected_revision: str) -> dict:
    return package_build(expected_revision, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Exact Git revision for a standalone Sandbox build")
    parser.add_argument("--packages", type=Path, help="New folder for standalone Sandbox packages")
    options = parser.parse_args()
    if options.revision or options.packages:
        if not options.revision or not options.packages or options.packages.exists():
            parser.error("Standalone builds need an exact --revision and a new --packages directory")
        print(json.dumps(package_build(options.revision, options.packages.resolve()), indent=2))
    else:
        app.start()
