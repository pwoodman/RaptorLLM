"""Install the pinned native Blood toolchain outside the checkout for one CI job."""
import argparse
import hashlib
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

VERSION = "0.0.27"
BASE = f"https://github.com/anomalyco/blood/releases/download/v{VERSION}/blood-{VERSION}-"
ARCHIVES = {
    "Windows": ("windows-x86_64.zip", 129353260, "38552892462cdf22eb3e1cf50a91ad9946105e298c2b87b2864ae0acc6eb0051"),
    "Linux": ("linux-x86_64.tar.gz", 149756344, "cf8ed8424b7a6bf28425c3464ba9f4d4c005bd0a3c424a14df612ece0e28878a"),
}
ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "crates/raptor-package/blood"


def extract(archive, home, windows):
    with ZipFile(archive) if windows else tarfile.open(fileobj=archive, mode="r:gz") as files:
        for item in files.infolist() if windows else files:
            name = item.filename if windows else item.name
            path = PureWindowsPath(name)
            if path.anchor or ".." in path.parts or ":" in name or "\\" in name:
                raise ValueError(f"Unsafe archive path {name!r}")
            if windows:
                if (item.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Unexpected link in Blood ZIP")
                files.extract(item, home)
            else:
                if not (item.isfile() or item.isdir()):
                    raise ValueError("Unexpected special entry in Blood archive")
                files.extract(item, home, filter="data")


def setup(destination, env):
    """Populate a fresh destination and update the caller's child-process environment."""
    system = platform.system()
    if system not in ARCHIVES or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("Blood release builds require x86-64 Windows or Linux")
    windows = system == "Windows"
    home = Path(destination).absolute()
    if home.resolve().is_relative_to(ROOT):
        raise ValueError("Blood's package cache must be outside the checkout")
    cc = shutil.which(env.get("BLOOD_CC") or "clang", path=env["PATH"])
    if not cc:
        raise RuntimeError("Set BLOOD_CC to Clang 16 or newer")
    version = subprocess.check_output([cc, "--version"], env=env, text=True, timeout=15)
    match = re.search(r"\bclang version (\d+)\.", version)
    if not match or int(match[1]) < 16:
        raise RuntimeError("Blood requires Clang 16 or newer")
    exe = home / ("bin/blood.exe" if windows else "blood")
    paths = [str(exe.parent), str(Path(cc).absolute().parent)]
    search = os.pathsep.join([*paths, env["PATH"]])
    tool = "lld-link" if windows else "llvm-ar"
    if not shutil.which(tool, path=search):
        raise RuntimeError(f"Blood needs {tool} on PATH")
    values = dict(BLOOD=str(exe), BLOOD_CPU="generic", BLOOD_CC=str(Path(cc).absolute()),
                  BLOOD_CACHE_DIR=str(home / "cache"), BLOOD_PKG_CACHE=str(home / "packages"),
                  RAPTOR_BLOOD_HOME=str(home))
    if any("\n" in value or "\r" in value for value in values.values()):
        raise ValueError("Invalid tool path")
    job = dict(env, **values, PATH=search)
    home.mkdir(parents=True, exist_ok=False)
    name, expected_size, expected_hash = ARCHIVES[system]
    with tempfile.TemporaryFile(dir=home.parent) as archive:
        digest = hashlib.sha256()
        with urlopen(BASE + name, timeout=90) as response:
            while block := response.read(1024 * 1024):
                if archive.tell() + len(block) > expected_size:
                    raise ValueError("Oversized Blood archive")
                archive.write(block)
                digest.update(block)
        if archive.tell() != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError(f"Unexpected Blood archive digest for {name}")
        archive.seek(0)
        extract(archive, home, windows)
    for notice in ("LICENSE", "THIRD-PARTY-NOTICES.md", "UNICODE-LICENSE.txt"):
        if not (home / notice).stat().st_size:
            raise ValueError(f"Missing Blood notice {notice}")
    reported = subprocess.check_output([exe, "--version"], cwd=home, env=job, text=True, timeout=30)
    if reported.split()[:2] != ["blood", VERSION]:
        raise RuntimeError(f"Expected Blood {VERSION}")

    # A frozen fetch cannot populate a cold cache. Allow writes to a disposable
    # manifest copy only, then verify the checkout offline against the same cache.
    lock = (PACKAGE / "package.lock").read_bytes()
    with tempfile.TemporaryDirectory(dir=home.parent) as scratch:
        shutil.copyfile(PACKAGE / "package.blood", Path(scratch) / "package.blood")
        pinned = Path(scratch) / "package.lock"
        pinned.write_bytes(lock)
        subprocess.run([exe, "pkg", "fetch"], cwd=scratch, env=job, check=True, timeout=300)
        if pinned.read_bytes() != lock:
            raise RuntimeError("Blood dependency resolution changed package.lock")
    subprocess.run([exe, "--frozen", "pkg", "fetch", "--offline"], cwd=PACKAGE, env=job, check=True, timeout=60)
    if (PACKAGE / "package.lock").read_bytes() != lock:
        raise RuntimeError("Blood package.lock changed during setup")
    env.update(values, PATH=search)
    return values, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    destination = args.destination or Path(os.environ["RUNNER_TEMP"]) / f"raptor-blood-{VERSION}"
    values, paths = setup(destination, os.environ.copy())
    if "GITHUB_ENV" in os.environ or "GITHUB_PATH" in os.environ:
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as exports:
            for key, value in values.items():
                print(f"{key}={value}", file=exports)
        with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as search:
            for path in reversed(paths):
                print(path, file=search)
    print(f"Verified Blood {VERSION} and frozen package dependencies in {destination}")
