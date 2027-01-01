"""Prepare pinned x86-64 CPU and Vulkan libraries from official ggml-org artifacts."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "f1abd29bce8675f9c57a8d970e8a520b37f87b2a"
TAG = "b13865"
ZIP = "llama-b13865-bin-win-vulkan-x64.zip"
DIGEST = "de6308c8e95f087e4cd9189b1e26eb731738677f6e312f9fbd008eed10121305"
LINUX_ARCHIVE = "llama-b13865-bin-ubuntu-vulkan-x64.tar.gz"
LINUX_DIGEST = "f7a269cdb5ebce4780ca1aa2476ed32c47b20f2d360201d2f47cdd076cc4e19f"
SOURCES = {
    "ggml/include/ggml-alloc.h": "d759012aa9a7ec0bc9b23a690d17bb42d56d839b2131d7ac3e65d45f764eac84",
    "ggml/include/ggml-backend.h": "9c6ae50c00c698b4433166dc2e938863c84245a57ab2db4c99601466d8b80482",
    "ggml/include/ggml-cpu.h": "316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e",
    "ggml/include/ggml-opt.h": "3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2",
    "ggml/include/ggml.h": "08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159",
    "ggml/include/gguf.h": "108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa",
    "include/llama.h": "5709e3079e193accfc386c84cd7b0955aab0aa24278c50ef276efc4c33172191",
    "LICENSE": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d"
}
FILES = ("llama.dll", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "ggml-cpu-haswell.dll",
         "libomp.dll", "LICENSE-LLVM-OpenMP")
# Install the regular file contents directly under their ELF SONAMEs. Never
# follow a symlink from a release tarball or extract unrelated CLI binaries.
LINUX_FILES = {
    "libllama.so.1.3.0": "libllama.so.1",
    "libggml.so.1.4.0": "libggml.so.1",
    "libggml-base.so.1.4.0": "libggml-base.so.1",
    "libggml-cpu-haswell.so": "libggml-cpu-haswell.so",
    "libggml-vulkan.so": "libggml-vulkan.so",
}
# Pinned members of the two archives above, for offline package checks
# without access to the download cache or a native target machine.
MEMBER_DIGESTS = {
    "ggml-base.dll": "e33d210989ac75c708cf82bc25448c9ddcb61bf9d6cbad7556b48dc9879d3242",
    "ggml-cpu-haswell.dll": "dbfdf1d822e191d919801e525c2bbb929696493d1244be338fb8e20d714f5f2f",
    "ggml-vulkan.dll": "701da299b7cb06d4d4534d289189a345546edd2f003b083ffeed9987bb9faf05",
    "ggml.dll": "76dfd3e92c423250b6159c9fd758f070f379c6fd0fd79fc182e83d66a6db4752",
    "libomp.dll": "1e4222f195d84e7355109d778e751dfe3c085e42c947f7fe3d7853181329dd40",
    "LICENSE-llama.cpp": SOURCES["LICENSE"],
    "LICENSE-LLVM-OpenMP": "fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4",
    "llama.dll": "32b3ecbe3ef5ddff9110c038082979430146727d94ae872869cb1ae0c524485f",
    "libggml-base.so.1": "b8989c7129a130bf7ca57042c18a5125f51ea76d637522301f12b4e450535c38",
    "libggml-cpu-haswell.so": "82bfe3d4914cc29d6fc58499359490d58bf3f932c7ef3887a9f928b8d18d2775",
    "libggml-vulkan.so": "5a0eebba4b303df94a32e0aeada88468047da25fdf2faaa6a50f9e99f38e9f32",
    "libggml.so.1": "3ea7cba36f5470e63480fd1ee5c41bb6694bda73606eda50ca5a223110076223",
    "libllama.so.1": "887c56e2556b51335b24f5c0965134b07d4cd0ac83c664f988a94f413b1f2bb1",
}
EXPORTS = {
    "stock_init", "stock_init_cpu", "stock_enable_vulkan", "stock_device", "stock_open",
    "stock_close", "stock_control", "stock_reset", "stock_decode", "stock_hidden",
    "stock_predict", "stock_rollback", "stock_can_verify", "stock_verify", "stock_trim",
}


def check_interface(report, linux):
    if linux:
        exports = re.findall(r"FUNC\s+GLOBAL\s+DEFAULT\s+\d+\s+(stock_\w+)$", report, re.M)
        required = ("[libllama.so.1]", "[libggml.so.1]", "[libggml-base.so.1]", "[$ORIGIN]")
    else:
        # Binutils versions differ on the +base and ordinal columns.
        exports = re.findall(r"^\s*\[\s*\d+\].*?\s+(stock_\w+)$", report, re.M)
        required = ("file format pei-x86-64", "DLL Name: llama.dll",
                    "DLL Name: ggml.dll", "DLL Name: ggml-base.dll")
    if set(exports) != EXPORTS:
        raise ValueError(f"Wrong adapter exports: {sorted(set(exports) ^ EXPORTS)}")
    for label in required:
        if label not in report:
            raise ValueError(f"Missing adapter linkage: {label}")


def verify(folder):
    """Inspect an extracted runtime without loading target code."""
    linux = (folder / "libraptor-stock.so").is_file()
    adapter = "libraptor-stock.so" if linux else "raptor-stock.dll"
    originals = set(LINUX_FILES.values() if linux else FILES) | {"LICENSE-llama.cpp"}
    difference = {path.name for path in folder.iterdir()} ^ (originals | {adapter})
    if difference:
        raise ValueError(f"Wrong runtime contents: {sorted(difference)}")
    for name in sorted(originals | {adapter}):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular file: {name}")
        data = path.read_bytes()
        if name != adapter and hashlib.sha256(data).hexdigest() != MEMBER_DIGESTS[name]:
            raise ValueError(f"Runtime digest mismatch: {name}")
        if name == adapter and linux and (
                data[:6] != b"\x7fELF\x02\x01" or data[16:20] != b"\x03\x00\x3e\x00"):
            raise ValueError("Expected x86-64 Linux adapter")
    tool = ["readelf", "-W", "-d", "--dyn-syms"] if linux else ["objdump", "-p"]
    report = subprocess.check_output([*tool, folder / adapter], env={**os.environ, "LC_ALL": "C"},
                                     text=True, encoding="utf-8", errors="replace")
    check_interface(report, linux)
    print(f"Verified {TAG} files and adapter exports in {folder.resolve()}")


def acquire(path, url, digest, offline):
    if not path.is_file():
        if offline:
            raise FileNotFoundError(path)
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Download digest mismatch for {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Cache digest mismatch for {path}")


def extract_linux(archive, folder):
    with tarfile.open(archive, "r:gz") as tar:
        for name, soname in LINUX_FILES.items():
            member = tar.getmember(f"llama-{TAG}/{name}")
            if not member.isfile():
                raise ValueError(f"Expected regular file: {name}")
            with tar.extractfile(member) as src:
                data = src.read()
            # ELF64, little endian, shared object, x86-64.
            if data[:6] != b"\x7fELF\x02\x01" or data[16:20] != b"\x03\x00\x3e\x00":
                raise ValueError(f"Expected x86-64 shared library: {name}")
            (folder / soname).write_bytes(data)


def build(cache, output, offline=False, linux_zig=None):
    if output.exists():
        raise FileExistsError(f"Choose a new runtime directory: {output}")
    linux = linux_zig is not None or sys.platform == "linux"
    if linux_zig is not None:
        compiler = [linux_zig, "cc", "-target", "x86_64-linux-gnu.2.34"]
    else:
        compiler = ["gcc"]
        triple = subprocess.check_output([*compiler, "-dumpmachine"]).strip()
        if linux:
            if not triple.startswith(b"x86_64-") or b"linux" not in triple:
                raise RuntimeError("Use x86-64 Linux GCC")
        elif os.name != "nt" or not triple.startswith(b"x86_64-w64-mingw32"):
            raise RuntimeError("Use Windows x64 with MinGW-w64 GCC or Linux x86-64")
    name, digest = (LINUX_ARCHIVE, LINUX_DIGEST) if linux else (ZIP, DIGEST)
    archive = cache / ("ubuntu.tar.gz" if linux else "win.zip")
    src = cache / "src"
    acquire(archive, f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{name}", digest, offline)
    for name, digest in SOURCES.items():
        acquire(src / name, f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{COMMIT}/{name}", digest, offline)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "runtime"
        folder.mkdir()
        if linux:
            extract_linux(archive, folder)
            links = ["-fPIC", "-fvisibility=hidden", "-Wl,-z,defs", "-Wl,-rpath,$ORIGIN",
                     folder / "libllama.so.1", folder / "libggml.so.1", folder / "libggml-base.so.1"]
            adapter = "libraptor-stock.so"
        else:
            with zipfile.ZipFile(archive) as z:
                for filename in FILES:
                    (folder / filename).write_bytes(z.read(filename))
            links = [folder / "llama.dll", folder / "ggml.dll", folder / "ggml-base.dll"]
            adapter = "raptor-stock.dll"
        shutil.copyfile(src / "LICENSE", folder / "LICENSE-llama.cpp")
        subprocess.run([*compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-O2",
                        "-I", src / "include", "-I", src / "ggml/include",
                        ROOT / "crates/raptor-engine/stock/adapter.c",
                        *links, "-o", folder / adapter], check=True)
        folder.rename(output)
    print(f"Set RAPTOR_STOCK_DIR to {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "target" / f"stock-{TAG}")
    parser.add_argument("--output", type=Path, default=ROOT / "target" / f"llama-{TAG}")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--verify", type=Path, help="Check a prepared runtime offline using GNU binutils")
    parser.add_argument("--linux-zig", type=Path, help="Cross-build for x86-64 Linux using this Zig executable")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
    else:
        build(args.cache, args.output, args.offline, args.linux_zig)
