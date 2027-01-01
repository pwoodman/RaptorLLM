"""Offline checks for the pinned upstream runtime setup."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import official_runtime as runtime


class RuntimeFiles(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "cache" / "artifact"
        self.digest = hashlib.sha256(b"expected").hexdigest()

    @patch.object(runtime, "urlopen")
    def test_offline_never_connects_or_replaces_modified_files(self, fetch):
        with self.assertRaises(FileNotFoundError):
            runtime.acquire(self.path, "unused", self.digest, True)
        self.path.parent.mkdir()
        self.path.write_bytes(b"changed")
        for offline in (True, False):
            with self.assertRaisesRegex(ValueError, "Cache digest"):
                runtime.acquire(self.path, "unused", self.digest, offline)
        fetch.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"changed")

    @patch.object(runtime, "urlopen")
    def test_unverified_download_never_reaches_cache(self, fetch):
        fetch.return_value = io.BytesIO(b"unexpected")
        with self.assertRaisesRegex(ValueError, "Download digest"):
            runtime.acquire(self.path, "unused", self.digest, False)
        self.assertFalse(self.path.exists())

    @patch.object(runtime, "urlopen")
    def test_verified_download_is_reused(self, fetch):
        fetch.return_value = io.BytesIO(b"expected")
        for offline in (False, True, False):
            runtime.acquire(self.path, "unused", self.digest, offline)
        fetch.assert_called_once()
        self.assertEqual(self.path.read_bytes(), b"expected")

    def linux_fixture(self, *, symlink=False, machine=62):
        data = b"\x7fELF\x02\x01" + bytes(10) + b"\x03\0" + machine.to_bytes(2, "little")
        archive = self.path.parent.parent / "runtime.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name in [*runtime.LINUX_FILES, "llama-server", "../unexpected"]:
                member = tarfile.TarInfo(f"llama-{runtime.TAG}/{name}")
                if symlink:
                    member.type = tarfile.SYMTYPE
                    member.linkname = "../other"
                else:
                    member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        self.path.mkdir(parents=True)
        return archive

    def test_linux_extracts_only_regular_runtime_libraries_by_soname(self):
        runtime.extract_linux(self.linux_fixture(), self.path)
        self.assertEqual(set(p.name for p in self.path.iterdir()), set(runtime.LINUX_FILES.values()))
        self.assertFalse((self.path.parent / "unexpected").exists())

    def test_linux_rejects_link_in_place_of_library(self):
        with self.assertRaisesRegex(ValueError, "regular file"):
            runtime.extract_linux(self.linux_fixture(symlink=True), self.path)

    def test_linux_rejects_other_machine(self):
        with self.assertRaisesRegex(ValueError, "x86-64"):
            runtime.extract_linux(self.linux_fixture(machine=3), self.path)

    def test_cross_build_rejects_existing_output_before_fetch_or_compile(self):
        self.path.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            runtime.build(self.path.parent, self.path, True, "zig")

    def test_preview_and_partial_extension_exports_are_rejected(self):
        windows = ("file format pei-x86-64\nDLL Name: llama.dll\n"
                   "DLL Name: ggml.dll\nDLL Name: ggml-base.dll\n")
        linux = "[libllama.so.1] [libggml.so.1] [libggml-base.so.1] [$ORIGIN]\n"
        for elf, base, prefix in [(False, windows, "[   3] +base[   4] 0003 "),
                                  (True, linux, "42: 0 64 FUNC GLOBAL DEFAULT 9 ")]:
            report = base + "".join(f"{prefix}{export}\n" for export in runtime.EXPORTS)
            runtime.check_interface(report, elf)
            for missing in ["stock_can_verify", "stock_control", "stock_predict"]:
                with self.assertRaisesRegex(ValueError, missing):
                    runtime.check_interface(report.replace(missing, "absent"), elf)
            with self.assertRaisesRegex(ValueError, "linkage"):
                runtime.check_interface(report.replace("ggml-base", "unknown"), elf)

    @patch.object(runtime.subprocess, "check_output")
    def test_package_check_rejects_mixed_folders_and_changed_runtime_before_adapter(self, run):
        self.path.mkdir(parents=True)
        self.assertEqual(set(runtime.MEMBER_DIGESTS),
                         set(runtime.FILES) | set(runtime.LINUX_FILES.values()) | {"LICENSE-llama.cpp"})
        for name in [*runtime.FILES, "LICENSE-llama.cpp", "raptor-stock.dll"]:
            (self.path / name).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            runtime.verify(self.path)
        (self.path / "libraptor-stock.so").touch()
        with self.assertRaisesRegex(ValueError, "contents"):
            runtime.verify(self.path)
        run.assert_not_called()

    @unittest.skipUnless(os.environ.get("RAPTOR_TEST_OFFICIAL_DIR"), "provide a trusted native runtime to check ABI")
    def test_native_cpu_registration_and_synthetic_decoder(self):
        # Use a new process so the global ggml registry and modules never
        # leak into another test. No Vulkan registration or real weights required.
        probe = runtime.ROOT / "crates/raptor-engine/stock/probe.py"
        runtime.verify(Path(os.environ["RAPTOR_TEST_OFFICIAL_DIR"]))
        result = subprocess.run(
            [sys.executable, "-B", probe, os.environ["RAPTOR_TEST_OFFICIAL_DIR"]],
            env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
