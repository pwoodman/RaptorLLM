"""Exercise release toolchain checks without downloading or executing a compiler."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from ci import setup_blood as blood


class ToolchainTests(unittest.TestCase):
    def test_archive_rejects_traversal_and_links(self):
        with TemporaryDirectory() as temp:
            dest = Path(temp) / "tool"
            for name in ("../escape", "C:/escape", "/escape", r"..\escape"):
                archive = io.BytesIO()
                with ZipFile(archive, "w") as files:
                    files.writestr(name, b"bad")
                archive.seek(0)
                with self.assertRaises(ValueError):
                    blood.extract(archive, dest, True)
            archive = io.BytesIO()
            with tarfile.open(fileobj=archive, mode="w:gz") as files:
                link = tarfile.TarInfo("link")
                link.type = tarfile.SYMTYPE
                link.linkname = "../escape"
                files.addfile(link)
            archive.seek(0)
            with self.assertRaises(ValueError):
                blood.extract(archive, dest, False)
            self.assertFalse(dest.exists())

    def test_wrong_digest_never_reaches_extraction(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(blood.platform, "system", return_value="Linux"),
            patch.object(blood.platform, "machine", return_value="x86_64"),
            patch.object(blood.shutil, "which", return_value="/bin/clang"),
            patch.object(blood.subprocess, "check_output", return_value="clang version 19.0"),
            patch.object(blood, "urlopen", return_value=io.BytesIO(b"bad")),
            patch.dict(blood.ARCHIVES, {"Linux": ("linux.tar.gz", 3, "0" * 64)}),
            patch.object(blood, "extract") as extract,
        ):
            env = {"PATH": "/bin"}
            with self.assertRaisesRegex(ValueError, "digest"):
                blood.setup(Path(temp) / "blood", env)
            extract.assert_not_called()
            self.assertEqual(env, {"PATH": "/bin"})
