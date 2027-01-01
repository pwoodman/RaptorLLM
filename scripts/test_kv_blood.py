"""Model-free comparison of offline Blood tools with the Python reference."""
import importlib.util
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.kv_compare import metrics

SCRIPTS = Path(__file__).resolve().parent


@unittest.skipUnless(shutil.which("blood") and shutil.which("clang"), "needs the Blood toolchain")
class BloodKvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.exe = cls.root / ("kvtools.exe" if sys.platform == "win32" else "kvtools")
        subprocess.run(["blood", "--frozen", "build", "-o", cls.exe], cwd=SCRIPTS / "kv_blood", check=True)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "codebooks need NumPy")
    def test_shader_tables(self):
        for args in ([], ["--blood", self.exe]):
            subprocess.run([sys.executable, SCRIPTS / "kv_codebooks.py", "--check", *args], check=True)

    def test_compare(self):
        rng = random.Random(1027)
        tokens = [rng.randrange(256) for _ in range(500)]

        def probe(i):
            return dict(pos=i, nll=rng.random() * 7,
                        top=[[j, -4 - rng.random()] for j in rng.sample(range(256), 200)])

        positions = [*range(8, 40), *range(192, 224), *range(384, 416)]
        a, b = [dict(tokens=tokens, probes=[probe(i) for i in positions]) for _ in range(2)]
        b["probes"][0]["top"] = a["probes"][0]["top"]
        got = metrics(a, b, blood=self.exe)
        for key, expected in metrics(a, b).items():
            self.assertAlmostEqual(got[key], expected, places=11)

        # The reference server may omit positions or a real next-token loss.
        a["probes"][0]["nll"] = None
        del a["probes"][33]
        paths = [self.root / "ref.json", self.root / "probe.json"]
        for data, path in zip([a, b], paths):
            path.write_text(json.dumps(data), encoding="utf-8")
        cmd = [sys.executable, SCRIPTS / "depth_compare.py", "cmp"]
        self.assertEqual(subprocess.check_output([*cmd, *paths]),
                         subprocess.check_output([*cmd, "--blood", self.exe, *paths]))

    def test_bad_probes(self):
        p = dict(pos=0, nll=0.5, top=[[1, -0.5]])
        ref = dict(tokens=[1, 2], probes=[p])
        for other in [dict(ref, tokens=[1, 3]), dict(ref, probes=[]),
                      dict(ref, probes=[dict(p, pos=1)]), dict(ref, probes=[dict(p, top=[])])]:
            proc = subprocess.run([self.exe, "metrics"], capture_output=True,
                                  input=json.dumps(dict(reference=ref, candidate=other)).encode())
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(proc.stdout)
