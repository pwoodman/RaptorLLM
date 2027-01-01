import contextlib
import csv
import io
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.expert_profile import priorities
from scripts.expert_replay import compare, main, read_trace, replay, shared_misses


class ExpertReplayTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("blood") and shutil.which("clang"), "needs the Blood toolchain")
    def test_blood_trace_studies_match_python(self):
        scripts = Path(__file__).resolve().parent
        rng = random.Random(524)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            exe = root / ("experts.exe" if sys.platform == "win32" else "experts")
            subprocess.run(["blood", "--frozen", "build", "-o", exe], cwd=scripts / "expert_blood", check=True)
            train, test = root / "train.txt", root / "test.txt"
            for path in (train, test):
                with path.open("w", encoding="utf-8") as f:
                    for _ in range(65):
                        for layer in range(5):
                            print(layer, *rng.sample(range(16 + 9 * layer), 8), file=f)
            lines = train.read_text().splitlines()
            for slots, span in [(8, 1), (12, 4), (32, 15), (128, 4)]:
                self.assertEqual(priorities(lines, 5, slots, span, blood=exe), priorities(lines, 5, slots, span))
            # Leave a partial final bank and compare the complete CSV, including
            # pinning costs, tie breaking, blank fields and second-half counts.
            args = [sys.executable, scripts / "expert_replay.py", train, test, "--layers", "5",
                    "--slots", "12", "32", "--pins", "0", "2", "4", "--host-layers", "3", "1", "4"]
            for bank in [[], ["--bank", "1"], ["--bank", "2"]]:
                self.assertEqual(subprocess.check_output(args + bank + ["--blood", exe]),
                                 subprocess.check_output(args + bank))

    def test_late_hit_protected_and_ties_use_lowest_slot(self):
        rows = [(1, 2, 3, 4, 5, 6, 7, 8), (9, 1), (2, 3, 9)]
        self.assertEqual(list(replay(rows, 8)), [8, 1, 1])

    def test_bonus_keeps_repeated_expert(self):
        rows = [tuple(range(8)), (0,), tuple(range(1, 8)), (8,), (0,)]
        # All seven peers also get a bonus at step 3. Expert 0 is now oldest.
        self.assertEqual(list(replay(rows, 8)), [8, 0, 0, 1, 1])
        rows[2] = tuple(range(8, 15))
        rows[3] = (15,)
        self.assertEqual(list(replay(rows, 8)), [8, 0, 7, 1, 0])

    def test_preloads_charged_even_when_unused(self):
        train = [[tuple(range(8))] * 32]
        test = [[tuple(range(8, 16))] * 32]
        control = compare(train, test, 12, 0)
        trial = compare(train, test, 12, 4)
        self.assertEqual(control["total_loads"], 8)
        self.assertEqual(trial["total_loads"], 12)
        self.assertEqual(trial["second_half_misses"], 0)
        self.assertEqual(trial["layer_steps_with_misses"], 1)
        self.assertEqual(compare(train, train, 12, 4)["misses"], 4)
        with self.assertRaises(ValueError):
            compare(train, test, 12, 5)

    def test_banks_isolate_ids_and_preserve_tail_capacity(self):
        hot = [tuple(range(8))] * 32
        cold = [tuple(range(8 * (i % 2), 8 * (1 + i % 2))) for i in range(32)]
        self.assertEqual(shared_misses([hot, hot, hot], 8, 2), 24)
        separate = sum(sum(replay(layer, 12)) for layer in [hot, cold])
        self.assertEqual(shared_misses([hot, cold], 12, 1), separate)
        self.assertLess(shared_misses([hot, cold], 12, 2), separate)
        with self.assertRaises(ValueError):
            shared_misses([hot, hot], 12, 3)

    def test_trace_shape_and_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routes.txt"
            step = "0 0 1 2 3 4 5 6 7\n1 8 9 10 11 12 13 14 255\n"
            path.write_text(step * 32)
            self.assertEqual(read_trace(path, 2)[1][31][-1], 255)
            for bad in (step * 31, step * 32 + step.splitlines()[0], step.replace("255", "256"),
                        step.replace("255", "9"), step.replace("1 8", "0 8"), "\n"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read_trace(path, 2)

    def test_cli_filters_layers_and_rejects_reused_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            a = Path(directory) / "a.txt"
            b = a.with_name("b.txt")
            step = "0 0 1 2 3 4 5 6 7\n1 8 9 10 11 12 13 14 15\n"
            a.write_text(step * 32)
            b.write_text(step.replace("15", "16") * 32)
            args = ["expert_replay", str(a), str(b), "--layers", "2", "--slots", "12",
                    "--pins", "4", "--host-layers"]
            output = io.StringIO()
            with patch("sys.argv", args + ["1"]), contextlib.redirect_stdout(output):
                main()
            rows = list(csv.DictReader(output.getvalue().splitlines()))
            self.assertEqual([r["total_loads"] for r in rows], ["8", "8"])
            self.assertEqual([r["misses"] for r in rows], ["8", "4"])
            for bad in (["0"], ["1", "1"], ["2"]):
                with patch("sys.argv", args + bad), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        main()
