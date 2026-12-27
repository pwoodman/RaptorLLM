"""Parser and run-order tests. No GPU or model files required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import gpu_bench as bench
else:
    import gpu_bench as bench


HW = """Vulkan 1.3+ devices:
  [0] AMD Radeon RX 9060 XT (discrete, subgroup=64, vram=15.92 GiB)
  [1] NVIDIA GeForce RTX 5070 (discrete, subgroup=32, vram=12.00 GiB) *
"""
LOG = """ocak: qwen4exp experts: 3 layers in VRAM (1092 MiB), 37 in host memory (14300 MiB, 37 with a VRAM cache of 128 experts), 0 on the CPU
Loaded model.gguf on Vulkan (qwen4exp) in 12010 ms
prompt: 47 tok (cache=0) 50.4 tok/s | decode: 96 tok 73.1 tok/s"""


class BenchTest(unittest.TestCase):
    def test_pack_abba_and_digest_check(self):
        digest = bench.hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            for bad in (False, True):
                out = Path(d) / f"{bad}.jsonl"
                argv = ["bench", "--cli", __file__, "--model", __file__, "--out", str(out),
                        "--gpu", "RTX 5070", "--drive-pack", __file__]

                def fake_run(cmd, **kwargs):
                    if cmd[-1] == "hw":
                        return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                    on = kwargs["env"]["RAPTOR_DRAFT"] == "on"
                    self.assertEqual("--drive-pack" in cmd, on)
                    log = LOG + " | mtp: 46/51"
                    if on:
                        log += f"\n[raptor-drive] pack={'bad' if bad else digest}\n[raptor-drive] accepted=4/7"
                    return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

                with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake_run),
                      patch("sys.stdout"), patch("sys.stderr")):
                    if bad:
                        with self.assertRaisesRegex(ValueError, "hash changed"):
                            bench.main()
                    else:
                        self.assertEqual(bench.main(), 0)
                        info, *rows = map(json.loads, out.read_text().splitlines())
                        self.assertEqual(info["pack_sha256"], digest)
                        self.assertEqual([r.get("drive_accepted") for r in rows], [None, 4, 4, None])

    def test_double_gate_checks_both_directions_and_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "candidate"
            other.write_bytes(b"B")
            for j, (pp, tg, expected) in enumerate([(100.8, 146.2, 0), (100.7, 160, 1), (120, 146.1, 1)]):
                argv = ["bench", "--cli", __file__, "--candidate-cli", str(other), "--require-double",
                        "--model", __file__, "--gpu", "RTX 5070", "--workloads", "code",
                        "--out", str(Path(d) / f"{j}.jsonl")]
                order = []

                def fake_run(cmd, **kwargs):
                    if cmd[-1] == "hw":
                        return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                    order.append("B" if Path(cmd[0]) == other else "A")
                    log = LOG
                    if order[-1] == "B":
                        rates = (pp, tg) if len(order) == 3 else (200, 200)
                        log = LOG.replace("50.4", str(rates[0])).replace("73.1", str(rates[1]))
                    return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

                with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake_run),
                      patch("sys.stdout"), patch("sys.stderr")):
                    self.assertEqual(bench.main(), expected)
                    self.assertEqual("".join(order), "ABBA")

    def test_lookup_checks_activation_and_answer(self):
        match = "[mtp-profile] block accepted=120/127\n"
        answer = bench.HEADER + "\n\n" + bench.EDIT_SOURCE

        def fake_run(cmd, env, **kwargs):
            if cmd[-1] == "hw":
                return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
            self.assertEqual(env["OCAK_MTP_PROFILE"], "1")
            enabled = env.get("OCAK_LOOKUP_BLOCK") == "128"
            self.assertIn(bench.EDIT_SOURCE, cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, answer.encode(), ((match if enabled else "") + LOG).encode())

        with tempfile.TemporaryDirectory() as d:
            argv = ["bench", "--cli", __file__, "--model", __file__, "--gpu", "RTX 5070",
                    "--lookup-block", "128", "--workloads", "header", "--out", str(Path(d) / "ok.jsonl")]
            with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake_run),
                  patch("sys.stdout"), patch("sys.stderr")):
                self.assertEqual(bench.main(), 0)
                rows = [json.loads(s) for s in Path(argv[-1]).read_text().splitlines()]
                self.assertEqual([r["blocks"] for r in rows[1:]], [[], ["120/127"], ["120/127"], []])
                argv[-1] = str(Path(d) / "inactive.jsonl")
                match = ""
                self.assertEqual(bench.main(), 1)
                argv[-1] = str(Path(d) / "wrong.jsonl")
                match, answer = "[mtp-profile] block accepted=120/127\n", bench.EDIT_SOURCE
                self.assertEqual(bench.main(), 1)

    def test_device_requires_selected_marker(self):
        self.assertEqual(bench.selected_gpu(HW), "NVIDIA GeForce RTX 5070")
        with self.assertRaises(ValueError):
            bench.selected_gpu(HW.replace("*", ""))

    def test_parse(self):
        r = bench.parse_run(LOG + " | mtp: 46/51 (90%)")
        self.assertEqual((r["host_layers"], r["cached_layers"], r["slots"]), (37, 37, 128))
        self.assertEqual((r["accepted"], r["drafted"], r["decode"]), (46, 51, 73.1))
        self.assertEqual(bench.parse_run(LOG)["drafted"], 0)
        oom = bench.parse_run("ocak: qwen4exp MTP head attached (model.gguf)\n"
                              "ocak: qwen4exp verify state not allocated (ERROR_OUT_OF_DEVICE_MEMORY)\n" + LOG)
        self.assertTrue(oom["mtp_attached"])
        self.assertEqual(oom["drafted"], 0)
        self.assertIn("ERROR_OUT_OF_DEVICE_MEMORY", oom["mtp_warnings"][0])
        for bad in (LOG.replace("Vulkan", "CPU"), LOG.split("prompt:")[0]):
            with self.assertRaises(ValueError):
                bench.parse_run(bad)

    def test_comparison_flags_greedy_difference(self):
        def fake_run(cmd, env, **kwargs):
            if cmd[-1] == "hw":
                return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
            self.assertNotIn("OCAK_GPU", env)
            self.assertEqual(env["OCAK_QWEN4_GTT_EXPERTS_MB"], "10240")
            self.assertEqual(env["OCAK_MTP_DRAFTS"], "3")
            off = env.get("OCAK_DISABLE_MTP") == "1"
            self.assertEqual(env.get("OCAK_PROMPT_LOOKUP") == "0", off)
            log = LOG if off else LOG + " | mtp: 46/51 (90%)"
            return subprocess.CompletedProcess(cmd, 0, b"different" if off else b"reply", log.encode())

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "test.jsonl"
            argv = ["bench", "--cli", __file__, "--model", __file__, "--out", str(out),
                    "--gpu", "RTX 5070", "--no-mtp", "--host-mib", "10240", "--drafts", "3"]
            with (patch.object(sys, "argv", argv), patch.dict(bench.os.environ, OCAK_GPU="0"),
                  patch.object(subprocess, "run", fake_run), patch("sys.stdout"), patch("sys.stderr")):
                self.assertEqual(bench.main(), 1)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(rows[0]["common"], {"OCAK_QWEN4_GTT_EXPERTS_MB": "10240", "OCAK_MTP_DRAFTS": "3"})
            self.assertEqual([r["variant"] for r in rows[1:]], list("ABBA"))

    def test_coop_control_and_mtp_guard(self):
        switches = []
        warning = ""
        drafts = " | mtp: 45/64 (70%)"

        def fake_run(cmd, env, **kwargs):
            if cmd[-1] == "hw":
                return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
            switches.append(env.get("OCAK_VK_COOP"))
            log = "ocak: qwen4exp MTP head attached (model.gguf)\n" + warning + LOG + drafts
            return subprocess.CompletedProcess(cmd, 0, b"reply", log.encode())

        with tempfile.TemporaryDirectory() as d:
            argv = ["bench", "--cli", __file__, "--model", __file__, "--gpu", "RTX 5070",
                    "--no-coop", "--require-mtp", "--out", str(Path(d) / "ok.jsonl")]
            with (patch.object(sys, "argv", argv), patch.dict(bench.os.environ, OCAK_VK_COOP="0"),
                  patch.object(subprocess, "run", fake_run), patch("sys.stdout")):
                self.assertEqual(bench.main(), 0)
                self.assertEqual(switches, [None, "0", "0", None])
                warning = "ocak: qwen4exp verify state not allocated (ERROR_OUT_OF_DEVICE_MEMORY)\n"
                argv[-1] = str(Path(d) / "warning.jsonl")
                with self.assertRaisesRegex(ValueError, "verifier"):
                    bench.main()
                warning, drafts = "", ""
                argv[-1] = str(Path(d) / "missing.jsonl")
                with self.assertRaisesRegex(ValueError, "verifier"):
                    bench.main()


if __name__ == "__main__":
    unittest.main()
