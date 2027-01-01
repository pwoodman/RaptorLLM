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
LOG = """raptor: qwen4exp experts: 3 layers in VRAM (1092 MiB), 37 in host memory (14300 MiB, 37 with a VRAM cache of 128 experts), 0 on the CPU
Loaded model.gguf on Vulkan (qwen4exp) in 12010 ms
prompt: 47 tok (cache=0) 50.4 tok/s | decode: 96 tok 73.1 tok/s"""


class BenchTest(unittest.TestCase):
    def test_dflash_verification_trial_is_candidate_only(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "comparison.jsonl"
            argv = ["bench", "--cli", __file__, "--model", __file__, "--gpu", "RTX",
                    "--candidate-cli", __file__, "--candidate-dflash", __file__, "--trial", "vk-verify",
                    "--dflash-max-proposals", "3", "--blocks", "1", "--out", str(out)]
            arms = []

            def fake(cmd, env, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                draft = "--dflash-model" in cmd
                arms.append(draft)
                self.assertEqual(env["RAPTOR_DFLASH"], "1" if draft else "0")
                self.assertEqual(env.get("RAPTOR_DFLASH_MAX_PROPOSALS"), "3" if draft else None)
                self.assertEqual(env.get("RAPTOR_VK_VERIFY"), "1" if draft else None)
                log = LOG + "\n"
                runtime = dict(dropped=0, drafting={})
                if draft:
                    log += "DFlash-2 drafter attached (test, block=16)\nDFlash2 proposal limit 3, minimum likelihood 0\n"
                    runtime["drafting"]["dflash"] = dict(steps=2, proposed=5)
                log += "[runtime-measure] " + json.dumps(runtime)
                return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

            with patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake), patch("sys.stdout"):
                self.assertEqual(bench.main(), 0)
            self.assertEqual(arms, [False, True, True, False])

    def test_dflash_rejects_unrelated_trials(self):
        args = ["bench", "--model", __file__, "--gpu", "GPU", "--out", "unused",
                "--candidate-dflash", __file__, "--trial", "fixed-1"]
        with patch.object(sys, "argv", args), patch("sys.stderr"), self.assertRaises(SystemExit) as rejection:
            bench.main()
        self.assertEqual(rejection.exception.code, 2)

    def test_dflash_limits_require_a_candidate_and_valid_bounds(self):
        for flags in (["--dflash-max-proposals", "4"], ["--candidate-dflash", __file__, "--dflash-max-proposals", "0"],
                      ["--candidate-dflash", __file__, "--dflash-min-likely", "nan"]):
            args = ["bench", "--model", __file__, "--gpu", "GPU", "--out", "unused", *flags]
            with patch.object(sys, "argv", args), patch("sys.stderr"), self.assertRaises(SystemExit) as rejection:
                bench.main()
            self.assertEqual(rejection.exception.code, 2)

    def test_dflash_checks_applied_limits_and_counts(self):
        log = "raptor: DFlash2 proposal limit 7, minimum likelihood 0.25"
        stats = dict(proposed=12, steps=2)
        bench.verify_dflash_limits(log, stats, 7, 0.25)
        bench.verify_dflash_limits("DFlash-2 drafter attached (example, block=16, taps=[])", stats, 15, None)
        trace = dict(steps=[dict(source="other", proposed=n) for n in [3, 9]])
        with self.assertRaisesRegex(ValueError, "trace"):
            bench.verify_dflash_limits(log, stats, 7, 0.25, trace)
        for line, cap, cutoff in [("", 7, 0.25), (log, 3, 0.25), (log, 7, 0.5)]:
            with self.assertRaises(ValueError):
                bench.verify_dflash_limits(line, stats, cap, cutoff)
        with self.assertRaises(ValueError):
            bench.verify_dflash_limits(log, dict(proposed=15, steps=2), 7, 0.25)

    def test_official_native_placement_is_cpu_work(self):
        log = "raptor: official llama.cpp MTP head attached (8192 state values)\n" + LOG.split("\n", 1)[1].replace(
            "Vulkan (qwen4exp)", "vulkan (llama.cpp b13865, AMD Radeon RX 9060 XT, 22 host expert layers)")
        row = bench.parse_run(log)
        self.assertTrue(row["mtp_attached"])
        self.assertEqual(row["cpu_layers"], 22)
        self.assertNotIn("host_layers", row)
        self.assertNotIn("native_drafted", row)
        self.assertEqual(row["official_device"], "AMD Radeon RX 9060 XT")
        self.assertTrue(bench.parse_run(log + "\nMTP disabled")["mtp_warnings"])

    def test_process_sampling_covers_both_arms_and_keeps_missing_values(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "paired.jsonl"
            argv = ["bench", "--cli", __file__, "--candidate-cli", __file__, "--model", __file__,
                    "--gpu", "RTX", "--workloads", "audit", "--sample-resources", "--out", str(out)]
            def capture(cmd, env):
                return (subprocess.CompletedProcess(cmd, 0, b"reply", LOG.encode()),
                        {"samples": 2, "missing": {"shared_bytes": "no counter"}})
            with (patch.object(sys, "argv", argv), patch.object(sys, "platform", "win32"),
                  patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, HW.encode(), b"")),
                  patch.object(bench, "capture_resources", side_effect=capture) as run,
                  patch("sys.stdout"), patch("sys.stderr")):
                bench.main()
            header, *rows = map(json.loads, out.read_text().splitlines())
            self.assertEqual(header["sample_resources"], "windows-process")
            self.assertEqual(run.call_count, 4)
            self.assertEqual("".join(row["variant"] for row in rows), "ABBA")
            self.assertTrue(all(row["resources"]["missing"]["shared_bytes"] == "no counter" for row in rows))

    def test_official_runtime_cannot_silently_fall_back(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for lib in ("ggml-base", "ggml-cpu-haswell", "ggml-vulkan", "ggml", "libomp", "llama", "raptor-stock"):
                (root / (lib + ".dll")).write_bytes(b"fixture")
            argv = ["bench", "--cli", __file__, "--candidate-cli", __file__, "--model", __file__, "--gpu", "RTX",
                    "--candidate-runtime", d, "--out", str(root / "output")]
            arms = []
            def fake(cmd, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                arms.append(kwargs["env"].get("RAPTOR_STOCK_DIR"))
                log = LOG + '\n[runtime-measure] {"dropped":0}'
                return subprocess.CompletedProcess(cmd, 0, b"reply", log.encode())
            with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake),
                  patch("sys.stdout"), patch("sys.stderr"), self.assertRaisesRegex(ValueError, "Official runtime")):
                bench.main()
            self.assertEqual(arms, [None, str(root.resolve())])
            header = json.loads((root / "output").read_text().splitlines()[0])
            self.assertEqual(len(header["official_sha256"]), 7)
            self.assertNotIn(d, str(header))

    def setUp(self):
        # Synthetic commands must never contend with a real hardware run.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        temp = patch.object(tempfile, "gettempdir", return_value=folder.name)
        temp.start()
        self.addCleanup(temp.stop)

    def test_history_detects_repeats_and_allows_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            history = Path(d) / "history.jsonl"
            argv = ["bench", "--cli", __file__, "--candidate-cli", __file__, "--model", __file__,
                    "--gpu", "RTX", "--history", str(history), "--driver", "32", "--require-double",
                    "--out", str(Path(d) / "first.jsonl")]
            def fake(cmd, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                return subprocess.CompletedProcess(cmd, 0, b"reply", LOG.encode())
            with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake),
                  patch("sys.stdout"), patch("sys.stderr")):
                self.assertEqual(bench.main(), 1)
                argv[-1] = str(Path(d) / "again.jsonl")
                with self.assertRaisesRegex(ValueError, "already missed"):
                    bench.main()
                self.assertFalse(Path(argv[-1]).exists())
                argv.extend(["--repeat-reason", "repeat after cooling"])
                self.assertEqual(bench.main(), 1)
                del argv[-2:]
                argv[argv.index("--driver") + 1] = "33"
                with self.assertRaises(FileExistsError):
                    bench.main()
                argv[-1] = str(Path(d) / "new.jsonl")
                self.assertEqual(bench.main(), 1)
            log = history.read_text(encoding="utf-8")
            rows = list(map(json.loads, (Path(d) / "first.jsonl").read_text(encoding="utf-8").splitlines()))[1:]
            self.assertEqual(len(rows), 4)
            for row in rows:
                for key in ("started_utc", "finished_utc"):
                    self.assertEqual(bench.datetime.fromisoformat(row[key]).tzinfo, bench.timezone.utc)
            self.assertNotIn("thread-safe queue", log)
            self.assertNotIn(json.dumps(d)[1:-1], log)
            events = list(map(json.loads, log.splitlines()))
            self.assertEqual([e["status"] for e in events[1::2]], ["missed", "missed", "interrupted", "missed"])
            self.assertEqual(events[0]["experiment"], events[2]["experiment"])
            self.assertNotEqual(events[2]["experiment"], events[4]["experiment"])
            self.assertEqual(events[2]["reason"], "repeat after cooling")
            self.assertEqual(events[1]["medians"][1]["decode"], 73.1)
            self.assertEqual(len(events[1]["failures"]), 4)
            self.assertIn("code pair 2 decode below 2x", events[1]["failures"])

    def test_gpu_reservation_covers_both_hardware_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            first.write_bytes(b"control")
            second.write_bytes(b"candidate")
            argv = ["bench", "--cli", str(first), "--candidate-cli", str(second),
                    "--model", __file__, "--gpu", "RTX 5070", "--workloads", "code",
                    "--out", str(Path(tmp) / "probe.jsonl")]
            probes = []

            def run(cmd, **kwargs):
                if cmd[-1] == "hw":
                    probes.append(Path(cmd[0]))
                    with self.assertRaises(OSError), bench.control.reservation():
                        self.fail("hardware probe ran outside GPU reservation")
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                return subprocess.CompletedProcess(cmd, 0, b"answer", LOG.encode())

            with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", run),
                  patch.object(tempfile, "gettempdir", return_value=tmp), patch("sys.stdout")):
                self.assertEqual(bench.main(), 0)
            self.assertEqual(probes, [first.resolve(), second.resolve()])

    def test_lock_excludes_other_runners_and_releases(self):
        with bench.control.reservation():
            with self.assertRaises(OSError), bench.control.reservation():
                self.fail("second reservation succeeded")
        with bench.control.reservation():
            pass

    def test_raw_mode_saves_both_streams_in_run_order(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out, capture = root / "report.jsonl", root / "capture"
            argv = ["bench", "--cli", __file__, "--candidate-cli", __file__, "--model", __file__,
                    "--gpu", "RTX", "--raw", "--out", str(out), "--capture-dir", str(capture)]

            def fake(cmd, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                self.assertIn("--raw", cmd)
                self.assertNotIn("--no-think", cmd)
                self.assertEqual(cmd[cmd.index("--prompt") + 1], bench.prompt("code"))
                return subprocess.CompletedProcess(cmd, 0, b"reply", LOG.encode())

            with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake),
                  patch("sys.stdout")):
                self.assertEqual(bench.main(), 0)

            self.assertTrue(json.loads(out.read_text(encoding="utf-8").splitlines()[0])["raw"])
            for index, arm in enumerate("ABBA", start=1):
                stem = f"{index:03d}-code-{arm}"
                self.assertEqual((capture / f"{stem}.out").read_bytes(), b"reply")
                self.assertEqual((capture / f"{stem}.log").read_bytes(), LOG.encode())

    def test_can_wait_for_reservation_without_stealing_it(self):
        lock = bench.control.reservation()
        lock.__enter__()
        self.addCleanup(lock.__exit__, None, None, None)
        with patch.object(bench.control.time, "sleep", side_effect=lambda _: lock.__exit__(None, None, None)) as wait:
            with bench.control.reservation(timeout=10):
                wait.assert_called_once()

    def test_shadow_cost_survival_and_recovery(self):
        gate = bench.control.ShadowGate()
        self.assertAlmostEqual(gate.rate([.90, .75], 28, 10), 2575 / 28)
        self.assertAlmostEqual(gate.rate([.90, .75, .50], 36, 10), 2912.5 / 36)
        self.assertEqual(gate.rate([1, 1], 10, 2), 200)
        self.assertIsNone(gate.rate([float("nan")], 10, 2))
        self.assertIsNone(gate.rate([], 0, 2))
        step = dict(source="native", proposed=3, verified=3, accepted=3,
                    step_ms=40, context=3000, active_slots=1, next="bonus")
        self.assertEqual(gate.observe(step, 10)["shadow_depth"], 3)
        self.assertIsNone(gate.observe(dict(step, step_ms=-1), 10))
        for _ in range(64):
            gate.observe(dict(step, proposed=2, verified=2, accepted=2, step_ms=20), 10)
            choice = gate.observe(step, 10)
        self.assertEqual(choice["shadow_depth"], 2)
        self.assertEqual(gate.observe(dict(step, context=6000), 10)["shadow_depth"], 2)
        self.assertEqual(gate.observe(dict(step, active_slots=2), 10)["shadow_depth"], 3)
        for _ in range(150):
            choice = gate.observe(dict(step, step_ms=15), 10)
        self.assertEqual(choice["shadow_depth"], 3)

    def test_trace_reconciles_censored_positions_and_cache_phases(self):
        step = dict(context=60, active_slots=1, source="native", proposed=3, accepted=0,
                    verified=1, committed=1, eligible=["plain", "native"], next="correction",
                    lookup_ms=0, position_ms=[2, 2, 2], verify_ms=13, restore_ms=1, step_ms=20)
        def layers(n):
            return [[4, dict(hits=n, misses=n, fill_bytes=n * 256)]]
        trace = dict(steps=[step.copy(), step.copy()], dropped_steps=0, handoffs=0,
                     before_layers=layers(2), prefill_layers=layers(4))
        runtime = dict(trace=trace, ctx=100, layers=layers(10), expert_cache=layers(10)[0][1])
        totals = dict(proposed=6, accepted=0, emitted=0, verify_ms=26, restore_ms=2)
        row = dict(runtime=runtime, draft_sources=dict(native=totals), output_tokens=3, limit=10)
        bench.validate_steps(row)
        self.assertEqual([p["verified"] for p in runtime["positions"]["native"]], [2, 0, 0])
        self.assertEqual(runtime["decode_cache"][4]["fill_bytes"], 1536)
        self.assertEqual(runtime["prefill_cache"][4]["fill_bytes"], 512)
        self.assertEqual(trace["steps"][1]["confidence"], [1 / 3, .5, .5])
        trace["steps"][1]["verified"] = 2
        with self.assertRaisesRegex(ValueError, "Invalid step"):
            bench.validate_steps(row)
        trace["dropped_steps"] = 1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench.validate_steps(row)

    def test_fixed_reservation_requires_native_and_depth_three(self):
        for flags in ([], ["--require-mtp", "--drafts", "2"]):
            args = ["bench", "--model", __file__, "--gpu", "GPU", "--out", "unused",
                    "--trial", "fixed-1", *flags]
            with patch.object(sys, "argv", args), patch("sys.stderr"), self.assertRaises(SystemExit):
                bench.main()

    def test_recycling_counts_declines_and_excludes_plain_and_timing_trials(self):
        self.assertNotIn("recycle-miss", bench.control.TRIALS)
        self.assertEqual(bench.control.EXPERIMENTS["recycle-miss"], {"RAPTOR_RECYCLE_MISS": "1"})
        for option in ("--plain", "--require-double"):
            args = ["bench", "--model", __file__, "--gpu", "GPU", "--out", "unused",
                    "--trial", "recycle-miss", option]
            with patch.object(sys, "argv", args), patch("sys.stderr"), self.assertRaises(SystemExit):
                bench.main()
        common = dict(context=20, active_slots=1, eligible=["plain", "lookup"], recycled=True,
                      lookup_ms=1, position_ms=[], verify_ms=0, restore_ms=0, step_ms=10)
        hit = dict(common, source="lookup", proposed=1, accepted=1, verified=1, committed=2, next="bonus")
        decline = dict(common, source="plain", proposed=0, accepted=0, verified=0, committed=1, next="target")
        trace = dict(steps=[hit, decline], dropped_steps=0, handoffs=0, before_layers=[], prefill_layers=[])
        runtime = dict(trace=trace, ctx=100, layers=[])
        totals = dict(proposed=1, accepted=1, emitted=1, verify_ms=0, restore_ms=0)
        row = dict(runtime=runtime, draft_sources=dict(lookup=totals), output_tokens=4, limit=10)
        bench.validate_steps(row)
        self.assertEqual(runtime["recycling"], dict(candidates=2, proposed=1, verified=1, accepted=1))
        hit["proposed"] = 2
        with self.assertRaisesRegex(ValueError, "Invalid step"):
            bench.validate_steps(row)

    def test_efficiency_uses_complete_steps_and_actual_emissions(self):
        plain = dict(context=50, active_slots=1, source="plain", proposed=0, accepted=0,
                     verified=0, committed=1, eligible=["plain", "native"], next="target",
                     lookup_ms=0, position_ms=[], verify_ms=0, restore_ms=0, step_ms=10)
        bonus = dict(plain, context=51, source="native", proposed=2, accepted=2,
                     verified=2, committed=3, next="bonus", step_ms=30)
        # The last draft is an accepted end marker. It produces no token.
        end = dict(bonus, context=54, proposed=1, accepted=1, verified=1,
                   committed=0, next=None, step_ms=5)
        trace = dict(steps=[plain, bonus, end], dropped_steps=0, handoffs=0,
                     before_layers=[], prefill_layers=[])
        runtime = dict(trace=trace, ctx=100, layers=[])
        totals = dict(proposed=3, accepted=3, emitted=2, verify_ms=0, restore_ms=0)
        row = dict(runtime=runtime, draft_sources=dict(native=totals), output_tokens=5, limit=10)
        bench.validate_steps(row)
        stats = runtime["efficiency"]
        self.assertEqual(stats["native"]["accepted_per_ms"], 3 / 35)
        self.assertEqual(stats["native"]["committed_per_ms"], 3 / 35)
        self.assertEqual(stats["native"]["accepted_per_step"], 1.5)
        self.assertEqual(stats["plain"]["committed_per_ms"], 0.1)
        self.assertIsNone(stats["plain"]["accepted_per_ms"])
        for change in (dict(step_ms=0), dict(source="plain"), dict(next="bonus")):
            trace["steps"][-1] = dict(end, **change)
            with self.assertRaisesRegex(ValueError, "Invalid step"):
                bench.validate_steps(row)

    def test_recycle_trial_checks_actual_activity_and_records_success(self):
        import hashlib

        with tempfile.TemporaryDirectory() as d:
            history = Path(d) / "ledger.jsonl"
            out = Path(d) / "comparison.jsonl"
            argv = ["bench", "--cli", __file__, "--model", __file__, "--gpu", "RTX",
                    "--workloads", "prose", "--trial", "recycle-miss", "--history", str(history),
                    "--out", str(out)]
            allow = True
            terminal = False

            def fake(cmd, env, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                self.assertEqual(env["RAPTOR_STEP_TRACE"], "1")
                self.assertEqual(env["RAPTOR_MEASURE"], "1")
                self.assertIn(env["RAPTOR_RECYCLE_MISS"], ("0", "1"))
                trial = env.get("RAPTOR_RECYCLE_MISS") == "1"
                step = dict(context=50, active_slots=1, eligible=["plain", "lookup"],
                            lookup_ms=0, position_ms=[], verify_ms=0, restore_ms=0, step_ms=10,
                            recycled=trial and allow, source="lookup", proposed=1, accepted=0,
                            verified=int(not terminal), committed=int(not terminal),
                            next=None if terminal else "correction")
                trace = dict(steps=[step], dropped_steps=0, handoffs=0, before_layers=[], prefill_layers=[])
                runtime = dict(ctx=100, layers=[], trace=trace, dropped=0)
                counts = {k: dict(proposed=int(k == "lookup"), accepted=0, emitted=0, verify_ms=0, restore_ms=0)
                          for k in ("native", "lookup", "drive", "other")}
                log = (LOG.replace("96 tok", "1 tok" if terminal else "2 tok") + " | drafts: 0/1 (0%)\n[draft-sources] "
                       + json.dumps(counts) + "\n[runtime-measure] " + json.dumps(runtime))
                return subprocess.CompletedProcess(cmd, 0, b"same text", log.encode())

            with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake),
                  patch("sys.stdout"), patch("sys.stderr")):
                self.assertEqual(bench.main(), 0)
                argv[-1] = str(Path(d) / "retry.jsonl")
                with self.assertRaisesRegex(ValueError, "already passed"):
                    bench.main()
                argv.extend(["--repeat-reason", "negative control"])
                allow = False
                self.assertEqual(bench.main(), 1)
                # A terminal step can end before a proposed draft is checked.
                argv[-3] = str(Path(d) / "terminal.jsonl")
                argv[-1] = "terminal step"
                allow = terminal = True
                self.assertEqual(bench.main(), 1)
            header, *rows = map(json.loads, out.read_text().splitlines())
            self.assertEqual(header["variant_a"], {"RAPTOR_RECYCLE_MISS": "0"})
            self.assertEqual(header["variant_b"], {"RAPTOR_RECYCLE_MISS": "1"})
            self.assertEqual([r["runtime"]["recycling"]["proposed"] for r in rows], [0, 1, 1, 0])
            self.assertEqual(rows[1]["regime"], "prose")
            self.assertEqual(rows[1]["overlap"], "fresh")
            self.assertEqual(rows[1]["prompt_sha256"], hashlib.sha256(bench.prompt("prose").encode()).hexdigest())
            self.assertEqual(json.loads(history.read_text().splitlines()[-1])["failures"],
                             ["prose no verified recycling candidates"])

    def test_fresh_domain_prompts_are_distinct(self):
        prompts = [bench.prompt(w) for w in bench.WORKLOADS]
        self.assertEqual(len(set(prompts)), len(bench.WORKLOADS))
        self.assertEqual(prompts, [bench.prompt(w) for w in bench.WORKLOADS])
        self.assertEqual(bench.WORKLOADS["prose"], "prose")
        with self.assertRaises(ValueError):
            bench.prompt("misspelled")

    def test_isolate_dflash_keeps_backend_and_binary_fixed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cli = root / "cli.exe"
            cli.write_bytes(b"fixture")
            seen = []

            def fake(cmd, env, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                self.assertEqual(Path(cmd[0]), cli.resolve())
                self.assertEqual(cmd[cmd.index("--backend") + 1], "vk")
                on = "--dflash-model" in cmd
                self.assertNotEqual("--plain" in cmd, on)
                seen.append(on)
                stats = {"dropped": 0, "drafting": {"dflash": {"proposed": 5 if on else 0}}}
                log = LOG
                if on:
                    log = "DFlash-2 drafter attached\n" + log + " | drafts: 4/5"
                return subprocess.CompletedProcess(cmd, 0, b"same", (log + "\n[runtime-measure] " + json.dumps(stats)).encode())

            out = root / "check.jsonl"
            argv = ["bench", "--cli", str(cli), "--model", __file__, "--candidate-dflash", __file__,
                    "--isolate-dflash", "--gpu", "RTX", "--out", str(out)]
            with patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake), patch("sys.stdout"):
                self.assertEqual(bench.main(), 0)
            self.assertEqual(seen, [False, True, True, False])
            self.assertEqual(json.loads(out.read_text().splitlines()[0])["flags"]["backend"], "vk")

    def test_paired_vulkan_builds_require_proposals(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            binaries = []
            for name in ("base", "new"):
                (root / name).mkdir()
                cli = root / name / "cli.exe"
                cli.write_bytes(name.encode())
                cli.with_name("raptor_blood.dll").write_bytes(name.encode())
                binaries.append(cli)
            seen = []

            def fake(cmd, env, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                self.assertIn("--dflash-model", cmd)
                self.assertEqual(cmd[cmd.index("--backend") + 1], "vk")
                self.assertEqual(env["RAPTOR_DFLASH"], "1")
                self.assertEqual(env["RAPTOR_DFLASH_SAMPLING"], "greedy")
                seen.append(Path(cmd[0]))
                stats = {"dropped": 0, "drafting": {"dflash": {"proposed": proposals}}}
                log = "DFlash-2 drafter attached\n" + LOG
                log += " | drafts: 4/5\n[runtime-measure] " + json.dumps(stats)
                return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

            out = root / "check.jsonl"
            argv = ["bench", "--cli", str(binaries[0]), "--candidate-cli", str(binaries[1]), "--model", __file__,
                    "--candidate-dflash", __file__, "--paired-dflash",
                    "--gpu", "RTX", "--out", str(out)]
            with patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake), patch("sys.stdout"):
                proposals = 5
                self.assertEqual(bench.main(), 0)
                self.assertEqual(seen, binaries + binaries[::-1])
                meta = json.loads(out.read_text().splitlines()[0])
                self.assertNotEqual(meta["control_blood_sha256"], meta["candidate_blood_sha256"])
                argv[-1] = str(root / "failed.jsonl")
                proposals = 0
                with self.assertRaisesRegex(ValueError, "missing verified proposals"):
                    bench.main()

    def test_dflash_b_only_requires_verified_proposals(self):
        with tempfile.TemporaryDirectory() as d:
            draft = Path(d) / "dflash-fixture.gguf"
            draft.write_bytes(b"fixture")
            seen = []
            def fake(cmd, env, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                on = "--dflash-model" in cmd
                self.assertEqual(env["RAPTOR_DFLASH"], "1" if on else "0")
                self.assertEqual(env["RAPTOR_MEASURE"], "1")
                seen.append(on)
                runtime = {"dropped": 0, "drafting": {"dflash": {"proposed": count if on else 0}}}
                log = ("DFlash-2 drafter attached\n" if on else "") + LOG + "\n[runtime-measure] " + json.dumps(runtime)
                return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

            for count in (3, 0):
                out = Path(d) / f"{count}.jsonl"
                argv = ["bench", "--cli", __file__, "--candidate-dflash", str(draft), "--model", __file__,
                        "--out", str(out), "--gpu", "RTX", "--workloads", "code"]
                with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake), patch("sys.stdout")):
                    if count:
                        self.assertEqual(bench.main(), 0)
                        self.assertEqual(seen, [False, True, True, False])
                        header = json.loads(out.read_text().splitlines()[0])
                        self.assertEqual(header["dflash"]["file"], draft.name)
                        self.assertNotIn(d, str(header))
                    else:
                        with self.assertRaisesRegex(ValueError, "missing verified proposals"):
                            bench.main()

    def test_plain_compares_both_orders_and_rejects_drafts(self):
        with tempfile.TemporaryDirectory() as d:
            for case, speeds, expected in [
                    ("pass", [50, 60, 60, 50], 0), ("ab", [50, 59, 70, 50], 1),
                    ("ba", [50, 70, 59, 50], 1), ("draft", [50, 60, 60, 50], "speculation"),
                    ("short", [50, 60, 60, 50], "complete timed generation"),
                    ("head", [50, 60, 60, 50], "speculation"),
                    ("pack", [50, 60, 60, 50], "speculation")]:
                out = Path(d) / f"{case}.jsonl"
                argv = ["bench", "--cli", __file__, "--candidate-cli", __file__, "--model", __file__,
                        "--out", str(out), "--gpu", "RTX 5070", "--plain", "--min-decode-gain", "20"]

                def fake_run(cmd, env, **kwargs):
                    if cmd[-1] == "hw":
                        return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                    for key in ("RAPTOR_PROMPT_LOOKUP", "RAPTOR_SELF_DRAFT", "RAPTOR_ZAYA_DRAFT", "RAPTOR_DFLASH"):
                        self.assertEqual(env[key], "0")
                    self.assertEqual(env["RAPTOR_DISABLE_MTP"], "1")
                    self.assertEqual(env["RAPTOR_DRAFT"], "off")
                    log = LOG.replace("73.1", str(speeds.pop(0)))
                    if case == "short":
                        log = log.replace("96 tok", "95 tok")
                    if not speeds:
                        log += {"draft": " | mtp: 0/1", "head": "\nMTP head attached",
                                "pack": "\n[raptor-drive] pack=example"}.get(case, "")
                    return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

                with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake_run),
                      patch("sys.stdout"), patch("sys.stderr")):
                    if isinstance(expected, str):
                        with self.assertRaisesRegex(ValueError, expected):
                            bench.main()
                    else:
                        self.assertEqual(bench.main(), expected)
                        self.assertEqual(speeds, [])

    def test_cache_priorities_only_apply_to_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "slots.jsonl"
            argv = ["bench", "--model", __file__, "--cli", __file__, "--gpu", "RTX", "--out", str(out),
                    "--cache-priorities", "50,150"]
            def simulate(cmd, env, **kwargs):
                if cmd[-1] == "hw":
                    return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                log = LOG
                if env.get("RAPTOR_CACHE_PRIORITIES") == "50,150":
                    log += "\nraptor: qwen4exp layer cache slots: [40, 56]"
                return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())
            with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", simulate), patch("sys.stdout")):
                self.assertEqual(bench.main(), 0)
            runs = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual([row.get("layer_slots") for row in runs if "variant" in row],
                             [None, [40, 56], [40, 56], None])

    def test_plain_rejects_incompatible_options(self):
        for option in (["--trial", "depth-yield"], ["--cache-priorities", "49,150"], ["--require-mtp"], ["--no-mtp"], ["--drive-pack", __file__], ["--drafts", "1"],
                       ["--lookup-block", "64"], ["--min-decode-gain", "nan"], ["--min-decode-gain", "20"]):
            argv = ["bench", "--model", __file__, "--cli", __file__, "--gpu", "RTX", "--out", "unused",
                    "--plain", *option]
            with (patch.object(sys, "argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit),
                  patch.object(subprocess, "run", side_effect=AssertionError("unexpected GPU probe"))):
                bench.main()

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

    def test_double_gate_rejects_busy_and_truncated_runs(self):
        with tempfile.TemporaryDirectory() as d:
            for label in ("busy", "short", "profiling"):
                argv = ["bench", "--cli", __file__, "--candidate-cli", __file__, "--require-double",
                        "--model", __file__, "--gpu", "RTX 5070", "--workloads", "code",
                        "--idle-timeout", "5", "--out", str(Path(d) / f"{label}.jsonl")]
                if label == "profiling":
                    argv.append("--kernel-profile")
                order = iter("ABBA")

                def fake_run(cmd, **kwargs):
                    if cmd[-1] == "hw":
                        return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                    log = LOG if next(order) == "A" else LOG.replace("50.4", "210").replace("73.1", "210")
                    if label == "short":
                        log = log.replace("96 tok", "24 tok")
                    return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

                with (patch.object(sys, "argv", argv), patch.object(subprocess, "run", fake_run),
                      patch.object(bench.control, "idle", return_value={"cpu": 3}),
                      patch.object(bench.control, "sample", return_value={"cpu": 98, "gpu": 3}),
                      patch("sys.stdout"), patch("sys.stderr")):
                    if label == "busy":
                        self.assertEqual(bench.main(), 1)
                    else:
                        with self.assertRaises(SystemExit if label == "profiling" else ValueError):
                            bench.main()

    def test_recovery_requires_both_phases_in_each_order(self):
        measured = '\n[runtime-measure] {"dropped":0}'
        sensors = {"cpu": 3, "gpu": 3}
        with tempfile.TemporaryDirectory() as tmp:
            for index, (prefill, decode, result) in enumerate([(48, 69.5, 0), (47.8, 90, 1), (70, 69.4, 1)]):
                args = ["bench", "--cli", __file__, "--candidate-cli", __file__, "--model", __file__,
                        "--gpu", "RTX 5070", "--require-recovery", "--measure", "--idle-timeout", "5",
                        "--workloads", "code", "--out", str(Path(tmp) / f"{index}.jsonl")]
                pair_order = iter(range(4))

                def fake_run(cmd, **kwargs):
                    if cmd[-1] == "hw":
                        return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
                    rates = [(50.4, 73.1), (70, 90), (prefill, decode), (50.4, 73.1)]
                    before, after = rates[next(pair_order)]
                    log = LOG.replace("50.4", str(before)).replace("73.1", str(after)) + measured
                    return subprocess.CompletedProcess(cmd, 0, b"same", log.encode())

                with (patch.object(sys, "argv", args), patch.object(subprocess, "run", fake_run),
                      patch.object(bench.control, "idle", return_value=sensors),
                      patch.object(bench.control, "sample", return_value=sensors),
                      patch("sys.stdout"), patch("sys.stderr")):
                    self.assertEqual(bench.main(), result)

    def test_lookup_checks_activation_and_answer(self):
        match = "[mtp-profile] block accepted=120/127\n"
        answer = bench.HEADER + "\n\n" + bench.EDIT_SOURCE

        def fake_run(cmd, env, **kwargs):
            if cmd[-1] == "hw":
                return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
            self.assertEqual(env["RAPTOR_MTP_PROFILE"], "1")
            enabled = env.get("RAPTOR_LOOKUP_BLOCK") == "128"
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
        oom = bench.parse_run("raptor: qwen4exp MTP head attached (model.gguf)\n"
                              "raptor: qwen4exp verify state not allocated (ERROR_OUT_OF_DEVICE_MEMORY)\n" + LOG)
        self.assertTrue(oom["mtp_attached"])
        self.assertEqual(oom["drafted"], 0)
        self.assertIn("ERROR_OUT_OF_DEVICE_MEMORY", oom["mtp_warnings"][0])
        for bad in (LOG.replace("Vulkan", "CPU"), LOG.split("prompt:")[0]):
            with self.assertRaises(ValueError):
                bench.parse_run(bad)

    def test_comparison_flags_greedy_difference(self):
        invocations = []

        def fake_run(cmd, env, **kwargs):
            invocations.append(cmd[-1])
            self.assertNotIn("RAPTOR_GPU", env)
            self.assertFalse(any(k.upper() in ("RAPTOR_MTP_FROM", "RAPTOR_DRAFT_MODEL") for k in env))
            self.assertFalse(any(k.upper() == "RAPTOR_TEST_INHERITED" for k in env))
            self.assertEqual(env["RAPTOR_QWEN4_GTT_EXPERTS_MB"], "10240")
            self.assertEqual(env["RAPTOR_MTP_DRAFTS"], "3")
            if cmd[-1] == "hw":
                return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
            off = env.get("RAPTOR_DISABLE_MTP") == "1"
            self.assertEqual(env.get("RAPTOR_PROMPT_LOOKUP") == "0", off)
            log = LOG if off else LOG + " | mtp: 46/51 (90%)"
            return subprocess.CompletedProcess(cmd, 0, b"different" if off else b"reply", log.encode())

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "test.jsonl"
            argv = ["bench", "--cli", __file__, "--model", __file__, "--out", str(out),
                    "--gpu", "RTX 5070", "--no-mtp", "--host-mib", "10240", "--drafts", "3"]
            with (patch.object(sys, "argv", argv),
                  patch.dict(bench.os.environ, {"RAPTOR_GPU": "0", "rApToR_TEST_INHERITED": "1",
                                                "RAPTOR_MTP_FROM": "/unapproved",
                                                "raptor_DRAFT_MODEL": "/unapproved-mixed"}),
                  patch.object(subprocess, "run", fake_run), patch("sys.stdout"), patch("sys.stderr")):
                self.assertEqual(bench.main(), 1)
            self.assertEqual(len(invocations), 5)
            self.assertEqual(invocations[0], "hw")
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(rows[0]["common"], {"RAPTOR_QWEN4_GTT_EXPERTS_MB": "10240", "RAPTOR_MTP_DRAFTS": "3"})
            self.assertEqual([r["variant"] for r in rows[1:]], list("ABBA"))

    def test_coop_control_and_mtp_guard(self):
        switches = []
        warning = ""
        drafts = " | mtp: 45/64 (70%)\n[mtp-profile] lookup_drafted=4 lookup_accepted=3 gpu=true drafted=64 accepted=45 "

        def fake_run(cmd, env, **kwargs):
            if cmd[-1] == "hw":
                return subprocess.CompletedProcess(cmd, 0, HW.encode(), b"")
            switches.append(env.get("RAPTOR_VK_COOP"))
            log = "raptor: qwen4exp MTP head attached (model.gguf)\n" + warning + LOG + drafts
            return subprocess.CompletedProcess(cmd, 0, b"reply", log.encode())

        with tempfile.TemporaryDirectory() as d:
            argv = ["bench", "--cli", __file__, "--model", __file__, "--gpu", "RTX 5070",
                    "--no-coop", "--require-mtp", "--out", str(Path(d) / "ok.jsonl")]
            with (patch.object(sys, "argv", argv), patch.dict(bench.os.environ, RAPTOR_VK_COOP="0"),
                  patch.object(subprocess, "run", fake_run), patch("sys.stdout")):
                self.assertEqual(bench.main(), 0)
                self.assertEqual(switches, [None, "0", "0", None])
                warning = "raptor: qwen4exp verify state not allocated (ERROR_OUT_OF_DEVICE_MEMORY)\n"
                argv[-1] = str(Path(d) / "warning.jsonl")
                with self.assertRaisesRegex(ValueError, "verifier"):
                    bench.main()
                warning = ""
                counts = {k: dict(proposed=0, accepted=0, emitted=0) for k in ("native", "lookup", "drive", "other")}
                counts["lookup"] = dict(proposed=64, accepted=45, emitted=45)
                drafts = " | drafts: 45/64 (70%)\n[draft-sources] " + json.dumps(counts)
                argv[-1] = str(Path(d) / "lookup.jsonl")
                with self.assertRaisesRegex(ValueError, "verifier"):
                    bench.main()
                counts["native"], counts["lookup"] = counts["lookup"], counts["native"]
                drafts = " | drafts: 45/64 (70%)\n[draft-sources] " + json.dumps(counts)
                with self.assertRaisesRegex(ValueError, "Accepted total"):
                    bench.parse_run(LOG + drafts.replace("45/64", "46/64"))
                argv[-1] = str(Path(d) / "native.jsonl")
                self.assertEqual(bench.main(), 0)
                warning, drafts = "", ""
                argv[-1] = str(Path(d) / "missing.jsonl")
                with self.assertRaisesRegex(ValueError, "verifier"):
                    bench.main()


if __name__ == "__main__":
    unittest.main()
