# Drive cost experiments

This report records the earlier control and fixed-depth trials. For current
defaults and rollback settings, see [automatic drafting and expert caches](CONFIGURATION.md#automatic-drafting-and-expert-caches).

The control is the tested [inference-tuning source](INFERENCE-TUNING.md), including both local patches on top of `a433dd8`. Its CLI SHA-256 is `3ecda47bfed7233717d46e15fcf90e1b1bfaa14c67a398ede4b2c7d2a976d674`. Normal requests retain the existing source priority, Drive settings and chain heuristic.

## Reproduction

Follow [desktop GPU testing](GPU-TESTING.md) and use an isolated model folder. Check the extracted package and run both arms with the same control binary before comparing builds. Start each named trial with the same candidate CLI in both arms and use fresh output names. This example runs the fixed depth comparisons.

```powershell
@'
from pathlib import Path
import subprocess, sys
from scripts.validate_windows import library
cli = Path("target/portable/raptor-cli.exe")
with library("Qwen") as (model, env):
    for k in (1, 2, 3):
        subprocess.run([sys.executable, "-B", "scripts/gpu_bench.py",
            "--cli", cli, "--candidate-cli", cli, "--model", model,
            "--gpu", "9060 XT", "--driver", "32.0.32031.5009",
            "--ctx", "16384", "--tokens", "96", "--workloads", "audit", "code",
            "--idle-timeout", "600", "--require-mtp", "--cache-ceiling", "24",
            "--trial", f"fixed-{k}", "--out", f"target/replay-{k}.jsonl"],
            env=env, check=True)
'@ | python -B -
```

- `--measure` adds CLI timings, build features, loaded Drive compatibility and rule digests when available, memory reservations and output hashes. The token hash covers consecutive little-endian u32 IDs. Queue time is zero for CLI requests. Time to first token starts before generation, after loading and prompt formatting.
- `--step-trace` enables capture for both arms. `--trial step-trace` enables it only for B. The stream is capped at 4,096 entries per request and excluded from desktop history. The harness rejects truncated and interleaved traces and inconsistent totals.
- The fixed trials reserve three drafts for both arms. A uses the existing chain heuristic. B applies `RAPTOR_FIXED_DEPTH` within the existing eligibility, rollback, context and output limits. `RAPTOR_CACHE_CEILING` can only lower the Qwen cache ceiling. Check actual placement. When a verification group outgrows the cache the GPU can read host-resident experts directly. Fill counters exclude those reads.
- For Muse use `library("Muse")`, remove the native and cache options and use `--trial ranked-lookup`. B sets `RAPTOR_RANKED_LOOKUP=1` for ordinary eligible greedy lookup. The request-local index uses 32,768 offsets and 8,192 bucket heads, about 320 KiB on x64. It examines up to 64 predecessors, compares actual token suffixes of length 3 through 32, then ranks continuations by support, match length and recency. The entire prefix must have occurred together. The existing verification cap applies, up to eight positions. The index is discarded on context shifts and on leaving solo decode.
- Unset the experimental variables and reload to restore normal behavior. These trials are excluded from automatic tuning.

## Counting conventions

The first token comes from prefill. Credit the following target emissions to the preceding step as a plain target, correction or bonus. Accepted EOG can increase acceptance without committing a token. An interrupted prefix does not reject its tail. Position denominators count through the first mismatch. Overall acceptance retains every proposal in the denominator.

Use `step_ms` for wall cost through state repair. The next outer-loop sampling operation is separate. Native prediction includes synchronization. Lookup includes selection overhead. Expert phase totals are layer differences at request start, end of prefill and end of generation. Prompt-tail warmup is included in prefill. Never add cache transfers to step time.

The Python replay computes smoothed conditional acceptance from earlier steps of the same request. It backs off from 2,048-token bands to the same client count across bands. It estimates progress from survival products, requires 32 observations per cost and position and logs a shorter alternative only above a 5% advantage. Missing costs remain unknown. Replay has no live control, exploration or cross-request learning. Confidence is empirical history. The GPU does not return a calibrated logit margin.

## RX 9060 XT results, 27 December 2026

**Keep existing defaults.** This is the initial instrumentation and fixed-cap comparison. No pack or assistant was enabled by the experiment. A single ABBA block per comparison gives two observations per arm, insufficient for promotion or confidence bounds. Both runs with `--require-double` returned 1 because every pair missed the twofold goal for both phases. No deployment or installation was performed.

Windows Vulkan, RX 9060 XT 15.92 GiB, driver 32.0.32031.5009, Ryzen 7 3800X, Q4 KV, 16,384-token capacity, greedy sampling, seed 42. The target snapshots were checked by name and byte length in isolated libraries. A/A used the frozen CLI for both arms. CPU contention invalidated the first Muse audit block. The repeat passed. Average paired A/A input changes ranged from -4.27% to +11.43%, while absolute output changes stayed below 0.03%. The device clock and temperature were unavailable.

### Fresh default requests

These are medians in tokens/s with startup excluded. Both arms requested aggregate measurements. Step capture was off. The outputs contained 96 tokens each, with no cached or dropped input. All stdout digests and token counts matched. The old CLI did not export token-ID digests. Comparisons between instrumented candidate arms also checked token and text hashes.

| Target | Workload | Input tokens | Reference input | Candidate input | Reference output | Candidate output |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Muse | Audit | 1,779 | 551.70 | 552.20 | 23.70 | 23.65 |
| Muse | Code | 179 | 433.65 | 432.30 | 23.55 | 23.60 |
| Qwen | Audit | 1,937 | 2,115.25 | 2,114.90 | 83.05 | 83.00 |
| Qwen | Code | 47 | 258.95 | 259.35 | 85.50 | 85.35 |

Muse retained 52 GPU layers. Qwen retained 25 resident and 15 host-backed expert layers with 32 slots and zero CPU expert layers. Qwen used its native prediction head throughout. The separate trace-on comparison changed paired output by -0.42% and -0.21% on Muse audit and code, and +0.30% and -0.06% on Qwen. Paired input changes were +2.33%, -9.31%, -0.34% and -0.90% respectively. These observations cannot establish negligible overhead. Qwen code recorded zero prefill cache fills and 6,209,142,784 decode fill bytes per request. This covers cache copies only.

### Qwen fixed depth

Every depth trial reserved three drafts with 201,859,088 verifier bytes, 24 resident expert layers and 16 host-backed layers, zero CPU expert layers. All runs in each band had the same actual slot count and cached layer IDs. The original two-draft default reserves 135,002,128 verifier bytes and has different placement. Comparison A below is the existing adaptive chain heuristic using the **three-draft reservation**. Each fixed B had its own A. Both arms used tracing.

| Slots | Fixed depth | Audit A | Audit B | Code A | Code B | Audit accepted / proposed | Code accepted / proposed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 1 | 66.25 | 76.25 | 56.15 | 74.00 | 43 / 51 | 44 / 50 |
| 24 | 2 | 66.40 | 80.70 | 56.25 | 77.45 | 58 / 72 | 59 / 70 |
| 24 | 3 | 66.15 | 49.90 | 57.45 | 56.95 | 62 / 98 | 66 / 84 |
| 32 | 1 | 84.85 | 80.15 | 83.15 | 76.95 | 43 / 51 | 44 / 50 |
| 32 | 2 | 85.25 | 84.45 | 83.05 | 88.25 | 58 / 72 | 59 / 70 |
| 32 | 3 | 84.85 | 75.60 | 79.45 | 80.40 | 62 / 98 | 66 / 84 |

Fixed depth two was fastest among the fixed arms in both bands. At 32 slots the heuristic edged it on audit. On the same audit, adding the third position raised per-request serial prediction time from 153.2 to 206.7 ms, verification from 957.8 to 1,047.4 ms and restore from 7.8 to 14.2 ms. Of 32 third positions proposed per request, 20 were compared and 13 accepted. That position alone cost about 2.04 ms per prediction, including GPU synchronization. Mean complete step cost per committed token after prefill rose from 11.96 to 13.37 ms. On code the corresponding increase was 11.45 to 12.56 ms. The different anchor counts across depths preclude treating the change in accepted drafts as a direct gain in output.

The 24-slot result illustrates a hazard in interpreting cache traffic. Four verification rows at eight experts per row exceed 24 slots. The GPU can bypass that cache and read host weights directly. At fixed depth three, code fill bytes dropped to 218,103,808 from 7,483,686,912 with 32 slots, even as output slowed to 56.95 from 80.40 tokens/s. This is insufficient evidence for using fill bytes alone to select depth.

### Muse ranked lookup

| Workload | Output tokens | Current output/s | Ranked output/s | Current accepted / proposed | Ranked accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Audit | 96 | 23.70 | 23.70 | 3 / 6 | 3 / 6 |
| Code | 96 | 23.55 | 23.50 | 0 / 3 | 0 / 3 |
| Website | 640 | 24.10 | 24.10 | 27 / 82 | 27 / 82 |
| Exact edit | 432 | 87.00 | 70.35 | 364 / 385 | 339 / 404 |

Both arms had tracing enabled. The website and edit runs used a 640-token cap. The website response hit that cap, while every edit finished and matched the exact expected file. The ranked approach regressed by 19.14% on edits in the paired comparison, losing in both run orders. It verified 68 groups instead of 59 and emitted fewer accepted proposals. Keep recency-based lookup enabled. These are exposed regression workloads. No calibration or held-out qualification was performed.

### Limits and handoff

The replay evaluates observed widths and stays with the observed source if data are sparse. This milestone does not implement active depth switching, calibrated model confidence, a traffic-aware controller, per-slot tracing, per-layer unique route counts, separate readback and replay durations, peak allocation tracking or neural assistants. It preserves the verifier, sampling, rollback and batching implementations. The single-wave desktop results cannot establish tail latency or fairness under sustained load. Rollback for these experiments consisted of running without overrides and checking agreement with the frozen build. No installed release needed restoration.

The evidence archive contains the reference input patch, inference-tuning patch, task-only patch, source manifest, raw benchmark JSONL, aggregate CSV and sanitized desktop check summary. Apply the patches in that order on the stated Git base. The plan was a separate local input. The CSV groups two observations per arm. Its position tuples give accepted, compared, proposed and mean serial milliseconds. Missing measurements are blank. Discard the entire first Muse audit A/A block flagged for contention and use the repeat.

### Desktop and quality

The portable ZIP matched the release binaries. Hardware, embedded pages, health, status and history passed. The model validator passed 40/40 on Muse and 39/40 on Qwen. Qwen failed the strict single-number code task with the exact same response hash as the previous build. The required output was just `30`. This failure blocks promotion. Prefix hits on the Qwen 15,922-token prompt were 0, 15,917, 14,336 and 0 for fresh, repeat, suffix and early edits. The suffix took 1.266 s. Both targets passed client markers, streaming, recovery after disconnect and unload. Sustained aggregate output for 1/2/4/8 clients was 22.60/38.71/59.99/79.60 on Muse and 48.59/62.67/64.87/63.83 on Qwen. These were single waves with queue and prefill time included.

Release suites passed 124 engine tests, 57 Vulkan tests and 104 selected server tests. The frontend passed 35 tests and the Python suites passed 44. Ignored tests and the full workspace CI matrix are outside these counts. No neural weights, held-out answers or new rule training were used.

| Artifact | SHA-256 |
| --- | --- |
| Candidate CLI | `ab062f28cd75aac240f3f37abda11ad3f6b795650f42170ecf47a284d7f52bce` |
| Candidate desktop | `4e65a62be58fde13737185797e40759c22722bb33619a7bd9d92794cd90c1993` |
| Portable ZIP | `d7248838ddde1bca959b7d31c5f733fcff372e2a48ac0c1949831f1184b839fd` |
