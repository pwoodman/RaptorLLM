# RaptorLLM desktop GPU testing

For the in-process Blood build, see the [paired commands](BLOOD.md#compare-two-packaged-blood-builds), [migration experiments](DECODE-EXPERIMENTS.md) and [forced-token diagnostic](BLOOD-HARDWARE.md#diagnose-a-verification-mismatch). The Vulkan comparison requires the native Qwen4 prediction head.

For the Windows official runtime comparison, use `python scripts/official_runtime.py --verify RUNTIME_DIR` first. Add `--candidate-cli CANDIDATE_EXE --candidate-runtime RUNTIME_DIR` to the paired command. Only B receives the official runtime directory. The report records library digests and checks for Vulkan execution. Pass `--require-mtp` on Qwen, keep the same `--history` across runs, and use separate reports and capture directories per model. Inspect accelerator identity, CPU placement, cache hits and output hashes before interpreting any speed ratio. Use `--repeat-reason` for a new trial after changing placement or adapter code.

Add `--sample-resources` to both arms through the paired harness on Windows. It records per-process samples during startup and inference. CPU percentage uses the capacity of all logical processors. GPU percentage uses the busiest engine belonging to that process. The samples include host working set, private bytes and Windows dedicated and shared GPU counters. Missing counters are reported separately. Sampling can miss brief peaks. Do not infer allocation limits or peak decode activity from the averages.

For a matched desktop comparison, run `scripts/validate_windows.py` with `--native-window` for the default package and `--official-runtime RUNTIME_DIR` for the preview. Use a new output directory each time. Both modes record hardware, backend, first text, stop and retry, and per-process memory snapshots while the model is loaded and after unload. These snapshots measure residency at the sampling point, not peak allocation. Use `--switch` for replacement and reuse and `--batch-tokens 32 --clients 1 2` for synchronized requests.

### Comparing CPU and Vulkan synthetic logits

On the RX 9060 XT, the release Blood `cpu_synth` integration target with default Vulkan Q4 had 13 passes, 10 failures and 3 ignored tests. Nine comparisons exceeded their CPU logit tolerance and the canvas comparison failed. Repeating the same executable with `RAPTOR_KV_QUANT=q8` and separately with `RAPTOR_KV_QUANT=f16` produced 23 passes and 3 ignored tests each. The CPU-only CI job disables default features and cannot exercise these differences. Compare the same fixture at the original tolerance when evaluating KV precision. Keep the default failures visible. The precision trials change only the child process environment. No model weights, installed settings or production defaults change.

The [latest RX 9060 XT placement trials](RDNA4-PLACEMENT.md) cover automatic expert placement, CPU overflow, compact cache use, cooperative matrix changes and paired input and output measurements on both GGUFs.

See [single-request output speed on the RX 9060 XT](DECODE-RX9060XT.md) for the 256-row verification experiment, separate fresh-generation and file-edit results, and Q8 controls.

This suite measures native Vulkan inference on one GPU at a time. Run it on the Radeon RX 9000 series first, then on GeForce RTX 40 and 50 series cards. Each result describes a specific card, driver, model file and machine. A fit estimate or a GPU name in a test fixture cannot establish throughput.

For a matched comparison of raw completions, pass `--raw` to `scripts/gpu_bench.py`. The report and local history identify raw prompt runs separately from chat runs. Pass `--capture-dir` with a new local directory to retain each run's answer and runtime diagnostics. Keep captures outside Git.

The source-based `python -m ci.gpu_check --synthetic --gpu "<Vulkan index or name>" --vendor amd` helper builds and runs one exact Vulkan router test; use `--vendor nvidia` for NVIDIA. It requires a single passing test and checks the vendor, device type and index from the context that performed the dispatch. A name must match exactly one eligible device, and a numeric selector must match an index even when the CLI might interpret it as a model-name substring. Device ordinals can change between processes, so independently verify the physical device. This selected-device path is model-free and does not run the workspace or HIP suites; `--gpu` cannot be combined with `--model` or `--backend hip`. Without `--gpu` or `--vendor`, the broader legacy checks still use automatic device selection. Neither path proves desktop, real-model inference or full vendor compatibility. Run only where builds and GPU work are authorized. The nightly wrapper's idle check is not a safe NVIDIA gate when utilization or memory telemetry is unavailable.

## RDNA 4 retest on the Radeon RX 9060 XT, 26 December 2026

[Individual requests and answer digests](GPU-RX9060XT-RDNA4-20261226.csv) use the same GGUF snapshots, driver and 16,384-token window as the baseline below. Release CLI SHA-256 `c3060d561c3904c106c3ad60361816030468c35d183221d242219c98970b5963`. Each comparison used two runs per setting in ABBA order, 96 generated tokens per request and no prompt cache hits. Reported rates exclude loading. A test build ran in the background during the Qwen4 comparison and the first Qwen4 load took 85.65 seconds. Use these small samples to identify large changes. Startup and small decode differences need more measurements.

### Qwen4 verification under memory pressure

The loader budgets recurrent snapshots, history and verification outputs at the configured draft depth. It physically allocates the verifier before optional host-layer caches and caps the caches against the remaining driver budget. Native MTP also avoids an intervening prompt-lookup reservation for a different draft count.

| Host budget | VRAM / host layers | Slots per host layer | Drafts accepted per run | Audit prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 14,500 MiB | 3 / 37 | 128 | 45 of 64 | 1,166.0 | 63.8 |
| 10,240 MiB | 15 / 25 | 119 | 45 of 64 | 1,553.5 | 76.5 |

The four new audit runs agreed on the generated text. Both reduced-budget runs kept MTP attached without allocation warnings. On the baseline, both lost drafting. This tests one 1,937-token prompt, one card and one point in the context growth policy.

At 10,240 MiB, additional single runs configured for one, two and three drafts accepted 41/54, 45/64 and 49/68 drafts. All three produced the same answer as the paired runs without verifier warnings. The GPU cached 24 host layers at 120 slots, 25 at 119 slots and 24 at 117 slots respectively. One host layer remained uncached at depths one and three. Actual cache coverage can change with available VRAM.

### Final loader controls

An extra control with MTP and prompt lookup disabled exposed a load-time out-of-memory error. The revised loader defers optional caches for this case too. The final release CLI SHA-256 is `0a047764d637244b63ac5556af710549a6f5d1e3b0e24524bc488ba0fc4bf386`. The paired and depth measurements above and the paired Muse results below used the earlier retest binary. The three `control` rows in the CSV used the final binary, one audit request each at 10,240 MiB. The GPU kernels were unchanged.

| Control | Prefill tok/s | Decode tok/s | Accepted / drafted | Cached host layers |
| --- | ---: | ---: | ---: | ---: |
| plain, MTP and prompt lookup off | 1,531.8 | 60.0 | 0 / 0 | 24 / 25 |
| native, MTP enabled | 1,589.6 | 71.2 | 45 / 64 | 24 / 25 |
| dot, MTP enabled and cooperative matrices off | 725.8 | 72.3 | 45 / 64 | 25 / 25 |

All three completed without verifier warnings and produced the same 96-token answer as the paired runs. These single controls check functionality. Cache coverage and background CPU activity varied.

### Dense prompt processing

The new build selects narrower integer-dot tiles by default for Windows RX 9000 GPUs. On eligible hardware the six cooperative pipelines take over dense int8 batches of 32 tokens and above with 32-value activation scales. A and B below use the same executable. B sets `RAPTOR_VK_COOP=0`. Only that comparison isolates the cooperative path. The historical build used the wider tiles and different floating-point contraction rules.

| Muse Glimmer prompt | Previous build tok/s | B, integer dot tok/s | A, cooperative tok/s | A / B | A, prompt time | A, decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code, 179 tokens | 30.70 | 66.40 | 357.35 | 5.38× | 0.50 s | 23.5 |
| Audit, 1,779 tokens | 38.95 | 95.55 | 358.50 | 3.75× | 4.96 s | 23.0 |

For the audit request, median wall time including load and 96 output tokens fell from 32.28 s with cooperative matrices disabled to 20.49 s enabled. Decode stayed near 23 tok/s. For both Muse prompts and the Qwen4 audit, greedy output digests agree within the new paired runs and differ from the historical build. Matching text here establishes consistency on these inputs only. Tests on other dense models are limited to the weight formats and synthetic matrix shapes below.

### Numerical checks and cooperative matrix timing

Both single-token comparisons passed with row tiling active and the original bitwise assertions. Marking both matvec accumulators `precise` prevents inconsistent floating-point contraction. The release suites passed 51 Vulkan and 104 engine tests, with 17 and 35 ignored respectively. The separate benchmark below also passed. Four Python harness tests passed.

The cooperative kernels use four wave32 subgroups per 64 × 64 output tile and signed INT8 multiply-adds with INT32 accumulators. The shape tests cover partial tiles, nonzero offsets, guard values and split-K reductions. All 12 timed 4,096 × 4,096 cases below returned a maximum absolute difference of zero against the integer-dot implementation. Timings are microseconds per dispatch on this GPU.

| Weight format | Dot 179 | Coop 179 | Speedup | Dot 256 | Coop 256 | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ3_S | 2079.3 | 362.2 | 5.74× | 2262.6 | 542.2 | 4.17× |
| IQ3_XXS | 2222.7 | 356.0 | 6.24× | 2277.9 | 499.1 | 4.56× |
| Q4_K | 2319.9 | 413.1 | 5.62× | 2398.5 | 554.3 | 4.33× |
| Q5_K | 2183.2 | 442.9 | 4.93× | 2367.9 | 594.7 | 3.98× |
| IQ4_XS | 2193.9 | 365.6 | 6.00× | 2255.5 | 531.7 | 4.24× |
| Q8_0 | 2294.0 | 346.8 | 6.62× | 2385.8 | 477.3 | 5.00× |

## Baseline before the RDNA 4 fixes, 26 December 2026

[Individual results for all 24 measured requests](GPU-RX9060XT-20261226.csv) include output digests, prompt and generation rates in tokens per second, load time in milliseconds, elapsed time in seconds and Qwen4 expert placement. The two diagnostic requests and warm-up are excluded.

Windows 11 Pro build 26300, AMD driver 32.0.32031.5009, Ryzen 7 3800X, 63.92 GiB usable RAM and 15.92 GiB VRAM. Vulkan reported 15.06 GiB free before the comparisons. The GPU drove the desktop. Other processes were active, including a CPU-heavy background workload. This is a small desktop sample with two observations per setting. Differences of a few percent need more runs.

The local release build used the working tree based on `176fa0f` with existing RaptorLLM modifications. The CLI SHA-256 was `025a2a60a98b19094ad8c482f03711f596621c7e8be294d9066d669ab0708c0c`. The GGUF snapshots were Unsloth Qwen4-35B-A3B UD-Q3_K_XL (`3260a77d6f04ad2a5b227b1915b6a1d148140fad`, both shards) and Muse-Glimmer-1.5-30B UD-IQ3_XXS (`3fd47b689ebdc2e160b537717cae869a85e1811a`).

### Qwen4

Each row shows the median of two runs. Compare within each block. The first warm-up took 96.3 seconds to load and is excluded from these comparisons.

| Block | Input tokens | Setting | Prefill tok/s | Decode tok/s | CLI wall time in seconds |
| --- | ---: | --- | ---: | ---: | ---: |
| Code, host budget | 47 | Default 14,500 MiB | 50.35 | 73.15 | 22.53 |
| Code, host budget | 47 | 16,384 MiB | 48.60 | 71.55 | 24.78 |
| Audit, host budget | 1,937 | Default 14,500 MiB | 283.25 | 68.65 | 29.20 |
| Audit, host budget | 1,937 | 16,384 MiB | 282.45 | 68.15 | 30.15 |
| Code, speculation | 47 | Default MTP | 51.00 | 73.60 | 22.36 |
| Code, speculation | 47 | MTP and lookup disabled | 51.65 | 57.70 | 20.63 |
| Audit, reduced host budget | 1,937 | Default 14,500 MiB | 282.65 | 68.35 | 36.70 |
| Audit, reduced host budget | 1,937 | 10,240 MiB | 82.00 | 63.00 | 41.63 |

Increasing the host budget moved three more layers from VRAM to host backing. Both settings used 128 expert cache slots per host-backed layer and zero CPU expert layers. Raising the cap showed no benefit here.

MTP accepted 46 of 51 draft tokens in each coding run. It increased decode throughput by 27.6% over disabling speculation, with identical visible text. Median model load rose from 9.93 to 11.67 seconds. For a single 96-token reply the startup cost outweighed the generation saving. These measurements do not include a persistent-server comparison.

**The 10,240 MiB override reproduced the original allocation failure.** It put 15 expert layers fully in VRAM and 25 in host memory with 122 slots per layer. Both B runs lost drafting and produced the same answer as each other, diverging from both A runs in the methodology paragraph. A diagnostic repeat with `RAPTOR_MTP_PROFILE=1` confirmed that the MTP head attached, then allocation of verification state failed with `ERROR_OUT_OF_DEVICE_MEMORY`. Generation continued without speculative verification. The default retest accepted 44 of 54 drafts and recovered the original answer. The changed placement and loss of drafting confound this comparison. It does not isolate the cause of the text difference. The first A process in this block also had a slow 27.77 s load.

### Vulkan correctness

The release `raptor-vk` suite had 46 passing, 2 failing and 16 ignored tests. Both failures repeated with identical first mismatches when filtered to `matches_single_bitwise`.

| Test | First failing Q4_K case | Batched | Single token |
| --- | --- | ---: | ---: |
| `vk_matvec_batch_matches_single_bitwise` | 3 tokens, output 0 | âˆ’57.111862 | âˆ’57.111866 |
| `vk_row_tiled_matvec_matches_single_bitwise` | 2 tokens, output 6 | âˆ’293.6097 | âˆ’293.60965 |

The normal dispatch test passed with `RAPTOR_QMV_ROWS=0`. The [dedicated kernel test](../crates/raptor-vk/src/tests.rs#L556) forces row tiling on explicitly. Disabling automatic dispatch only bypasses the affected kernel. The original bitwise assertions are unchanged in the retest.

In a separate code comparison the default generated 69.0 and 73.7 tok/s and the bypass generated 72.7 and 74.6 tok/s. All four answers matched. Prefill varied from 27.0 to 51.9 tok/s, so this sample cannot establish a performance advantage for either path. These runs used the previous runtime defaults.

### Muse Glimmer

| Workload | Input tokens | Prefill tok/s | Decode tok/s | CLI wall time in seconds |
| --- | ---: | ---: | ---: | ---: |
| Code | 179 | 30.70 | 23.40 | 21.70 |
| Audit | 1,779 | 38.95 | 23.00 | 59.16 |

Audit prefill took about 46 seconds in each run, compared with about four seconds for generation. This made dense prefill the first target for profiling. The two models use different chat templates, quantizations and architectures.

### TurboQuant-MSE cache checks

For the same two model files, the release CLI's `assess --ctx 16384 --vram 15 --json` reported the following KV budgets in MiB. All six plans kept the requested 16,384 tokens. These are planner estimates. Actual device usage also includes model weights and scratch buffers.

| Model | Q8 | TQ3 | TQ3V2 |
| --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | 205.16 | 103.59 | 93.44 |
| Muse Glimmer 1.5 30B | 475.31 | 211.25 | 184.84 |

Qwen4's plan also includes indexer storage that does not shrink with the packed K/V rows. TQ3 and HK4V2 have the same footprint and different codebooks.

On the RX 9060 XT, `kv-probe` on Qwen4 gave the same top token for all three layouts at each prefix. The table shows KL divergence from Q8 to each compressed next-token distribution in nats. The larger TQ3V2 shift at 368 tokens illustrates why top-token matches alone cannot establish quality. This short probe does not measure long-context retrieval.

| Prefix length | TQ3 | TQ3V2 |
| ---: | ---: | ---: |
| 184 | 0.006695 | 0.010348 |
| 368 | 0.023103 | 0.138272 |
| 552 | 0.003223 | 0.005184 |
| 736 | 0.003493 | 0.009946 |

To reproduce the inputs, use the first 3,100 characters of this build's UTF-8 README with LF line endings. Set `$qwen` to the first Qwen4 shard and run these commands from the checkout in a fresh PowerShell window.

```powershell
$text = [IO.File]::ReadAllText("$PWD/README.md").Replace("`r`n", "`n")
[IO.File]::WriteAllText("$PWD/target/tq-probe.txt", $text.Substring(0, 3100))
foreach ($mode in 'q8', 'tq3', 'tq3v2') {
    $env:RAPTOR_KV_QUANT = $mode
    target/release/raptor-cli.exe assess $qwen --ctx 16384 --vram 15 --json
    target/release/raptor-cli.exe kv-probe --model $qwen --max-ctx 1024 --prompt-file target/tq-probe.txt --out "target/tq-$mode.bin"
}
Remove-Item Env:RAPTOR_KV_QUANT
```

### Memory bandwidth

The CLI hardware test used 256 MiB transfers and reported the best of five. Host to VRAM achieved 23.0 GB/s on the main queue and 23.6 GB/s on the copy queue. VRAM to host reached 22.1 GB/s and VRAM to VRAM reached 129.9 GB/s. The narrow prefill copy measured 13.7 GB/s. These are copy microbenchmarks.

### Coverage limits

No RTX 40 or 50 series device was available. The CLI reported no match for either selector. As a separate planner check, `assess --ctx 16384 --vram N --json` kept the requested window on both GGUFs at 8, 12, 16, 24 and 32 GiB of simulated free VRAM. Muse estimated 19 and 3 host layers at 8 and 12 GiB respectively, then zero at 16 GiB and above. Qwen4 reported `fits_experts_streamed` throughout. That classification is architecture-based in the [fit estimator](../crates/raptor-engine/src/fit.rs). Only the execution logs establish actual expert placement.

## Reproduce the kernel checks

Build with a recent glslangValidator or glslc that supports `GL_KHR_cooperative_matrix`. The build warns and keeps ordinary integer dot products if the extension probe fails. Use a fresh shell with the default 32-value activation scales.

```powershell
$env:RAPTOR_GPU = 'RX 9060 XT'
cargo test --locked --release -p raptor-vk --lib -- --test-threads=1
cargo test --locked --release -p raptor-vk --lib vk_coop_prefill_bench -- --ignored --nocapture --test-threads=1
cargo test --locked --release -p raptor-engine --lib expert_slots_respect_live_budget_after_verification
```

The ordinary suite runs the two `matches_single_bitwise` checks. Its cooperative comparison runs when the kernels are available. The explicit benchmark requires a cooperative pipeline. Check for all six formats in the output. Each kernel gets a correctness run followed by two timed groups of five dispatches per variant in ABBA order. Times include activation quantization, command recording, submission and synchronization. The weights and activations are already on the device.

## Reproduce a comparison

Use Python 3.10 or newer and the release CLI. In PowerShell, start in the repository root. Set `$qwen` to the first local Qwen4 shard and `$muse` to the local Muse GGUF. Both must be complete downloads. The commands use the Vulkan backend on Windows.

```powershell
cargo build --release --locked -p raptor-app --bin raptor-cli
python scripts/test_gpu_bench.py
$gpu = 'RX 9060 XT'
$run = "target/gpu-qa/$(Get-Date -Format yyyyMMdd-HHmmss)"
target/release/raptor-cli.exe hw --gpu $gpu --measure
python scripts/gpu_bench.py --gpu $gpu --model $qwen --out "$run/gtt.jsonl" --gtt 16384 --workloads code audit
python scripts/gpu_bench.py --gpu $gpu --model $qwen --out "$run/mtp.jsonl" --no-mtp --workloads code
python scripts/gpu_bench.py --gpu $gpu --model $muse --out "$run/muse.jsonl" --no-coop --workloads code audit
python scripts/gpu_bench.py --gpu $gpu --model $qwen --out "$run/less-host.jsonl" --gtt 10240 --require-mtp --workloads audit
python scripts/gpu_bench.py --gpu $gpu --model $qwen --out "$run/lookup-control.jsonl" --host-mib 10240 --no-mtp --workloads audit
python scripts/gpu_bench.py --gpu $gpu --model $qwen --out "$run/coop-control.jsonl" --host-mib 10240 --no-coop --require-mtp --workloads audit
foreach ($n in 1, 2, 3) {
    python scripts/gpu_bench.py --gpu $gpu --model $qwen --out "$run/depth-$n.jsonl" --host-mib 10240 --drafts $n --require-mtp --workloads audit
}
python scripts/gpu_bench.py --gpu $gpu --model $qwen --out "$run/row-tiles.jsonl" --no-row-tiles --workloads code
```

For another machine, choose its actual GPU name from `raptor-cli hw`. Use the same GGUF revisions. Check free memory before applying explicit host budgets. Start with the baseline alone on smaller machines by omitting both `--gtt` and `--no-mtp`. For a kernel correctness check in a fresh PowerShell session, set `$env:RAPTOR_GPU` to the selected GPU and run `cargo test --locked --release -p raptor-vk --lib -- --test-threads=1`.

## Reading the results

* The benchmark starts a fresh CLI process for each request. It clears inherited `RAPTOR_*` settings only in the child process. The existing server stays untouched. Avoid concurrent inference and record other desktop activity.
* Both variants use engine defaults plus any shared settings from `--host-mib` and `--drafts`. B applies the requested `--gtt` budget in MiB, disables MTP and prompt lookup, disables row tiling, or disables cooperative matrices. The order is A, B, B, A per workload. Without a variant it runs A twice. Use `--blocks 3` or more for tuning decisions and run a warm-up separately to populate the driver cache. The reduced-budget check uses `--require-mtp` to reject a missing Qwen4 head, allocation warnings or zero drafted tokens.
* The code prompt requests a Rust queue tutorial. The audit prompt contains 100 generated production records. Chat templates can change prompt counts across models. The default window is 16,384 tokens. Generation uses temperature zero, seed 42, thinking off and a 96-token cap.
* JSONL contains a hardware and build header followed by individual measurements. Load time comes from the engine. Prefill and decode rates exclude load. Wall time includes startup, generation and process shutdown. A fresh process can still benefit from OS file and shader caches.
* A nonzero exit indicates a failed check or a run error. Compare token counts and SHA-256 of the visible CLI answer before interpreting speed. Matching text on these prompts does not establish general model accuracy, identical logits or sampled distribution equivalence.
* Expert layer locations describe the backing storage for routed weights. Host-backed layers can use a VRAM cache and GPU computation. The placement log excludes other allocations such as dense weights, scratch and KV buffers.

See [plain decoding diagnostics](DECODE-STUDY.md) to compare solo and concurrent generation with drafting disabled.
