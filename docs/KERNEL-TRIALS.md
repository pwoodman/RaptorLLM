# Vulkan kernel trials

The release defaults stay in place. The experiments change neither GGUF formats nor expert selection, KV precision or draft weights. The optional CubeCL program has its own Cargo workspace and lockfile. Neither Windows executable links CubeCL.

## Calibration

Select these kernels explicitly with `--trials`. Default calibration skips them. The separate [two-row experiment](EXPERT-REPLAY.md) takes precedence at batch size two when both decoders are enabled and eligible. Benchmark them separately to isolate their effects.

Use a release CLI, an idle GPU and an isolated model directory. Set the model variables to the approved local files, with Qwen pointing to shard one alongside shard two. Use the installed GPU name and driver version. Each calibration directory must be new.

```powershell
$cli = "target/release/raptor-cli.exe"
python -B scripts/tune_runtime.py --cli $cli --model $muse --gpu $gpu --driver $driver --directory target/muse-tune --trials vk-verify-q4k vk-verify
python -B scripts/tune_runtime.py --cli $cli --model $qwen --gpu $gpu --driver $driver --directory target/qwen-tune --require-mtp --trials vk-rank vk-rank-depth-1
```

The objective defaults to generation speed. Use `--objective prefill` to prioritize prompt processing. Each new Vulkan trial starts with one ABBA block each for audit and code. Losing or tying any pair rules out that setting. Passing the screen triggers two additional blocks per workload. Only all three blocks together can qualify. The tuner checks the other phase for regression, compares output digests and token counts, and requires at least 3% average improvement with positive lower confidence bounds on the chosen phase. The result applies to the selected model, binary, GPU, driver and context.

Exit code 2 with a completed profile means no winner. Check the individual logs for failures. To apply an existing profile to a single CLI request, supply the same inputs and directory with `--run-prompt "your prompt"`. A profile with no winner uses the defaults. Recalibrate after changing hardware, model files, driver, executable or context. The desktop does not load these profiles automatically.

| Trial | Candidate environment | What changes |
| --- | --- | --- |
| `vk-verify-q4k` | `RAPTOR_VK_VERIFY=q4k` | A 16-byte aligned Q4_K projection decodes each weight block once for two through four activations. |
| `vk-verify` | `RAPTOR_VK_VERIFY=1` | Also specializes IQ3_S using its existing signed lookup grid. |
| `vk-rank` | `RAPTOR_VK_RANK_CACHE=1` | The expert cache ranks untouched slots in parallel by age and slot index. Duplicate misses share one fill. |
| `vk-rank-depth-1` | `RAPTOR_VK_RANK_CACHE=1`, `RAPTOR_MTP_DRAFTS=1` | Also requests one native draft in place of the default maximum of two. Compare placement and cache capacity when interpreting this setting. |
| `vk-dot` | `RAPTOR_VK_COOP=0` | Tests the existing integer dot path against the normal cooperative matrix selection. |
| `single-off` | `RAPTOR_VK_SINGLE=0` | Tests generic single-token dispatch. |

The dense verifier already reuses weights in the ordinary small-batch path. The new variants specialize the unpacking and accumulator count. Short verification batches can be rare when a prompt has little overlap with the answer. The cache trial preserves the same hits, evictions and bytes copied for a fixed request stream. It targets synchronization cost and can lose when there are few misses or many slots.

## Synthetic checks

Run one GPU process at a time with glslangValidator on PATH. The two ignored benchmarks below use generated inputs only.

```powershell
cargo test --locked --release -p raptor-vk --lib -- --test-threads=1
$env:RAPTOR_VK_RANK_CACHE = "1"
cargo test --locked --release -p raptor-vk --lib -- moe_expert_cache_matches_lru_model --test-threads=1
Remove-Item Env:RAPTOR_VK_RANK_CACHE
cargo test --locked --release -p raptor-vk --lib -- --ignored --nocapture --test-threads=1 vk_verify_reuse_bench vk_coop_prefill_bench
cargo run --locked --release --manifest-path experiments/cubecl/Cargo.toml --target-dir target/cubecl
```

The standalone CubeCL probe compares the engine Vulkan dispatcher with a direct packed Q4_K kernel at 1,024 by 1,024, batches 3 and 64. Each backend gets the same weights and activations in its own buffers. The synthetic positive normal half scales and integer activations give exact Q8 inputs. The probe checks the adapter name, warms each variant, compares every output bit and measures ten operations per submission including one readback. Widths are 64, 128 and 256. This is a first implementation with one output per thread. It does not exercise cross-runtime buffer sharing, the full range of GGUF scales or whole-model CubeCL inference.

## RX 9060 XT measurements on 28 December 2026

These measurements and executable hashes describe the archived kernel trial build. The combined release build requires its own measurements.

The test host used Windows, a Radeon RX 9060 XT with 15.92 GiB of reported VRAM, driver 32.0.32031.5009 and 64 GiB of RAM. The control CLI came from release commit `66b9c7b`. Both builds used the same application lockfile. The experiment uses CubeCL 0.11.4 with the SPIR-V backend. Its separate Windows GNU build retains the linker sections for type registration. With the default linker flags the first launch failed during compilation of the kernel.

### Synthetic Q4_K

Each row shows the two timings for each implementation in ABBA order, in microseconds per operation. Every output matched bit for bit on this fixture. The first width was especially variable. At the best tested CubeCL width of 128, the prototype took 1.80 times as long as Vulkan for batch 3 and 2.13 times as long for batch 64. The result only describes this implementation, fixture and hardware.

| Batch | Width | Vulkan A1 | CubeCL B1 | CubeCL B2 | Vulkan A2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 64 | 31.34 | 219.21 | 57.28 | 26.27 |
| 3 | 128 | 27.94 | 54.09 | 47.61 | 28.48 |
| 3 | 256 | 38.70 | 64.33 | 64.25 | 29.29 |
| 64 | 64 | 86.88 | 196.08 | 188.79 | 85.80 |
| 64 | 128 | 71.89 | 151.21 | 150.13 | 69.87 |
| 64 | 256 | 75.12 | 188.47 | 181.53 | 71.50 |

The separate 6,656-square Vulkan verification experiment favored the new Q4_K path at 2, 3 and 4 rows in both orders. IQ3_S did not win consistently. Those exploratory timings overlapped CPU compilation, so they served only to choose the Q4_K-only trial. The release suite compared partial workgroups, nonzero offsets, output guards and both weight formats. The cache comparison ran against a CPU model on repeated IDs and up to 128 slots.

### Reproducing the single-request comparison

Use the two CLI paths and validated model variables from the test environment. Each output path must be new. A failed doubling gate returns 1 even when all answers match.

```powershell
python -B scripts/gpu_bench.py --cli $control --candidate-cli $candidate --model $muse --trial vk-verify-q4k --gpu $gpu --driver $driver --workloads audit code --ctx 16384 --tokens 96 --measure --idle-timeout 360 --require-double --out target/muse.jsonl
python -B scripts/gpu_bench.py --cli $control --candidate-cli $candidate --model $qwen --trial vk-rank --require-mtp --gpu $gpu --driver $driver --workloads audit code --ctx 16384 --tokens 96 --measure --idle-timeout 360 --require-double --out target/qwen.jsonl
```

### Fresh generation

[Individual requests and digests](KERNEL-TRIALS-RX9060XT.csv) include control and candidate timings, placement and draft counts. A and B each ran twice in ABBA order for each workload. Values below are median tokens per second, excluding model load, with greedy sampling, thinking disabled, seed 42, a 16,384-token window and 96 generated tokens. These short comparisons can reject a candidate but cannot establish a sustained gain. Neither candidate met the doubling target.

| Model | Trial | Prompt tokens | A input | B input | A output | B output |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Muse | Q4_K verify, audit | 1,779 | 556.45 | 552.50 | 21.40 | 21.55 |
| Muse | Q4_K verify, code | 179 | 379.70 | 457.85 | 22.35 | 22.45 |
| Qwen | Parallel ranking, audit | 1,937 | 1,828.20 | 1,883.30 | 76.05 | 79.30 |
| Qwen | Parallel ranking, code | 47 | 247.20 | 252.50 | 84.10 | 86.15 |

All 16 generations matched the control within each workload for token IDs, text and stdout digests. Every request used Vulkan and Q4 KV with zero prompt-cache hits and zero dropped tokens. The idle checks flagged no contention. Muse kept all 52 layers on the GPU. Qwen used native MTP throughout, with 25 expert layers resident and 15 computed on the GPU from host-backed weights, zero on the CPU. Qwen had 28 slots per cached layer except for one audit candidate with 29. The audit draft counts changed across runs. The two builds each accepted 45 of 54 proposals on one audit request. The other requests used 68 proposals. Cache hits also varied on audit, while all four code requests recorded 8,448 hits and 4,032 misses.

The Q4_K verifier targets batches of two to four. It cannot explain the observed difference in processing a full 179-token prompt on its own. On the audit prompt, Muse input regressed and each model lost a generation comparison in one order. Leave the existing defaults in place.

| Artifact | SHA-256 |
| --- | --- |
| Control CLI | `f50fc486bf9bf1bf1dba73086967d7a1379c74f9e253ad4c3c5f6b7a4ab86bb3` |
| Candidate CLI | `0242f467ad8f0b7a0c76aeda11570423eaff524e61c9847c9b7b7c2d0c59ea86` |
| Candidate desktop | `bb0222785a55a094ddacbb869c4aa36354554e212ded3eb1d690b6732024749c` |
| Portable ZIP | `9e22f6b90b9427c6c361bc18bd4d341b487b21f2263b3b2504ee7dc5eea66c68` |

### Qwen calibration follow-up

An additional eight requests ran the runtime tuner with only `vk-rank-depth-1` selected. Both arms used the candidate executable. A used defaults, B enabled parallel ranking with a maximum of one native draft. Audit input fell from 1,976.05 to 1,933.85 tokens/s and output from 79.90 to 77.25. Code input fell from 244.30 to 230.75 and output from 85.05 to 73.35. This changed both the cache algorithm and the draft limit. Slot counts ranged from 27 to 29. All output digests matched within each workload. The tuner correctly stopped after the first block, returned 2 and saved no winner. No tuned settings were installed.
