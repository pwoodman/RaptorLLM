# RX 9000 placement and inference trials

## Findings

**The 2× acceptance check failed for both models.** Only Qwen's tutorial passed the input threshold in both run orders. No workload passed the fresh output threshold. I kept the measured input improvements and removed the prototype that slowed Muse decode.

| Model | Workload | Prompt tokens | A input | B input | Input ratio | A output | B output | Output ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse | Audit | 1779 | 357.30 | 584.45 | 1.64x | 23.20 | 23.15 | 1.00x |
| Muse | Tutorial | 179 | 354.50 | 551.90 | 1.56x | 23.15 | 23.10 | 1.00x |
| Qwen | Audit | 1937 | 1,319.00 | 1,919.40 | 1.46x | 69.15 | 74.85 | 1.08x |
| Qwen | Tutorial | 47 | 83.95 | 240.70 | 2.87x | 74.85 | 77.95 | 1.04x |

Rates are median tokens per second over two measurements per build in A–B–B–A order. A is the release executable saved before this round. B is the rebuilt CLI with the new shader and automatic placement. All 16 runs used one request per process, temperature zero, thinking off, seed 42, 96 generated tokens, zero prompt-cache hits and identical generated text within each comparison. Qwen used its own native prediction head in all eight runs. Loading time is excluded. These are small samples and some CPU builds ran during this investigation. The comparison is specific to these workloads. A speedup in either phase alone cannot pass the check.

The [raw results and executable hashes](RDNA4-PLACEMENT-20261226.csv) include the paired runs first, followed by exploratory runs. Model codes are `m` for Muse and `q` for Qwen. Option names in exploratory rows omit their `RAPTOR_` prefix. The intermediate CLI tested CPU-side recycling. The current source in this workspace excludes that experiment. Earlier high-overlap [file editing results](DECODE-RX9060XT.md) are separate from fresh generation.

These are single-request measurements on one Windows RX 9060 XT (16 GB) and a Ryzen 7 3800X with 64 GiB of RAM. An RX 9070 or 9070 XT needs its own run. The two GGUFs are Muse-Glimmer-1.5-30B UD-IQ3_XXS and Qwen4-35B-A3B UD-Q3_K_XL (both shards, native prediction head). The model revisions are in [GPU testing](GPU-TESTING.md). Both binaries used the same model files, routing fan-out, cache formats and sampling settings. No draft model or persistent prediction store was added.

## What runs where

- First reserve the model's fixed tensors, scratch space, verification state, context and existing memory margin. The Vulkan dense loader checks the GGUF tensor shapes and supported CPU kernels. A supported dense model that spills can time its own feed-forward weights on the CPU and measure host-to-device copies. It compares the estimated cost of splitting feed-forward neurons between CPU and GPU with the cost of reading host weights, including a synchronization penalty. Muse fit on this machine, so it skipped CPU assistance.
- In the updated discrete RX 90 / gfx12 Qwen4 path the planner uses each layer's actual combined gate, up and down expert bytes. If all fit, the plan has zero CPU or host expert layers. Otherwise the planner promotes the smaller eligible expert layers to VRAM first. It budgets space for six routing steps on the remaining layers, bounded by the minimum slot count and the existing cap. Six is a tuning heuristic from this sweep. The planner recalculates as the context budget changes. Actual cache allocation remains subject to the live driver budget. A host layer uses GPU computation with RAM backing. A CPU layer executes routed experts on the CPU.
- Explicit VRAM and host-memory budgets take precedence. Set `RAPTOR_QWEN4_AUTO_PLACE=0` before loading to compare the previous placement. Set `RAPTOR_VK_COOP_GROUP=0` to bypass only the grouped cooperative kernel. `RAPTOR_VK_COOP=0` bypasses all cooperative kernels. A manual budget is unnecessary for the new default. Other architectures keep their existing loaders.
- SSD storage backs the model files. Adding a per-token SSD read to a path already bottlenecked by device memory or PCIe is unlikely to help. This is an engineering inference. The trials did not change SSD caching or use repeated prompt prefixes.
- The [earlier KV study](KV-COMPARISON.md) is the reason to keep the compact Q4 KV setting on the generic Vulkan path. Its packed K/V pair uses 40 bytes per 32 elements. The Qwen4 custom executor manages its own attention and recurrent state. An expert cache stores original weight slices and is separate from KV. Prior Q4 tests reported relative perplexity changes of −0.35% to +0.74% across four model and workload pairs against Q8. Those were earlier measurements. This round tested answer identity on two workloads and arithmetic parity on synthetic matrices. It did not repeat the full perplexity study. This change creates no extra persistent cache.

### Architecture checks on the installed GGUFs

| Header field | Muse | Qwen |
| --- | ---: | ---: |
| Blocks in file | 52 | 41 including the prediction head |
| Embedding width | 6,656 | 2,048 |
| Feed-forward width | 19,968 | 512 per routed expert |
| Active / total routed experts | — | 8 / 256 |

The planner only handles layouts for which the engine has execution code. It cannot swap arbitrary attention, state-space and expert tensors between processors. The registered [Muse architecture](../crates/raptor-engine/src/arch.rs) lacks HIP execution. The [Qwen4 HIP path](../crates/raptor-engine/src/qwen4_hip.rs) requires a context no larger than the indexer's top-k, which is 2,048 here. The comparisons kept a fixed window of 16,384 tokens on Vulkan. The tutorial uses a short input asking about a Rust queue. The audit supplies 100 generated production records.

### What happened to memory on the Qwen audit

| Routed weights | Baseline | Automatic placement |
| --- | ---: | ---: |
| Whole layers in VRAM | 3 | 25 |
| Resident expert weights | 1,092 MiB | 9,152 MiB |
| Host-backed expert weights | 14,300 MiB | 6,240 MiB |
| Cache slots per host layer | 128 | 30–31 |
| Estimated cached expert payload | 7,150 MiB | 731–756 MiB |
| Estimated resident plus cached payload | 8,242 MiB | 9,883–9,908 MiB |

The expert cache shrank by about 90%. The total GPU payload for experts **increased** by about 1.6 GiB, while the host-backed payload dropped by 7.87 GiB. The [cache allocator](../crates/raptor-engine/src/expert_cache.rs) reserves one original slice per slot. These estimates multiply the reported host MiB by slots / 256 because every host layer had a cache. They exclude metadata, padding, staging, KV, scratch and the separate prediction head. They are not total process memory.

## Experiments that influenced the design

The first profiling runs serialized GPU dispatches to locate costs. The timed comparisons exclude profiling. On the Muse audit IQ3_S, Q4_K and IQ2_S accounted for 38.3%, 37.0% and 8.7% of profiled GPU prompt time. The revised cooperative shader processes two adjacent blocks per barrier, splits each shared row into contiguous 16-byte halves and handles both IQ2_S scales. It retains the device's accumulator mapping. A register-only layout was slower, a nine-word shared stride failed the numerical test, and a lane mapping shortcut produced a small mismatch. I discarded all three. On 6656-square synthetic matrices at batch 256, representative IQ3_S timings fell from 1,067 to 655 microseconds and Q4_K from 1,580 to 758. These are kernel timings. The Qwen audit's serialized dispatch profile put 352.9 ms into the three original grouped expert kernels, versus 188.7 ms in the three new grouped variants with the new placement. Both profiles used the same 120 dispatches. Placement also changed, so the profile cannot isolate a kernel-only improvement.

The first placement sweep on the Qwen audit yielded 78.1 output tokens/s at a 7,168 MiB host budget, with 23 layers resident and 51 cache slots per host layer. At 6,144 MiB, 26 layers were resident but there were zero slots and output fell to 54.1. Reducing the prefill chunk to 512 at 7,168 MiB cut input throughput to 658.6 and changed the output digest. Three chained drafts yielded 72.7 output tokens/s at 7,168 MiB compared with 77.8 for one. Bypassing staging reached 81.8 on output and 1,249.1 on input, versus 78.1 and 1,602.2 with staging. These exploratory runs were single observations and some overlapped CPU builds.

With the original CLI, the Qwen tutorial held 27 layers resident and disabled the cache in three comparable overflow configurations. The measurements below include transfers and synchronization. All three produced the same answer. CPU execution did not win on this host.

| Remaining 13 layers | Input tok/s | Output tok/s |
| --- | ---: | ---: |
| 13 GPU from RAM | 244.8 | 55.7 |
| 11 GPU from RAM, 2 CPU | 216.4 | 52.6 |
| 13 CPU | 125.8 | 44.6 |

The separate experimental CPU proposal table recycled previous token successors, including target predictions on rejected verification rows. On Muse's audit it accepted 5/46 at depth one and 7/108 at depth three. It yielded 22.0 and 20.7 output tokens/s against 22.8 without recycling. On the tutorial it accepted 4/64 at depth two. The prototype was removed. A run overlapping another GPU job and two out-of-memory loads were discarded and rerun.

### Calibration on the rebuilt CLI

The tuner skipped CPU testing for Muse after detecting no spill. For Qwen it tested the tutorial twice per policy, reversing order on the second pass. All eight outputs matched the original digest. These medians are from a separate calibration run.

| Policy | Resident / GPU from RAM / CPU | Slots per host layer | Input tok/s | Output tok/s |
| --- | --- | ---: | ---: | ---: |
| Automatic | 25 / 15 / 0 | 32 | 234.05 | 76.45 |
| GPU reads without expert cache | 27 / 13 / 0 | 0 | 260.00 | 57.30 |
| CPU executes overflow | 27 / 0 / 13 | 0 | 129.35 | 46.80 |
| Larger expert cache | 23 / 17 / 0 | 55 | 214.10 | 82.15 |

The larger cache used `RAPTOR_QWEN4_GTT_EXPERTS_MB=7072` on this machine. It improved generation by 7.5% over the automatic plan while reducing prompt throughput by 8.5%. The tool kept the automatic plan. The 7,072 MiB setting is specific to this memory budget.

### High-overlap edit control

For one extra run per model and build, the request added a specified docstring to an existing Python file. A used the original release defaults. B used the rebuilt defaults plus `RAPTOR_LOOKUP_BLOCK=256`. Both sides had zero cached prompt tokens and a 640-token limit. The output was the expected complete file in all four runs.

| Model | A input | B input | Input ratio | A output | B output | Output ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse | 366.2 | 602.6 | 1.65x | 89.4 | 272.8 | 3.05x |
| Qwen | 423.6 | 659.8 | 1.56x | 97.1 | 370.9 | 3.82x |

Wide verification copied 398 of 440 Muse tokens and 430 of 465 Qwen tokens from this request after target verification. The extra buffer reduced Qwen's resident layer count to 24. Keep this switch off for fresh generation. These one-off controls combine several changes and cannot isolate the contribution of each.

## Why the output target is difficult

The [measured Muse tensor span](DECODE-RX9060XT.md) is 12.355 GB per full traversal. At [AMD's 320 GB/s peak](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9060xt.html?specs=1), reading those weights once per generated token gives an optimistic 25.9 tokens/s before KV traffic and other overhead. Doubling a 23-token/s baseline requires about 568 GB/s under that assumption, or enough verified tokens per traversal to amortize the reads. Qwen has a native prediction head, but verification still runs the routed experts. Wider groups increase the number of distinct experts needed. A promising next experiment is a small tree of target-generated candidates sharing attention history, with exact branch selection and rollback. Its speed remains unproven on these models.

## Research cross-check

- [AMD GPUOpen on RDNA 4 matrix cores](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/) describes the wave-level data layout change. The implementation here uses Vulkan cooperative matrices and the driver-provided component mapping. [An upstream llama.cpp issue](https://github.com/ggml-org/llama.cpp/issues/29892) reports an RX 9070 XT prompt regression from changing grouped tile selection with little generation change. This is a user benchmark on Linux with different model weights.
- [DALI](https://arxiv.org/html/2602.03495v1) evaluates workload-aware expert placement on a 64-core EPYC and RTX 3090. [ATSInfer](https://arxiv.org/html/2607.10183v1) profiles tensor placement on RTX 3060 and 4090 platforms. These preprints motivate timing CPU, GPU and transfer work separately. Their results cannot establish a speedup on this Radeon.
- [ACL 2025 Token Recycling](https://aclanthology.org/2025.acl-long.338/) uses a tree and tree attention. The short linear proposal experiment above covered only a much simpler variant. [A community report on Strix Halo](https://www.reddit.com/r/LocalLLaMA/comments/1vw16z9) described a large dense prompt gain with slower generation. Replies raised context length and backend differences. Treat this as anecdotal.
- [Cassandra](https://arxiv.org/html/2605.26558v1) uses pruning and mantissa truncation to construct its speculative path. I excluded that approach to keep the current precision throughout.

## Reproduction

Use PowerShell from the repository root. Set `$old` and `$new` to the baseline and candidate CLI executables, `$model` to a local GGUF or first shard, and use new output paths for each run. Add `--require-mtp` for Qwen in the paired test.

```powershell
python scripts/gpu_bench.py --cli $old --candidate-cli $new --gpu "RX 9060 XT" --model $model --ctx 16384 --tokens 96 --workloads audit code --require-double --out paired.jsonl
python scripts/tune_placement.py --cli $new --gpu "RX 9060 XT" --model $model --out placement.json
```

The calibration tool tests the engine default first. It skips CPU tests when no supported overflow is detected. For supported dense overflow it probes splitting and GPU reads. For Qwen4 overflow it compares auto placement, uncached GPU reads, CPU overflow and, when the host budget permits, a larger expert cache. It recommends an override only if the medians improve by at least 5% for both phases on every tested workload with identical generated bytes and token counts. It returns a small JSON report and leaves machine settings alone. The 5% threshold is a decision about local placement, separate from the 2× acceptance criterion. Neither script downloads models.
