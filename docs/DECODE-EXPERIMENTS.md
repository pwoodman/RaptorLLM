# Decode experiment log

Check this log before repeating a trial. For each new result record the date, code or binary identity, control, changed variable, workload, output checks, timing, decision and reason to retry. Keep raw traces local.

## Grouped projections and routing

1 January 2027. Use the previous installed Windows x64 2.0.0 CLI as the control for a 2.1.0 release-mode build. Keep the input files, generation settings and fresh paired protocol below. The candidate uses the multi-vector kernel for single-row quantized reference dispatch, specialized floating-point and activation shaders, and stream-indexed residual updates. Quantized weights, routing coefficients and cache precision are unchanged. Inspect scalar, aligned, multi-token and strided rows in the Vulkan tests before using the paired results.

Run the Muse candidate with `--trial vk-verify --candidate-dflash $draft --dflash-max-proposals 3` and Qwen with `--require-mtp --trial staged-batch`. Each comparison measures the combined candidate and its optional settings. Isolate the shader change with matching settings on both arms before attributing any speed difference to a kernel. Reject a general speedup claim if prompt or decode throughput regresses, outputs differ, or either order fails. Keep the options off by default pending that evidence.

## Muse generation on Vulkan

31 December 2026, Windows x64, Radeon RX 9060 XT, driver 32.0.32031.5009. Follow the [fresh paired protocol](#vulkan-throughput-trials) below with the same control. The Muse UD-IQ3_XXS target and DFlash2 INT4 Q4_K checkpoint have the exact filenames, lengths and local revision in [the testing guide](../AGENTS.md). Each draft test checks its full SHA-256 before linking it into an isolated test library. Vulkan retained all 52 layers and Q4 KV. The original default uses lookup and Drive without an external checkpoint.

A serialized timestamp trace on the 179-token code prompt with `e98aac993e` attributed 38.3% of device time to single-row IQ3_S and 36.5% to Q4_K. The two RMS normalization pipelines accounted for 116.88 ms combined. A separate run with `RAPTOR_VK_PROF_RECORD=1` measured 1.11 ms of command recording and 42.00 ms of submission, GPU and readback per token. Profiling timings are diagnostic only.

With the full block and `--candidate-dflash`, both audit controls generated 23.1 tok/s. The two candidates generated 19.4 and 25.1, accepting 8/75 and 53/140 draft tokens. The code runs accepted 21/135 each. All 1,585 MiB of draft matrices fit in device memory. Median input/output rates were 588.25/23.10 to 547.65/22.25 for audit and 561.35/23.30 to 526.45/19.75 for code. Both tasks diverged from their control output. Even the audit candidates differed from one another. The first five full-block verifications cost 1,017 ms in total on the first audit candidate. Test shorter blocks and an optional cumulative likelihood cutoff to reduce wasted verification. Keep full-width results separate from any timing under changed verification arithmetic.

### Three proposals with the Vulkan verifier

Screening build `7c9708ed7b` limited the number of masks and verification rows before running the draft. Three proposals without a specialized verifier reached 28.3 and 31.3 output tokens/s on audit and code. Seven with a 0.1 cumulative probability cutoff reached 28.2 and 28.6. Four without the cutoff reached 28.5 and 16.8. The last code run overlapped compilation and was much slower. Three with `RAPTOR_VK_VERIFY=1` reached 31.0 and 36.4. The short runs matched the target outputs. These were single screening observations, some during compilation. Use the fresh isolated results below for comparisons.

A separate register-based RMS shader reduced normalization time in a serialized trace but failed the 6,656-wide numerical test by one bit and the combined shader trial changed the generated text. The odd-byte IQ3_S sign mask saved less than 1 ms in a 96-token trace. Removed both experiments from the final build and retained the one-row versus two-row numerical regression test. Revisit only with exact accumulation order and a measurable isolated gain.

Final release-mode CLI `7d7ee6e48c`, Blood DLL `13b65d7254`, previous CLI `79ff2e63da`, previous DLL `d85b04ced9`. The trial used `--candidate-dflash $draft --dflash-max-proposals 3 --trial vk-verify`. The control used its ordinary Drive and prompt lookup with external draft discovery disabled. The first token of each round is the anchor. Up to three masked predictions fit the existing four-row Q4_K and IQ3_S verification kernels. The feature remains opt-in. The target still determines which tokens are committed.

| Prompt | Input tok/s A / B | Output tok/s A / B | First token ms A / B | Completion ms A / B | Output wins |
|---|---:|---:|---:|---:|---:|
| Audit, 1,779 tokens | 591.20 / 546.40 | 23.20 / 32.85 | 3009.76 / 3264.04 | 7156.56 / 6187.12 | 2/2 |
| Code, 179 tokens | 562.75 / 530.10 | 23.40 / 36.30 | 318.54 / 344.05 | 4415.30 / 2982.32 | 2/2 |

One ABBA block per workload. Medians exclude startup. All eight outputs had 96 generated tokens, zero cached or dropped prompt tokens, matching token, text and console hashes within each workload, and no contention flags. The draft accepted 54/114 and 46/102 proposals on audit and 51/121 twice on code. All 1,585 MiB of draft matrices fit in local memory. The recorded draft allocation was 1,779,919,888 bytes. Sampled peak process dedicated memory rose from 13.02 GB to 14.84 GB. The first control took 42.17 seconds to load, the other controls 6.32 to 6.49 seconds and the candidates 6.78 to 7.24 seconds. Do not use that cold start to infer a startup speedup.

Generation gained 41.59% and 55.13%. Input regressed 7.58% and 5.80%. Completion fell 13.55% and 32.45% for the tested reply lengths. Neither comparison doubled throughput. Keep the three-proposal profile available for this checkpoint and GPU. Retain the normal defaults for other sessions. Reassess first-token cost, longer prompts, sampling, different memory budgets and sustained workloads before enabling automatically.

The same Windows package passed Muse API generation, desktop generation, stop, retry and unload with the draft attached. The desktop and server loaded 1,443 of 1,585 MiB of draft matrices in VRAM, leaving 142 MiB GPU-readable in host memory. This describes placement. It does not show CPU execution. The rates above measure fresh CLI processes. Do not extrapolate them to the desktop without measuring its placement and timing.

## Vulkan throughput trials

31 December 2026, Windows x64, Radeon RX 9060 XT 16 GiB, driver 32.0.32031.5009. Compare against the preserved native Blood migration release (CLI SHA-256 prefix `79ff2e63da`, DLL `d85b04ced9`). The candidates use the native Vulkan backend, with DLL `13b65d7254`. These studies do not prove independent provenance or measure the official llama.cpp preview. Preserve both quantized models and Q4 cache. Muse fit fully. Qwen used GPU computations with host-backed experts, no CPU expert layers and its native MTP head.

Follow the [paired release procedure](GPU-TESTING.md). Add `--trial NAME --sample-resources --measure --workloads audit code --ctx 16384 --tokens 96 --require-double`, specify both executable paths, device and driver, and use a separate report and capture directory per model with a shared history. Require MTP on Qwen. Use fresh temperature-zero requests with seed 42 and thinking disabled. Compare token and text digests, both run orders, placement, cache misses and contention. Load time is excluded. A single ABBA block is exploratory.

First candidate `b96f455410`, one block per workload. All 16 outputs had 96 fresh tokens and matched their corresponding control. Both code blocks flagged high CPU use on one control, so they need a clean repeat.

| Trial | Model and task | Input A / B | Output A / B | Contention flags |
|---|---|---:|---:|---:|
| iq3-grid | Muse audit | 588.75 / 592.85 | 23.25 / 23.20 | 0 |
| iq3-grid | Muse code | 558.60 / 561.15 | 23.35 / 23.30 | 1 |
| keep-staged | Qwen audit | 2110.80 / 2021.60 | 82.55 / 82.10 | 0 |
| keep-staged | Qwen code | 267.20 / 283.80 | 88.90 / 92.70 | 1 |

The IQ3_S trial stages the grid in shared memory for cooperative prefill and reads it directly for single-token decode. No decode gain. Revisit only with a different memory-access strategy. On Qwen the first implementation discarded both staged identities whenever a chunk exceeded four rows. The tail after a recurrent checkpoint can exceed that size without writing either buffer. The audit candidate still recorded 3,976 misses at 32 slots, exactly the control count. Retest after invalidating on actual staging writes and placement changes. Never publish an identity until all queued copies and computation finish. Staged hits bypass the LRU counters. Use fill bytes only to describe cache fills, not overall PCIe traffic.

Second candidate `410c0fedc9`, one ABBA block per workload. No contention flags. Qwen preserved all output token and text digests and improved both phases in both orders. All 40 layers ran on Vulkan, with 25 using device-local experts and 15 using host-backed experts. The control had 32 or 33 cache slots and B had 33. Both equal-slot pairs also improved. The native head accepted 55 of 68 proposals on audit and 57 of 66 on code. Median cache misses fell from 3,923 to 3,214 and from 3,640 to 2,987 respectively.

| Trial | Model and task | Input A / B | Output A / B | Paired wins, input / output |
|---|---|---:|---:|---:|
| dense-vector | Muse audit | 589.95 / 591.65 | 23.15 / 23.30 | 1 / 2 |
| dense-vector | Muse code | 561.50 / 562.00 | 23.40 / 23.35 | 1 / 0 |
| staged-batch | Qwen audit | 1996.50 / 2105.00 | 80.95 / 88.15 | 2 / 2 |
| staged-batch | Qwen code | 270.85 / 282.00 | 86.50 / 93.50 | 2 / 2 |

Muse audit outputs were identical within each pair, but both arms changed between pairs as the run crossed midnight UTC. The chat template can include the current date. The unrendered input hash alone cannot establish identical rendered input. Exclude this block from speed claims. The benchmark now records per-request UTC boundaries and warns on a change of date. Retired the direct-grid and vector/fusion variants after the code decode result. The third candidate tests shared activations across two Q4_K output rows, cooperative prompt IQ3_S tables in shared memory and a first submission at layer 2.

To reproduce Qwen B, use `--trial staged-batch`. For a single native Vulkan process set `RAPTOR_QWEN4_KEEP_STAGED=1`, `RAPTOR_QWEN4_DOWN_BATCH=1` and `RAPTOR_QWEN4_SPLIT=5`. This retains two fully copied host-backed layers across the prompt boundary, batches two to four routed down-projection verification rows and starts GPU work earlier. There is no extra staging allocation. The combined run cannot attribute the gains to individual switches. These settings remain experimental. Test longer sessions and different memory budgets before considering a wider default.

A separate offline b13865 Vulkan probe on Muse code used GPU token embeddings, a one-row output reservation and reduced debug logging. The reply matched the prior official build, with 179 prompt and 96 generated tokens. The graph went from two splits to one but device weight and scratch use together grew by about 599 MiB. Rates of 31.2 input and 5.2 output were uncompetitive. This was a single diagnostic during compilation. The settings were removed. Revisit after measuring actual device residency and traffic in isolation.

Third candidate `e98aac993e`, native packaged build. One ABBA block per workload. All 16 processes produced 96 tokens, no prompt cache hits, no dropped input and identical outputs within each workload. No contention flags. One Windows GPU utilization counter error on the last Muse code control left 20 valid utilization readings in 23 samples. Treat that resource series as incomplete.

| Trial | Model and task | Input A / B | Output A / B | Paired wins, input / output |
|---|---|---:|---:|---:|
| dense-rows | Muse audit | 588.80 / 593.05 | 23.10 / 23.05 | 2 / 0 |
| dense-rows | Muse code | 564.30 / 560.85 | 23.40 / 23.40 | 0 / 0 |
| staged-batch | Qwen audit | 2009.65 / 2160.15 | 82.15 / 87.90 | 2 / 2 |
| staged-batch | Qwen code | 269.70 / 287.75 | 88.00 / 94.35 | 2 / 2 |

Qwen reduced median misses from 3,954 to 3,214 on audit and 3,596 to 2,987 on code. The first audit control had 31 slots. All other Qwen runs had 33. The same placement as above and the same native acceptance counts held. Relative gains of 7.49% and 6.69% for input and 7.00% and 7.22% for output repeat the direction seen in the preceding build. Leave this bundle opt-in. The Windows native window and API exercised both profiles with isolated state, correct replies and unload. Desktop stop and retry passed with 8,856 fresh input tokens for Qwen and 7,886 for Muse.

The two-row Muse variant did not beat decode. Leave it off. Test a separate `dense-local` bundle with device-resident embedding lookup, first submission at layer 1, the cooperative IQ3_S table and the existing Q4_K short verifier. This tests a placement and submission change, keeping the original single-token projection and prompt partition. Revisit only when the table fits without forcing any layer out of local memory.

Fourth trial, same packaged executable, Muse only. All 52 layers remained on Vulkan and the reported weight allocation grew from 12,354,814,208 to 13,111,281,920 bytes, about 721 MiB more. All outputs matched. No contention flags.

| Trial | Model and task | Input A / B | Output A / B | Paired wins, input / output |
|---|---|---:|---:|---:|
| dense-local | Muse audit | 588.30 / 593.20 | 23.10 / 23.05 | 2 / 0 |
| dense-local | Muse code | 557.45 / 564.25 | 23.35 / 23.35 | 2 / 1 |

Prompt throughput rose by 0.83% and 1.22% but generation fell by 0.22% on audit and tied on code. Keep the Muse default. Further work should isolate the cost of reading the dense weights for each generated token and require an independent improvement in both orders without increasing memory pressure. No trial reached the twofold target.

## 31 December 2026 - Uncontended release comparison with process counters

The control was the active Blood migration release before these changes, CLI `79ff2e63da`, DLL `d85b04ced9`. The preview used the corrected Windows build, CLI `a2e2ff31f5`, DLL `13b65d7254`, b13865 adapter `2b74603af7`. These are SHA-256 prefixes. This comparison measures a complete runtime configuration change. It does not isolate a single patch or measure an original upstream checkout.

The previous exploratory block overlapped compilation. Repeat with corrected F16 accounting and the final packaged adapter. Use [the paired harness](GPU-TESTING.md) with `--workloads audit code --ctx 16384 --tokens 96 --measure --sample-resources --require-double`, a shared `--history` and explicit `--repeat-reason`. Require native MTP for Qwen. Use an independent output and capture directory per model. Windows x64, RX 9060 XT 16 GiB, driver 32.0.32031.5009, temperature 0, seed 42, thinking off. All 16 fresh processes completed their full outputs. Each row had zero cache hits and zero dropped input. None flagged contention. Every process had CPU, GPU, host, shared and dedicated memory samples.

Medians in tokens per second, one ABBA block per workload. A is the control and B the preview. Audit and code prompt lengths were 1,779 and 179 tokens for Muse, 1,937 and 47 for Qwen. One block cannot establish a confidence interval.

| Model | Workload | A input | B input | A output | B output | First token A / B ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Muse | audit | 589.05 | 163.60 | 23.30 | 7.50 | 3020.6 / 11166.4 |
| Muse | code | 557.70 | 89.95 | 23.40 | 8.20 | 321.4 / 2004.0 |
| Qwen | audit | 2037.50 | 128.40 | 81.75 | 9.30 | 994.5 / 15589.8 |
| Qwen | code | 272.15 | 8.05 | 87.00 | 13.25 | 214.6 / 6410.7 |

Each arm repeated its own token and text digests. A and B differed on all four workloads. Both phases missed 2x in both orders for each model. Keep B opt-in. First-token timing excludes loading. The first A launch of each model included substantial startup work. Do not pool load time with inference. Sampled peak GPU dedicated/shared memory for Qwen was about 14,804/6,835 MiB on A and 10,872/34 MiB on B. Shared allocations do not imply CPU computation.

For Muse both arms fit all layers. The preview uses F16 instead of Q4 cache, more shared memory and bounded submissions. For Qwen A had 25 local and 15 host-visible expert layers with GPU computation and 32 or 33 slots. B selected 23 layers with host expert overrides and 71/48 prompt/decode splits. Native accepted/proposed counts were 55/68 and 39/53 on audit, 57/66 and 44/47 on code (A and B respectively). Verification averaged about 26/130 ms per step on audit and 25/100 ms on code. The preview verified one native proposal at a time. Rejection recovery took less than 1 ms per request. Revisit after isolating dense kernel throughput, prefill submission size and upstream expert placement or verification cost. Retain the independent output check and approved quantizations.

## 31 December 2026 - Packaged Stop, retry and output checks

On the same Windows x64 RX 9060 XT, driver 32.0.32031.5009, compare the default portable ZIP (`569e36c03583`) and b13865 preview (`afee8f6f8687`). The executables and Blood DLL (`13b65d72548f`) match. Only the preview selects the upstream directory. Both use a 16,384-token context. Use the [packaged validator](GPU-TESTING.md) with a separate output folder per arm, `--contexts 4096 --single-retrieval --clients 1 2 --batch-tokens 24 --switch`. Each desktop timing below is one observation. Earlier functional observations are not paired controls. Release test compilation overlapped portions of the preview validation.

| Model and executor | Stop acknowledgement ms | Prefill drain ms | Ready for retry ms | Fresh retry prompt tokens | Actual retry prefill s | API retrieval first text s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse default | 8.94 | 69.67 | 78.48 | 7886 | 16.16 | 6.515 |
| Muse official | 9.91 | 0.54 | 9.92 | 7886 | 40.33 | 17.844 |
| Qwen default | 2.92 | 50.45 | 62.09 | 8856 | 5.60 | 1.984 |
| Qwen official | 8.89 | 21.12 | 29.46 | 8856 | 32.70 | 10.219 |

The official adapter polls cancellation and checks the boundary between chunks. A readiness measurement ends before the new prompt has been processed. Chunk boundaries, queue timing and work in flight differ across trials. The lower observed retry times do not establish a repeatable gain. The longer fresh prefill remains a concern. The API Qwen session placed 23 layers of experts on CPU, the desktop session 24. The measured F16 KV buffers match the revised estimate of 832 MiB for Muse and 440 MiB for Qwen. Qwen additionally allocated recurrent state. The separate whole-model fit estimate can include mapped weights and is unsuitable as a direct measure of GPU residency.

Each arm passed 66 of 67 checks including first load, reuse, replacement, reload and unload. Qwen returned the right number with Markdown and a derivation on the code-format task. The test requires exactly `30`. Fresh isolated replays on both executors with native MTP enabled and disabled yielded the same response digest (`89fab3d09e0d`). In the plain diagnostic both executors ranked the Markdown opening token first. Retain the original failure. This observation gives no basis for disabling native MTP or rewriting a user's answer.

## 31 December 2026 - Paired official Vulkan integration

The preliminary ABBA used the active Blood release as A (CLI SHA-256 prefix `79ff2e63da`, DLL `d85b04ced9`). B used CLI `90208af02f`, DLL `36142db731` and the b13865 adapter `f4b4db7ffe`. The comparison changes the executor, integration build and KV format together. It cannot isolate the cost of any one of them. The RX 9060 XT had 16 GiB, driver 32.0.32031.5009. Each process started fresh with context 16,384, seed 42, greedy sampling and no thinking. All requests completed 96 output tokens without cached or dropped input. Native MTP was required for Qwen. See [test controls](GPU-TESTING.md).

| Model | Workload | A input | B input | A output | B output |
| --- | --- | ---: | ---: | ---: | ---: |
| Muse | audit | 587.95 | 162.95 | 23.25 | 7.35 |
| Muse | code | 555.90 | 82.00 | 23.15 | 7.55 |
| Qwen | audit | 2009.30 | 104.65 | 79.55 | 6.50 |
| Qwen | code | 256.90 | 6.15 | 84.25 | 12.15 |

Rates are medians of two observations per arm in tokens/s. Four of eight Muse rows and five of eight Qwen rows flagged contention during overlapping compilation. Outputs repeated within arms but differed between arms on both workloads. Both speed and agreement gates failed. Keep these results exploratory.

Muse fit all 52 layers in GPU memory. The upstream F16 KV allocation was 832 MiB. Qwen used 25 local and 15 host-visible GPU expert layers on A. B ran 22 layers of experts on CPU, with 68 prompt and 46 generation graph splits. Its first audit observed 6,425 ms of MTP setup and 14,393 ms of verification. Restore took less than one millisecond. A host mapping is distinct from CPU execution. These observations point to placement, setup and verification cost, without establishing a unique cause.

Retain the existing default. Repeat after the final adapter, full-context F16 accounting and removal of build contention. Keep the same experiment history, capture both orders and reject a speed claim on any output difference.

## 31 December 2026 - Official Vulkan runtime placement check

Tested [b13865](OFFICIAL-RUNTIME.md) on a Windows x64 Radeon RX 9060 XT, 16 GiB. The Blood CLI was `dd9a4a2a3026` and its DLL was `8dc22930d027` (SHA-256 prefixes). Use the approved Qwen4 Q3_K_XL shards, context 16,384, temperature 0, seed 42, thinking off, 32 tokens and the prompt "Count from 1 to 50, using a comma and a space between each number. Begin with 1." The original placement estimate rejected the model until the memory plan distinguished its lazily mapped embedding table from resident tensors.

The first adapter (`d06d26e8dca3`) placed the experts of 14 layers on the CPU. A test adapter (`b6966c41d531`) moved eight more layers there, reducing the Vulkan weight buffer from 13,084.53 to 10,172.53 MiB. Individual Windows samples showed 2,943,295,488 and 25,944,064 shared bytes for these processes. Both runs accepted all 15 single-token proposals and returned identical stdout to the 14-layer run without MTP (SHA-256 prefix `a43ab8b653ea`). A separate rejected-proposal probe returned token 45 both after rollback and on a fresh run.

The CLI reported 1.8 input and 1.3 output tokens/s for 14 layers, 1.8 and 2.5 without MTP, and 3.0 and 2.9 for 22 layers. Release builds were active and these short, cold functional probes included pipeline setup. Do not use these figures to rank engines or claim acceleration. Keep the option experimental, use a bounded extra margin on split placements and leave fully fitting models alone. Revisit the reserve with live desktop telemetry and the idle paired benchmark before considering a default change.

## 31 December 2026 - Blood Drive and memory planning on Vulkan

A is a fresh Windows x64 GNU release build of the previous Blood port at `16b5e3c` (CLI SHA-256 prefix `90e246a23968`, DLL `2eb938f50695`). B is the [Drive and memory](BLOOD.md#drive-and-memory-checks) revision (CLI `56a545409d31`, DLL `11050861a5ba`, portable ZIP `b0ca9bebaff8`). Both use Blood 0.0.27. Repeat to check rule selection, dense spill, expert placement, KV sizing and window reuse with the same Vulkan executor. The earlier vendor comparison used a different backend and a companion model.

Run [gpu_bench.py](../scripts/gpu_bench.py) with shared history, an idle check, `--candidate-cli`, `--workloads audit code --ctx 16384 --tokens 96 --measure --require-double` and `--require-mtp` for Qwen. Hardware was a Radeon RX 9060 XT (15.92 GiB), driver `32.0.32031.5009`, 16 logical CPUs and 63.92 GiB RAM. Use only Muse Glimmer 1.5 30B UD-IQ3_XXS and both shards of Qwen4 35B A3B UD-Q3_K_XL. Use the default Drive packs and no external drafts.

One ABBA block per workload, fresh process per request, automatic policy, Q4 KV, temperature zero, seed 42 and thinking disabled. The table shows medians for two observations per build. Input and output rates exclude loading. The first control loads took 41.76 s on Muse and 42.88 s on Qwen. This makes the audit load medians sensitive to run order.

| Model and workload | Input tokens | Input tok/s A to B | Output tok/s A to B | Load s A to B | Drive scan ms A to B | Token SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Muse audit | 1,779 | 588.20 to 589.15 | 23.30 to 23.25 | 24.07 to 6.54 | 0.171 to 1.143 | `edabd5f578db` |
| Muse code | 179 | 558.55 to 555.50 | 23.25 to 23.35 | 6.49 to 6.51 | 0.186 to 1.229 | `2e79332236f5` |
| Qwen audit | 1,937 | 2,044.20 to 2,052.50 | 81.40 to 83.05 | 24.54 to 6.54 | 0.028 to 0.148 | `60bdc61ac5df` |
| Qwen code | 47 | 271.20 to 276.50 | 88.00 to 89.90 | 6.03 to 6.07 | 0.015 to 0.095 | `7c321224715c` |

Across all 16 requests the harness reported zero cached or dropped prompt tokens and no contention. Each generated 96 tokens. For each workload, counts and SHA-256 digests of stdout, generated tokens and decoded text matched in both orders. Drive pack fingerprints were unchanged.

Muse kept all 52 layers on the GPU. Qwen placed 25 expert layers in VRAM and 15 in GPU-accessible host RAM, with zero expert layers on the CPU. Native MTP ran with maximum depth two, 48 head slots and 135,002,128 bytes reserved for verification. Each audit run accepted 55 of 68 native drafts, used 33 target slots and recorded 9,090 expert hits and 3,870 misses. Each code run accepted 57 of 66. The first B code run used 32 target slots (8,796 hits and 3,684 misses). The other three used 33 slots (8,884 hits and 3,596 misses). The default code comparison therefore mixes cache budgets.

Repeat Qwen code with `--cache-ceiling 32` on both sides to control for the slot change. All four runs used the same allocation, 25/15/0 placement and verifier reservation. Hits (8,796), misses (3,684), native acceptance (57/66), token counts (47 input, zero cached or dropped, 96 output) and all three digests matched the first B code run. No contention was detected. Median input went from 271.50 to 274.30 tok/s and output from 88.40 to 89.35 tok/s. Load medians were 24.00 and 6.16 s, including a 42.05 s first control. Both rates increased in AB and decreased in BA. This matched trial also failed the 2x check.

No default pair reached twice the control rate in either phase. Muse code input fell 0.55% and Muse audit output fell 0.21% by median. Qwen audit improved by median but both rates fell in the reverse pair. Drive scanning added about 1 ms per Muse request and 0.08 to 0.12 ms per Qwen request. Keep the opt-in port for its tested behavior. Retain the Rust fallback. Revisit indexed search if larger packs or longer histories make the scan material, using fixed placement and repeated blocks before attributing a speed change.

The Windows x64 package passed portable and installer smoke tests. Each isolated model answered Paris in the CLI and generated a greeting in the desktop window. After cancellation each returned COBALT from an uncached retry (7,886 and 8,856 input tokens respectively) and unloaded. API health, status, absence of HTML routes, unknown model handling, schema output, streamed tool use, tool result round trips and unloading passed on both models.

## 31 December 2026 - Integrated Blood planner and tokenizer

The Windows x64 candidate has CLI SHA-256 prefix `fa6a667c3ac2`, Blood `2eb938f50695`, server `23c02ea34201` and ZIP `3b7e50a4f5f2`. Preserve the original speed12 control and HIP DLLs from the [first comparison](#30-december-2026---blood-schedules-tokenization-and-vendor-dispatch). Use the same RX 9060 XT, driver `32.0.32031.5009`, Muse IQ3_XXS with INT4 Q4_K companion, and Qwen4 UD-Q3_K_XL with native MTP. Repeat because the previous Muse code block encountered contention and the new build changes Qwen attention and recurrent restore plans, GGUF block layouts, log probabilities, request processing and tokenizer fast paths.

The [row diagnostic](BLOOD-HARDWARE.md#diagnose-a-verification-mismatch) reproduced all 380 row summaries from the [forced-prefix trial](#forced-prefix-comparison) with the companion attached. Running the new request driver did not remove shape-dependent differences inside the same HIP bridge. Keep the reference path for further diagnosis.

### Fresh CLI comparisons at 16,384 context

Use the [paired CLI procedure](BLOOD.md#compare-two-packaged-blood-builds) and shared history, with 96 greedy outputs per request. A is speed12, B is the integrated candidate. The prompt counts were 1,779 and 179 for Muse, 1,937 and 47 for Qwen. The following medians exclude startup from input and output rates. TTFT measures time to the first generated token after loading. Process wall time includes loading and teardown.

| Model | Prompt | Build | Input tok/s | Output tok/s | TTFT ms | Load ms | Wall s | Setup / verify ms per round |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Muse | Audit | A | 319.20 | 31.50 | 5,587 | 11,328 | 23.17 | 34.27 / 90.96 |
| Muse | Audit | B | 302.60 | 31.80 | 5,891 | 10,113 | 22.59 | 33.65 / 90.42 |
| Muse | Code | A | 220.80 | 22.60 | 818 | 10,337 | 18.66 | 29.95 / 87.07 |
| Muse | Code | B | 168.70 | 22.10 | 1,116 | 10,371 | 18.88 | 34.67 / 85.61 |
| Qwen | Audit | A | 1,950.60 | 79.90 | 1,038 | 30,271 | 37.56 | 4.27 / 26.60 |
| Qwen | Audit | B | 2,083.85 | 76.40 | 971 | 6,822 | 13.75 | 4.38 / 27.92 |
| Qwen | Code | A | 261.65 | 82.30 | 222 | 6,181 | 12.48 | 3.86 / 25.55 |
| Qwen | Code | B | 267.75 | 86.10 | 231 | 6,099 | 11.92 | 4.36 / 25.52 |

All 16 runs had zero hits and drops and identical output token hashes per workload, including agreement with the [earlier runs](#first-build-at-16384-tokens). Neither comparison passed `--require-double`. The first Qwen control load took 54.34 seconds, the last 6.20. Treat startup separately. No run was flagged for contention, but the short code workload is particularly sensitive to startup and placement.

Muse used HIP, 52/52 GPU layers and F16 KV. DFlash2 accepted 69/329 across 23 rounds for audit and 51/403 across 30 rounds for code, giving 4.00 and 2.70 committed tokens per round including the anchor. Qwen used Vulkan, Q4 KV and its GPU-native MTP head. Of 40 expert layers, 25 occupied 9,152 MiB in VRAM. The GPU accessed 15 in 6,240 MiB of host memory with 27–31 cache slots. No expert layers ran on CPU. MTP accepted 55/68 across 37 rounds on audit and 57/66 across 36 rounds on code (2.49 and 2.58 tokens per round). The first code control used 52/57 across 41 rounds.

Process counters sampled about every two seconds peaked near 15.38 GB dedicated and 0.69 GB shared for Muse, 15.47 GB and 7.17 GB for Qwen. The local logs retain CPU load and busiest GPU engine for each process sample. With over 9 GB of dedicated memory allocated, individual run averages spanned 30–58% system CPU and 25–54% GPU on Muse, 23–48% CPU and 2–54% GPU on Qwen. Some Qwen runs had only one or two samples in this range. These coarse samples include loading and teardown and cannot estimate kernel utilization.

### Reversing the Muse code comparison

Both initial blocks put the new build in the middle. Because both showed slower code prefill, swap the executables in the same paired command and run the code prompt again. Record the reason in the shared history. In candidate/control/control/candidate order the input rates were 250.0, 254.0, 255.9 and 243.9 tokens/s. The two output pairs tied at 23.7 and 23.8. All four hashes matched with zero hits, drops and contention flags. Candidate prefill remained slower, but its gap shrank to 3.1% in this block. It would be misleading to attribute the whole initial 23.6% gap to the migration. Revisit with process-level placement and first-submission traces. Neither CPU tokenizer timing nor matched hashes explain the variation.

### Matched warm comparison at 2,048 context

Repeat the [warm protocol](#warm-muse-at-2048-tokens) with preserved and integrated engine probes linked to their respective release libraries. All four processes in the first block used the same HIP allocator setting. Windows reported 472 MB shared on the first control and 289 MB on the remaining three runs. The two sampled control processes measured 341.35 and 698.66 input tokens/s. The pooled control / candidate medians were 504.23 / 697.97 input and 59.69 / 66.68 output for sampling, 522.29 / 696.25 input and 81.72 / 89.50 output for greedy. Discard this block for speed claims because placement differed.

Repeat the whole block for matched residency. All four processes then reported 15.15 GB dedicated and 0.29 GB shared after their first measured requests. The two candidate processes matched all 16 preserved token sequences, with no cached or dropped prompt tokens. Use the same separate BloodInference reference as above. These medians include eight requests per row. Wall excludes load.

| Temperature | Build | Input tok/s | Output tok/s | Wall s | Draft setup / verify ms per round |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.6 | Preserved | 707.95 | 68.57 | 1.732 | 13.60 / 72.31 |
| 0.6 | Integrated | 702.94 | 68.77 | 1.731 | 13.64 / 72.20 |
| 0.6 | BloodInference | 549.98 | 47.53 | 2.461 | Unavailable |
| 0 | Preserved | 709.33 | 91.53 | 1.383 | 14.03 / 70.34 |
| 0 | Integrated | 706.88 | 91.43 | 1.384 | 14.00 / 70.07 |
| 0 | BloodInference | 545.98 | 39.00 | 2.945 | Unavailable |

Both Raptor builds accepted 614/1,464 sampled and 646/1,274 greedy proposals, yielding 6.39 and 7.59 committed tokens per DFlash2 round. This is consistent with the previous Windows HIP optimization. Warm decode changed by less than 0.4% in opposite directions. Retain 64 MiB grouping and leave Blood optional.

### Long generations

The two final 768-token Muse coding checks matched the historical hashes, token counts and draft acceptance exactly. Python intervals measured 199.4 input and 59.0 output tokens/s. TypeScript retry measured 449.2 and 67.2. Process wall times were 26.56 and 23.41 seconds, including loads of 9.62 and 8.72 seconds. One cold run per prompt supports output comparison only. Prefill varied widely across restarts.

Repeat the Qwen CLI comparison on code with 768 output tokens and the 16,384-token context. In A/B/B/A order the four token digests matched (`019c39f938b9dcba` prefix). Native MTP proposed 623 tokens in every run. No run had cache hits, dropped tokens or a contention flag. Median input / output tokens/s moved from 264.30 / 79.70 to 250.30 / 80.75. The two candidate decode rates were slightly higher in each pair. The input result varied with run order. The doubling gate failed again.

### Final model-reader and tokenizer parity

The final A/B/B/A CPU comparison against standard Rust again matched both models across all 52 cases per target. Median Rust / Blood header times were 159.24 / 61.66 ms on Muse and 155.71 / 53.71 on Qwen. Tokenizer initialization was 165.81 / 158.24 and 156.98 / 184.55 ms respectively. Encoding took 1.270 / 1.068 and 1.058 / 1.060 ms. Incremental text emission took 1.376 / 1.713 and 1.566 / 2.360 ms. The short-token FFI still costs more than Rust. Revisit with a borrowed batch interface that retains per-token piece boundaries and cancellation behavior.

### Repeated prompts and overlapping edits

In a separate local API process per model, warm with a short unrelated request, then ask for a four-digit marker before 3,584 filler words. Repeat identically, change the last instruction, then change the marker at the beginning. Use a 16,384-token window and greedy output. Explicitly enable `RAPTOR_LLAMA_PREFIX=1` for Muse in this experiment only. The first Muse request already shared 149 template tokens with warmup. Every reply contained the correct marker and no prompt tokens were dropped.

| Target | Prompt tokens | First | Repeat | Suffix edit | Early edit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse | 3,763 | 149 / 10,645 | 0 / 11,156 | 0 / 11,677 | 0 / 11,756 |
| Qwen | 3,634 | 0 / 2,138 | 3,629 / 76 | 2,048 / 1,160 | 0 / 2,097 |

Entries are cached tokens / prompt milliseconds. The paired cache (historical revision 16b5e3c) requires live coverage in both contexts. The prior synthetic test reused 125 tokens. The real long Muse prompt failed to reuse the repeated prefix. Keep this option disabled by default. Instrument both live ranges before considering a change. Qwen reused most of the repeated prompt and invalidated the early edit.

### Concurrent requests

Use the [sustained batch helper](../scripts/validate_windows.py) on the same warmed API processes with 96 generated tokens per client. Aggregate output tokens/s include queueing and prompt processing. One and two clients yielded 16.48 and 17.79 on Muse, 52.60 and 58.69 on Qwen. The two Muse requests reused 182 and 157 tokens. Other batch requests had no hits. Report these separately from single-request decode.

### Windows acceptance and decision

Windows x64 GNU release builds used Blood 0.0.27 and the existing HIP runtime. The package contains HIP and Vulkan, with no CUDA DLL. No NVIDIA device or CUDA toolkit was available. Windows ARM64 and Linux were not executed. The installer and ZIP passed the isolated smoke test, including executable hashes, API startup, chat retention and rollback.

The 526 enabled release library tests, four extra synthetic slot tests, 18 CLI tests, 193 reference-engine tests, 38 native Blood tests, 54 offline Python tests and 11 synthetic HIP cases passed. Paired restoration, graph replay, fused quantized dispatch and the 64 MiB grouping, override and opt-out checks passed. Strict workspace Clippy passed in both configurations with Rust 1.97 and the CI allowances. Rust 1.100 identified six existing constant-chunk lints in `raptor-kv`.

Both native windows generated a reply, stopped, returned COBALT on retry and unloaded. The CLI answered Paris on the intended backends. All 29 Muse validation assertions passed. Qwen passed 20 of 21 assertions in the same harness, plus its separate window test. The code question requested just the integer 30. Both the preserved and integrated packages gave 30 in bold followed by the calculation. The answer digest began `89fab3d09e0d` in each case. All 13 distinct Qwen task hashes matched the preserved package. Keep the strict check and report the failure. Do not strip formatting from arbitrary model answers to make this test pass.

Keep the feature opt-in. The reference remains necessary for the incomplete migration and the mixed performance results. Reconsider after a broader parity suite, repeated measurements with matching residency, resolution of the serial versus batched score changes and native CUDA verification.

## 30 December 2026 - Blood schedules, tokenization and vendor dispatch

Control is the preserved speed12 x64 Blood package, CLI SHA-256 prefix `769e72783e2c`, Blood `51f1186b8c16`. Candidate CLI `718ed5dadd12`, Blood `b4423d7fa7ba`, portable ZIP `f61582b3a7db`. Both use the same pinned HIP libraries, including bridge `fe773cd9d0d9`, and the same 64 MiB draft grouping. The change combines the migration of text prefill, speculative decisions, batched slots, tokenization, Vulkan graph planning, vendor calls and streaming. A difference between builds cannot be attributed to one function.

### Forced-prefix comparison

The earlier 16K code disagreement motivated [a controlled logits comparison](BLOOD-HARDWARE.md#diagnose-a-verification-mismatch). On the same Windows RX 9060 XT, driver `32.0.32031.5009`, use the approved Muse IQ3_XXS target and 179-token code prompt. Decode 96 greedy IDs serially at context 16,384 with F16 KV. The serial ID digest was `37af77ce5e410c1f65ee1595bbc47b20df46303491dcace6145fcf09fdf06bcb` for each width. Rebuild the serial history before each trial. Feed those exact tokens as blocks, starting at the end so the input KV preceding each block remains serial. Compare all 202,048 scores at the 95 positions after the first draw. Repeat with the verified INT4 Q4_K companion attached and resolve each pending verification before rewinding. The diagnostic forces tokens instead of taking draft proposals.

| Block rows | Winner changes, zero-based token indices | Largest absolute logit error | Median row RMS error |
| ---: | --- | ---: | ---: |
| 16 | 79 | 1.99202 | 0.04743 |
| 8 | 79 | 0.95981 | 0.04346 |
| 4 | None | 1.87321 | 0.04480 |
| 2 | 31, 79 | 1.26901 | 0.04272 |

All 380 row summaries matched between the solo and paired contexts. At index 79 the serial result favored ID 24 over 14675 by 0.00361. Width 16 favored 14675 by 0.01568 and width 8 by 0.00777. The width-two change at index 31 occurred on the first row, with 290 ahead of 1632 by 0.05225 serially and behind by 0.09793 in the batch. The very same prefix can produce a different winner solely from evaluation shape. This does not identify the responsible kernel, prove which change caused the original free-running divergence, or establish losslessness for width four. Preserve the current width and precision controls. Revisit after capturing dispatch and intermediate tensors at the first differing layer with identical inputs.

### Hardware and measurement choices

[Pospekhov’s Metal study](https://huggingface.co/blog/alexpospekhov/muse-glimmer-30b-apple-silicon) motivates comparing wall time per committed token across workloads because a wider verification amortizes dense weight reads only when enough proposals survive. [The RX 7900 XTX discussion](https://github.com/ggml-org/llama.cpp/discussions/35444) motivates checking Windows process memory independently of the offload log. Neither hardware result supplies a default for this Radeon or for NVIDIA. Keep adaptive widths, kernel fusion, graph replay and shortlist controls at their previously tested defaults.

### Warm Muse at 2,048 tokens

Use the four prompts and settings from the [allocation study](#warm-four-prompt-comparison) below. Preserve the target, DFlash2 checkpoint, proposal settings, warmup and prompt bytes. Compare two fresh engine processes per build in A/B/B/A order. Each process runs both temperatures. The separate BloodInference run used client `9f12e6ee4ce5` and server `096c48cd5730` between A1 and B1. Report medians of eight requests per temperature and build. Wall time here excludes model load. The reference includes the client call.

| Temperature | Build | Fresh input tok/s | Output tok/s | Wall s | DFlash2 accepted / proposed | Setup / verify ms per round |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.6 | Preserved | 698.42 | 68.21 | 1.744 | 614 / 1,464 | 13.84 / 72.74 |
| 0.6 | Candidate | 693.00 | 68.05 | 1.746 | 614 / 1,464 | 13.85 / 73.00 |
| 0.6 | BloodInference | 549.98 | 47.53 | 2.461 | 664 / 1,246 | Unavailable |
| 0 | Preserved | 702.49 | 90.15 | 1.400 | 646 / 1,274 | 14.28 / 70.55 |
| 0 | Candidate | 705.60 | 89.98 | 1.402 | 646 / 1,274 | 14.26 / 70.79 |
| 0 | BloodInference | 545.98 | 39.00 | 2.945 | 650 / 1,364 | Unavailable |

Both Raptor builds committed 6.39 tokens per sampled DFlash2 round (114 rounds) and 7.59 per greedy round (98 rounds), counting the anchor and accepted proposals. The sampled runs also used two lookup rounds. Setup and verification times are medians of per-request means. All 16 candidate token sequences matched the preserved build with zero hits and drops. Greedy text matched BloodInference. Sampled text differed between applications. After the first measured request Windows reported 15.15 GB dedicated and 0.29 GB shared for each Raptor build. The 64 MiB policy retained its placement benefit. The candidate was slightly slower on output in both modes. Two processes per arm do not establish a significant difference.

### Header and tokenizer checks

Run the [CPU comparison](BLOOD.md#compare-model-reading-and-tokenization) with the standard Rust path and the Blood candidate, two release processes each in A/B/B/A order. The headers, tensor metadata, full token byte table, special IDs, 52 case outputs per model and every incremental fragment agreed. The corpus contained 19,354 Muse tokens or 22,210 Qwen tokens per pass. Timings below are median milliseconds, including seven repetitions of encoding and streaming per process. These are isolated CPU measurements. File caching can affect header time.

| Model | Implementation | Read headers | Init | Byte table | Encode | Incremental |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Muse | Rust | 167.16 | 177.91 | 6.53 | 1.516 | 1.509 |
| Muse | Blood | 64.38 | 202.51 | 7.13 | 1.593 | 2.117 |
| Qwen | Rust | 144.49 | 172.57 | 8.29 | 0.954 | 1.645 |
| Qwen | Blood | 50.61 | 144.75 | 7.69 | 1.310 | 2.229 |

The reader improved in this trial. Muse initialization, encoding and incremental output warrant further work. The encoder still prepares per-scalar scratch and the incremental path copies short UTF-8 chunks across the ABI.

### First build at 16,384 tokens

Use the [paired CLI commands](BLOOD.md#compare-two-packaged-blood-builds), fresh processes, 96 greedy output tokens and one A/B/B/A block per workload. The Muse pair used HIP and F16 KV with 52/52 target layers on the device. Qwen4 UD-Q3_K_XL used Vulkan, Q4 KV, its own MTP head and 25 layers of VRAM experts. The remaining 15 expert layers used GPU reads from host memory and 30–33 cached experts per layer. Zero expert layers ran on the CPU. Each cell shows median input / output tokens per second. Wall and load include startup effects that are excluded from token rates.

| Target | Workload | Preserved | Candidate | Candidate TTFT ms | Load ms | Wall s | Token SHA-256 prefix |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Muse | Audit | 325.55 / 31.85 | 316.35 / 31.20 | 5,637 | 9,892 | 21.74 | `7cfded046` |
| Muse | Code | 239.60 / 23.00 | 179.80 / 22.65 | 1,126 | 10,360 | 18.84 | `9ab56fe4f` |
| Qwen | Audit | 1,873.65 / 77.90 | 2,028.00 / 78.00 | 999 | 6,808 | 14.69 | `60bdc61ac` |
| Qwen | Code | 261.15 / 84.05 | 266.10 / 88.40 | 216 | 6,063 | 12.46 | `7c3212247` |

All builds agreed on output IDs for each workload. All cache hits and drops were zero. **Both doubling gates failed.** The second Muse code candidate had 62% CPU activity in the post-run sample. The two candidate prefill rates were 120.3 and 239.3. Discard this block for performance conclusions and repeat with the updated build. The first Qwen load was much slower than subsequent loads. Do not infer a startup improvement from the median.

Two separate 2,048-context greedy Muse CLI checks matched the historical 768-token sequences on Python intervals (`cf87e0783bde`) and TypeScript retry (`fcd013017b39`). Input / output rates were 356.5 / 58.9 and 171.4 / 66.8 versus historical 400.2 / 59.4 and 452.9 / 67.3. These are single runs with different startup conditions. No cache hits or prompt drops occurred.

### Tokenizer follow-up

Compare the first Blood tokenizer against an isolated build with ASCII classification in Blood, a two-byte merge shortcut and a borrowed UTF-8 prefix for ordinary output. Retain the same Unicode classifier, merge table, longest-first special tokens and lossy fallback. Use the same release fixture and A/B/B/A process order. Every header, ID and streamed piece matched on both targets and on the synthetic input.

| CPU corpus | Encode before / after ms | Incremental before / after ms |
| --- | ---: | ---: |
| Muse | 1.332 / 0.883 | 1.920 / 1.507 |
| Qwen | 1.257 / 0.824 | 2.541 / 1.882 |

Keep the shortcuts for integrated testing. Revisit if a different tokenizer changes boundaries or a longer, multilingual corpus reverses the gains. These small CPU differences cannot explain seconds of GPU prefill variation.

## 30 December 2026 - Windows HIP DFlash2 weight placement

**Keep 64 MiB groups for DFlash2 draft weights on Windows HIP.** The allocation patch (historical revision 16b5e3c) changes the buffer plan only for a numbered ROCm device with the DFlash2 predecessor table. It preserves individual tensors, quantization, KV precision and target placement. Use `RAPTOR_HIP_DRAFT_CHUNK_MIB=0` for the original plan. CUDA and Vulkan do not use this change.

### Why the prototype slowed down

On the RX 9060 XT (16,304 MiB, Windows x64, driver `32.0.32031.5009`), both applications reported the target and draft as offloaded, but preparing proposals took about as long as verifying them. A [similar Windows ROCm observation](https://github.com/ggml-org/llama.cpp/discussions/35444) suggested checking dedicated and shared memory separately. A local synthetic HIP test allocated 11,776 MiB, then 256 MiB, then 1,792 MiB. Copies from the last allocation ran at 24.5–27.7 GB/s compared with roughly 130 GB/s from most of the first. Dividing the last allocation into seven parts confined the low bandwidth to the last part in that test.

With the approved Muse UD-IQ3_XXS and INT4 Q4_K DFlash2 pair, the target model occupied 11,782.47 MiB of ROCm buffers and the draft occupied 1,784.23 MiB. In both controls, Windows reported 13.28 GB dedicated and 2.16 GB shared for the inference process. With the candidate it reported 15.15 GB dedicated and 0.29 GB shared. The difference closely matches the draft size. These are process counters sampled after the first measured request, not direct per-tensor residency readings.

An exploratory limit on both models gave similar results at 64 and 128 MiB. At 256 MiB, Python reached 69.1 output tokens/s. Larger allocations lost performance, falling to 49.1 at 512 MiB and 33.4 at 1,024 MiB. Raising the HIP heap and allocation percentages to 100 left shared memory at 2.16 GB. The final change leaves the target allocation alone. Recheck placement after driver changes, on other GPUs and when increasing context.

### Warm four-prompt comparison

BloodInference client `9f12e6ee4ce5` used server `096c48cd5730`. Raptor used the same release engine as CLI `769e72783e2c` with Blood `51f1186b8c16`, bridge `fe773cd9d0d9` and ggml-base `1004c30468e3`. Use the same four rendered prompt files, a 16-token warmup, 2,048 context, 96 generated tokens, seed 42, top-k 40, top-p 0.95, min-p 0, greedy proposals up to 15 and no prompt caching. Verify the draft revision against [the approved list](../AGENTS.md). Each Raptor process runs all prompts through the in-process engine. Toggle only the draft allocation limit across off/on/on/off processes. The reference runs each prompt twice in a separate warmed server. Exclude startup and report median fresh input and output tokens/s per prompt. The short outputs include reasoning tokens and can end before the visible answer.

| Temperature | Prompt | Prototype input / output | Raptor original input / output | Raptor revised input / output |
| ---: | --- | ---: | ---: | ---: |
| 0.6 | Python intervals | 542.0 / 51.7 | 680.3 / 47.1 | 704.8 / 76.6 |
| 0.6 | TypeScript retry | 569.5 / 70.2 | 271.1 / 40.2 | 665.3 / 64.9 |
| 0.6 | Blue sky | 403.9 / 42.8 | 721.2 / 33.6 | 735.7 / 59.6 |
| 0.6 | Bread rising | 382.0 / 49.7 | 705.5 / 47.3 | 704.0 / 71.5 |
| 0 | Python intervals | 538.1 / 35.2 | 698.4 / 32.7 | 700.3 / 64.3 |
| 0 | TypeScript retry | 550.6 / 43.6 | 695.3 / 51.1 | 688.2 / 82.9 |
| 0 | Blue sky | 556.3 / 44.8 | 728.8 / 61.2 | 734.7 / 104.0 |
| 0 | Bread rising | 547.4 / 49.1 | 480.2 / 54.1 | 693.1 / 99.8 |

Across eight sampled requests per Raptor configuration, the median of per-request mean draft setup times fell from 70.04 to 13.68 ms per round. Verification moved from 75.16 to 72.53 ms. Median sampled generation rose from 43.74 to 68.36 tokens/s. Greedy generation rose from 51.07 to 91.30. All greedy token IDs matched across Raptor configurations, and greedy text matched the reference. Sampling uses different implementations in the two applications and gave different text despite the same seed. Raptor sampled IDs matched across layouts except for tokens 95 and 96 on bread. The 128K shortlist changed some outputs and lost sampled throughput. Keep it and adaptive width probes opt-in.

On the bread prompt the original schedule made 12 speculative and five plain steps. The new schedule made 13 speculative and four plain steps. To separate scheduling from allocation, run twice per layout with `RAPTOR_SELF_DRAFT=always`. All four runs then made 14 speculative steps, accepted 80 of 152 proposals and returned the same 96 IDs. Median output rose from 45.0 to 75.0 tokens/s. Keep automatic backoff by default because some drafts can consistently miss.

### Packaged checks with the trained pair

Use the portable Windows x64 build with ZIP hash prefix `4913c85a0d9b`. A fresh CLI process per prompt with `--no-think --max-ctx 2048 --max-tokens 768 --temp 0 --seed 42` and the original coding questions produced 400.2 input and 59.4 output tokens/s for Python, 452.9 and 67.3 for TypeScript. Model load took 9.23 and 8.68 seconds respectively. Both outputs reached the token cap. Treat them as throughput samples, not completed or tested programs.

A separate repeated API prompt with `RAPTOR_LLAMA_PREFIX=1` gave identical output on three turns. The first turn had no cached input and decoded at 122.2 tokens/s. The next two reused 111 of 112 input tokens and decoded at 191.8 and 192.4 tokens/s. All 89 proposals were accepted per request. The prompt itself repeated a phrase ten times. Keep this high-overlap case separate from the four fresh prompts.

### Fresh 16K HIP comparison

Run [gpu_bench.py](../scripts/gpu_bench.py) with the same packaged CLI on both sides, `--candidate-backend llama-hip --candidate-dflash FILE --isolate-dflash --workloads audit code --ctx 16384 --tokens 96 --measure --require-double`, a shared history and a repeat reason. Compare plain HIP to HIP with the trained companion and revised allocation. Both arms used greedy sampling, seed 42, F16 KV and 52 GPU layers. Each fresh process completed 96 output tokens with no cache hits or detected contention. Median rates are in tokens/s. Wall time includes startup.

| Prompt | Plain input / output | DFlash2 input / output | Plain wall time | DFlash2 wall time |
| --- | ---: | ---: | ---: | ---: |
| Audit (1,779 tokens) | 765.10 / 21.50 | 352.40 / 33.30 | 17.09 s | 20.21 s |
| Code (179 tokens) | 386.30 / 21.80 | 223.75 / 23.05 | 15.48 s | 17.57 s |

The 2× requirement failed. DFlash2 improved decode but slowed prompt processing and increased wall time for these short replies. Audit tokens and output bytes agreed. Code repeated exactly within each mode, but the two modes produced different wording. Use plain HIP when matching the plain sequence is essential. Compare larger contexts separately, as their KV and verification buffers compete for device memory.

Repeat the code prompt with DFlash2, first disabling the new allocation limit, then restoring the limit and forcing host greedy selection. Both returned the same token hash prefix `9ab56fe4ffe6` and output hash prefix `3ee8405f4437` as the paired speculative runs. Neither control recovered the plain token hash `37af77ce5e`. This isolates the discrepancy from the two switches tested. The first differing target logits were not traced. Revisit with an identical forced token prefix and single-row versus batched target scores before claiming equivalence.

## 30 December 2026 - HIP verification kernels and paired state

Windows x64, RX 9060 XT, driver `32.0.32031.5009`, gfx1200 HIP with graphs, pinned llama.cpp `2a9fb59e7bac`. The synthetic paired check (retired harness) starts with 32 input rows and ends a verification with 15 outstanding proposals. Only the first 33 evaluated IDs are eligible for reuse. Editing after token 20 produced the same logits as clearing both contexts and evaluating all 25 tokens. Changing the prefix changed the logits. A separate synthetic draft switched from ID 150000 to 293 under the 128,000-row projection and returned to 150000 after restoring the full head.

The first SwiGLU test (retired harness) on synthetic quantized weights found a relative logit error of 0.002879 and one changed greedy ID in 127 positions. The largest individual error came from IQ2_S at width 16. Retaining its rounded MMQ scale computation reduced relative error to 0.000663 and restored every synthetic ID. The next check on the approved Muse UD-IQ3_XXS target rejected that candidate too.

For the target-only check, open the paired-capacity bridge with no draft attached, a 2,048-token F16 KV context and 16 output rows. All 53 layers offloaded. The runtime reported 11,782.47 MiB of ROCm model allocation and 721.42 MiB of CPU mapping. Use deterministic input IDs `100 + (37*i + 19) % 3000`. After each fresh 64-token prefill, verify the same 128 positions in groups of 8 or 16. Within each width compare retrieval of full score rows and greedy device IDs in ABBA order. Exclude the first two groups of each trial from timing. Host argmax for checking the full rows runs outside the timer. Reverse width order across processes. No sampling, trained drafter or prompt reuse enters this measurement.

The initial HIP library `e339c81f45a2` with fusion off/on/on/off changed 5 of 128 greedy IDs at width 8 and 2 at width 16. At width 16 median device verification took 105.90 ms with fusion versus 67.40 ms stock. Reject the substitution of vector dot products for regular or few-row MMQ. Using the existing MMVQ launch geometry restored token agreement but the generic fused template took 118.44 ms at width 8. The final specialization removes unused bias and scale branches when one warp handles each row.

The final HIP library `66bc0c8cf8cd` and bridge `b0b281a08dfc` used the same off/on/on/off order with graph separation enabled throughout. Each process recorded 84 replay markers. Median time in milliseconds per target check follows. A full-row time includes the GPU readback and excludes host sampling. Device ID time includes the GPU argmax and ID readback.

| Positions | Full rows, stock | Full rows, fusion enabled | Device IDs, stock | Device IDs, fusion enabled |
| --- | ---: | ---: | ---: | ---: |
| 8 | 96.77 | 83.02 | 96.43 | 82.57 |
| 16 | 68.06 | 68.36 | 67.49 | 67.27 |

All within-width comparisons retained every greedy ID. The final eight-position device check took 14.4% less time with fusion. Sixteen-position checks deliberately bypass fusion. Two IDs differed between stock widths. Preserve the full-width default, gate the width experiment and fused kernel (historical revision 16b5e3c) independently and retain full-vocabulary verification. Repeat on other hardware and longer contexts before changing defaults. A trained draft is necessary to measure accepted tokens per round and end-to-end speculative throughput. These target timings alone do not measure generation speed.

### Packaged regression checks

Compare the previous Windows x64 Blood CLI `d40240a7ebbd` with `769e72783e2c` (Blood DLL `51f1186b8c16`). Both packages used the same GPU and driver as the verification test above. The packaged application generated, stopped, retried and unloaded on both approved targets. The API also passed generation, schema, tool call and unload checks.

Run [gpu_bench.py](../scripts/gpu_bench.py) on Vulkan with `--candidate-cli`, separate reports per model, shared history, `--workloads audit code --ctx 16384 --tokens 96 --measure --require-double` and Qwen `--require-mtp`. Use default placement and depth, greedy sampling, seed 42 and Q4 KV. This checks for regressions on the default path when no external draft is present. The HIP/CUDA verification kernels do not run in this comparison.

Each row shows median fresh tokens/s in previous/new/new/previous order, excluding startup. Every request emitted 96 tokens with zero cached prompt tokens. All token IDs and output bytes matched within each workload. Idle checks reported no contention.

| Target and input tokens | Previous input | New input | Previous output | New output |
| --- | ---: | ---: | ---: | ---: |
| Muse UD audit (1,779) | 582.70 | 583.35 | 23.05 | 23.10 |
| Muse UD code (179) | 562.05 | 561.05 | 23.20 | 23.25 |
| Qwen4 audit (1,937) | 1,981.40 | 2,031.10 | 80.95 | 80.30 |
| Qwen4 code (47) | 273.50 | 279.90 | 86.50 | 88.05 |

Muse placed 52 of 52 layers on the GPU. Qwen used 25 VRAM layers, 15 layers with GPU reads from host memory and zero CPU layers. All eight Qwen requests used native MTP with 30 expert cache slots. One candidate audit run made 54 native proposals instead of 68. The small changes include slower Muse code input (0.18%) and slower Qwen audit output (0.80%). Neither model passed the 2× check. A single ABBA block per workload cannot establish a sustained improvement. Revisit with repeated blocks and fixed depth if investigating Qwen timing variation.

### Packaged HIP checks

For a target-only control use the 212-token raw Python interval prompt on plain HIP with Muse UD, context 2,048, seed 42, temperature 0.6, top-k 40, top-p 0.95, min-p 0 and no penalties. An initial 406.7 input tokens/s result prompted a paired recheck against the previous package. Fresh previous/new/new/previous runs gave 420.7, 442.5, 449.6 and 444.1 input tokens/s. All four returned the same 96 IDs and output bytes at 21.8 output tokens/s with zero cache hits. The initial input slowdown did not repeat. Plain decoding does not exercise speculative verification.

With the same two packages, use the synthetic fixtures (retired harness) with 202,048 tokens in the vocabulary, a 2,048-token context, seed 42, greedy sampling, no penalties, no prompt reuse and 96 generated tokens. Compare previous/new/new/previous in fresh processes. The candidate uses device greedy selection by default. All other experimental controls were off. Both builds emitted identical token sequences and made the same number of proposals. The table gives median milliseconds per request, excluding model load and prompt processing but including initial draft setup in total decode time.

| Synthetic matches | Accepted / proposed | Previous verification | New verification | Previous decode | New decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 89 / 89 | 30.65 | 18.73 | 212.50 | 205.42 |
| None | 0 / 135 | 33.46 | 27.44 | 303.86 | 285.69 |
| Partial | 45 / 634 | 118.43 | 85.57 | 385.55 | 351.86 |

Device selection cuts a full 16-row readback from 12,931,072 bytes to 64 bytes. Keep it for unconstrained greedy requests on compatible backends. Recheck first-index ties and output agreement on each new device. The synthetic model spends much of its time on setup, so these timings do not predict trained-model throughput. A separate loopback API test (retired harness) found a companion in a different catalog folder, reused 0, 125 and 125 prompt tokens on three turns, returned identical 35-token answers and unloaded.

## DFlash2 verification width on HIP

30 December 2026, Windows x64, Radeon RX 9060 XT. The [Apple Silicon study](https://huggingface.co/blog/alexpospekhov/muse-glimmer-30b-apple-silicon) motivated a check of 8 positions against the 16-position control. The packaged HIP bridge `96cc462d5ae4` and Blood library `4668c3552790` used the large synthetic fixtures (retired harness) with 202,048 vocabulary entries. The paired context had 2,048 slots and a fixed draft depth of 15. Cap the returned proposals at 7 or 15 and verify the anchor plus those proposals. This isolates verification width while retaining the full draft computation.

After a 32-token prefill, time proposal, target decode, row access and greedy Blood selection directly through the libraries. Bypass the scheduling gate. Check every emitted ID and advance by exactly 96 tokens per trial. Warm each width once, then run 8/16/16/8 followed by 16/8/8/16. Median totals in ms over four runs per width follow.

| Accepted proposals per round | 16 positions | 8 positions |
| --- | ---: | ---: |
| All | 39.07 | 64.24 |
| One | 217.84 | 206.41 |
| Zero | 411.79 | 403.76 |

Keep the default. Short checks lost half the progress per round on complete matches. The small low-acceptance differences had overlapping run times. Revisit with an approved trained pair on HIP and CUDA, comparing time per committed token against both plain decoding and the existing backoff policy. Check output agreement and measure prompt processing separately. These fixtures cannot estimate Muse throughput.

## 30 December 2026 - Vendor draft backoff and penalty-aware verification

On Windows x64 with the Radeon RX 9060 XT and driver `32.0.32031.5009`, compare the previous Blood CLI `62594bb54d67` (DLL `f36e7782bee7`) with `d40240a7ebbd` (DLL `4668c3552790`). The HIP and CUDA paths use the same host code. Only HIP ran here.

The prior Muse audit trace spent 4,077.5 ms in 92 ordinary steps and 64.1 ms in a single lookup verification, out of 4,144.4 ms of decode. It made no DFlash proposals. In a separate host check, a 202,048-score random row took about 86 microseconds for greedy selection and 94 microseconds for top-40 selection. Optimizing the host scan alone cannot account for the difference from the warmed speculative prototype.

The [generation loop](../crates/raptor-engine/src/engine/generate.rs) used to bypass the cost gate for a contiguous KV cache. A large synthetic fixture (retired harness) with no accepted proposals took 560.25 ms to decode 96 tokens versus 114.51 ms with plain HIP. Both gave the same output. The [new gate](../crates/raptor-engine/blood/pace.blood) starts immediately, samples the alternative after two consecutive rounds with zero or one accepted proposal, and retries using the measured cost per token. Plain steps and lookup can fill the gaps. The separate 35-token rejection test disables lookup. It took 7 draft rounds and 27 plain steps with the gate, versus 33 draft rounds and 1 plain step with `RAPTOR_SELF_DRAFT=always`.

Previously, a repeat, presence or frequency penalty sent every row through two host copies before drawing. At 16 rows of 202,048 floats this costs 24.7 MiB in copies per full pack, even on a first-token mismatch. The [Blood sampler](../crates/raptor-engine/blood/candidates.blood) now visits borrowed rows until the first mismatch, with a bounded history window containing only committed tokens and matching predecessors. GPU-to-host transfer still occurs. The new and previous samplers agreed on outputs, RNG state and modified logits for 5,000 randomized batches.

### Synthetic HIP isolation

Use a fresh process, 202,048 synthetic vocabulary entries, seed 42, temperature 0.6, top-k 40, top-p 0.95, min-p 0, context 2,048 and 96 output tokens. The first three comparisons ran old/new/new/old. The last ran new/old/old/new with drafting forced on every eligible round, to isolate the copy change. All token hashes matched within each comparison. Times are medians in milliseconds excluding model load and prefill.

| Fixture | Previous decode | Revised decode | Previous verification | Revised verification |
| --- | ---: | ---: | ---: | ---: |
| All rejected | 598.04 | 296.41 | 232.92 | 32.40 |
| All accepted | 212.89 | 211.94 | 31.58 | 32.05 |
| Partial acceptance, repeat penalty 1.01 | 555.52 | 340.06 | 250.85 | 82.81 |
| Same partial fixture, forced drafting | 536.12 | 383.35 | 241.09 | 122.32 |

The all-rejected runs fell from 1,305 to 135 proposals. Lookup supplied 42 accepted tokens during the pauses. A bad draft still costs more than starting plain. Full acceptance stayed at 89 of 89 proposals. The adaptive partial runs varied from 15 to 46 rounds. In the forced comparison both executables performed 48 rounds and accepted 47 of 664 proposals. The revised verification timer includes token sampling while the old timer excluded it. These synthetic timings include first-use costs and do not estimate trained-model throughput.

### Approved targets

The raw 212-token Python prompt on plain HIP with Muse UD and a 2,048-token context measured 445.2 input and 21.8 output tokens/s, with 96 output tokens and zero cache hits. The output was byte-identical to the previous build, which also decoded at 21.8 tokens/s. No external checkpoint was loaded.

Run [gpu_bench.py](../scripts/gpu_bench.py) with the previous and revised packaged CLIs, `--workloads audit code --ctx 16384 --tokens 96 --measure --require-double`, separate reports and shared history with a repeat reason. Both arms use Vulkan, Q4 KV and greedy generation. For Qwen add `--require-mtp --cache-ceiling 20 --drafts 2` to reduce placement and depth variation. Rates are medians of fresh requests in both run orders in tokens/s. Compare within each row. Earlier Qwen results used a different cache configuration.

| Model and workload | Previous input | Revised input | Previous output | Revised output |
| --- | ---: | ---: | ---: | ---: |
| Muse UD audit | 585.40 | 585.10 | 23.20 | 23.15 |
| Muse UD code | 558.15 | 556.45 | 23.20 | 23.25 |
| Qwen audit, matched limits | 2,109.85 | 2,111.65 | 76.50 | 75.95 |
| Qwen code, matched limits | 256.55 | 244.00 | 72.60 | 69.65 |
| Qwen audit, automatic | 2,087.45 | 2,025.30 | 77.70 | 76.90 |
| Qwen code, automatic | 274.00 | 273.55 | 86.05 | 87.45 |

All 24 requests had zero prompt hits, no dropped tokens and 96 generated tokens. Token and stdout hashes agreed per model and workload. Neither model passed the 2x gate. Muse kept all 52 layers resident. Qwen used 25 resident and 15 host-backed layers read by the GPU with no CPU layers. At the matched limits both arms had 20 expert cache slots, 48 native proposals for audit and 47 for code. The initial Qwen code sequence was 75.9, 69.7, 69.6, 69.3 output tokens/s in old/new/new/old order. Verification took 1,078, 1,174, 1,174 and 1,186 ms respectively. The final control also slowed down.

The first reversed block registered another runner during the post-request sample. Discard the entire block. The [benchmark](../scripts/gpu_bench.py) launched its CLI hardware probes before taking the shared GPU reservation, which could flag another study as contended. Both probes now take the reservation. The clean reversed run with the same 20 slots, 47 proposals and 8.09 GB of fills had no contention flag. Old versus new medians were 277.45 versus 273.05 input and 79.35 versus 79.40 output tokens/s. The initial decode loss did not reproduce.

The automatic Qwen check omitted both artificial limits. It used 28 to 30 slots, 54 to 68 native proposals per audit and 66 per code request. Code filled 6.53 to 6.87 GB of expert data compared with 8.09 GB under the matched limits. Both placement and depth changed. The default audit medians lost 2.98% on input and 1.03% on output. Code input lost 0.16% and output gained 1.63%. These short comparisons do not establish a general Vulkan speedup.

### GPU attribution and decision

Two separate 24-output-token code diagnostics per model used `--step-trace --kernel-profile` with the same 16K context and matched Qwen limits. These serialized timings combine prompt and generation dispatches and are excluded from throughput comparisons. Muse spent 58.3 to 58.5% of recorded GPU time in `single_iq3_s` and `single_q4_k` together. Qwen spent 20.2 to 20.5% in `moe_cache_fill`, 16.9 to 17.6% in `coop_group_iq4_xs` and 15.3 to 15.5% in `qmvm_q8_0`. No temperature or clock telemetry was available to establish a cause for the run-to-run variation.

Keep the verified vendor backoff and penalty window. Leave automatic cache sizing, native MTP, weight quantization and KV formats unchanged. Revisit the backoff thresholds when a trained draft is approved and compare by prompt acceptance, context length and temperature. Require a separate CUDA run for NVIDIA.

## 30 December 2026 - Shared Blood library and generation loop

Compare the origin/main CLI at `36adc97` (SHA-256 prefix `82bd2cccc2c2`) with the packaged Windows x64 CLI `62594bb54d67` and Blood DLL `f36e7782bee7`. The [Blood build](BLOOD.md) changes the single-request generation loop, sampling and draft verification, KV paging, placement, scheduling, GGUF validation, token merging, stop matching, JSON grammar and reasoning limits together. This is a whole-build comparison. It cannot attribute a timing change to any single module.

The AMD Radeon RX 9060 XT used driver `32.0.32031.5009` and Vulkan. Run [gpu_bench.py](../scripts/gpu_bench.py) with `--candidate-cli`, `--workloads audit code --ctx 16384 --tokens 96 --measure --require-double`, the shared history and a repeat reason for the port. Require native MTP for Qwen. Use both A/B and B/A orders, Q4 KV and the same approved model files. Each rate below is the median of two fresh single-request measurements in tokens/s. Loading is excluded.

| Model and workload | Input tokens | Control input | Blood input | Control output | Blood output |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse audit | 1,779 | 584.35 | 584.60 | 23.20 | 23.20 |
| Muse code | 179 | 557.45 | 555.05 | 23.30 | 23.30 |
| Qwen audit | 1,937 | 2,027.80 | 2,057.95 | 79.05 | 82.40 |
| Qwen code | 47 | 260.85 | 274.65 | 84.65 | 85.75 |

All 16 requests generated 96 tokens with no cache hits, trimming or detected contention. Token and text hashes matched across variants and run orders for each workload. Muse kept all 52 layers on the GPU. Qwen kept 25 layers resident and the GPU read 15 from host memory, with no CPU layers. Native MTP proposed 54 to 68 tokens per request. The audit runs had 31 expert cache slots on the control and 32 on Blood. The code runs had 29 to 30 on the control and 31 on Blood.

Neither model passed the 2x gate. Muse decode stayed flat and code prefill fell 0.43%. Qwen median decode rose 4.24% on audit and 1.30% on code. The reverse order lost audit prefill (2,025.7 versus 2,105.1) and code decode (87.3 versus 87.7). Keep the port optional for functional coverage. Two measurements per variant and changing slot counts cannot establish a language speedup. Revisit with matched cache capacity, fixed speculative depth and additional paired blocks if a profile identifies a host-side cost.

### Separate HIP checks

On the packaged CLI, plain HIP decoded the 212-token Python intervals prompt on the approved Muse target at 421.4 input and 21.8 output tokens/s for 96 generated tokens, with no cache hits. This control uses a different prompt and backend from the Vulkan study. No external draft checkpoint was used for the real models.

On the synthetic HIP fixture, [the isolated trial](../scripts/gpu_bench.py) used the same CLI and backend in both orders. Both plain runs proposed zero tokens. Both DFlash2 runs accepted 89 of 89 proposals and all four 96-token outputs matched. The large vocabulary checks (retired harness) also exercised rejection, partial acceptance and rollback. The fixture verifies activation and correctness. It cannot predict a trained draft's acceptance or throughput on Muse. Repeat with real speculation only if a compatible draft is explicitly approved. NVIDIA selection was unit tested. CUDA execution requires separate hardware validation.

## 30 December 2026 - Isolating DFlash2 activation and verification costs

The PowerShell prototype launches llama.cpp with explicit target and draft paths, full layer offload, flash attention and a maximum of 15 proposals. The previous Raptor HIP timing used plain decoding. The local targets and draft live in different model subdirectories, and the Windows desktop shell did not have the vendor BLAS libraries on PATH. Neither sibling-only lookup nor the original DLL search resolved that configuration automatically. An isolated catalog with matching files in two subdirectories now selects HIP for a synthetic transformer, verifies proposals across two successive requests, and unloads. The [paired benchmark](../scripts/gpu_bench.py) supports `--isolate-dflash` to keep the executable and GPU backend constant while requiring plain A and verified DFlash2 B.

The saved HIP server log from the earlier Python intervals run recorded 85 accepted proposals from 135 generated and a mean block length of 10.44. Its two-run median was 70.3 output tokens/s. The Raptor HIP control at 21.6 tokens/s made no proposals. The prototype also ran warm, so its prefill rate cannot be compared directly to a freshly launched executable. These historical measurements explain the comparison error. They do not establish the speed of the new build.

### Host verification

On the RX 9060 XT, Windows x64 driver `32.0.32031.5009`, compare CLI SHA-256 prefixes `b4d87a45ca21` and `7dc76a7c4c07`, with the same Blood DLL `6ffd25f33683`. The new bridge `96cc462d5ae4` exposes contiguous verification logits until the next decode. For an unconstrained target without penalties, read rows until the first mismatch. This removes two host copies totaling 24.7 MiB for 16 rows of 202,048 floats. Sampling now occurs inside the verification timer. GPU-to-host transfer and model computation still occur.

These are single-run synthetic diagnostics at 2,048 context and 202,048 vocabulary. The accepting fixture generated 513 tokens over 32 verification blocks. The rejecting fixture generated 97 tokens over 95 blocks. The target token hashes were unchanged. Use these measurements for direction only. The fixtures are much smaller than a trained transformer and include startup effects.

| Target sampling and draft outcome | Before verify ms | After verify ms | Before decode ms | After decode ms |
| --- | ---: | ---: | ---: | ---: |
| Greedy, accepted 480/480 | 165.8 | 136.0 | 419.5 | 399.9 |
| Temperature 0.6, accepted 480/480 | 160.5 | 126.5 | 458.9 | 373.9 |
| Greedy, accepted 0/1320 | 466.7 | 230.0 | 856.1 | 617.3 |
| Temperature 0.6, accepted 0/1320 | 451.6 | 240.2 | 861.9 | 632.7 |

The large vocabulary test (retired harness) also forces partial rejection. At zero and nonzero temperature and with a repeat penalty it retained 16 of 206 proposals and generated the expected alternating target tokens. Keep direct sampling restricted to independent draws. Revisit the penalty path only with an interleaved history parity test.

### What limits real target verification

Muse UD-IQ3_XXS alone, HIP F16 KV, 2,048 context, 212-token Python intervals prompt. A direct bridge probe recorded 112 greedy continuations at 21.54 tokens/s and replayed 96 positions in 16-row target batches. It advanced the prefix by 16, 8, 4, 1, 4, 8 and 16 tokens per block in separate passes. Suffixes beyond the chosen prefix were discarded. Median target time ranged from 67.96 to 70.36 ms per block. At eight retained tokens the target-only ceiling was 115.7 to 117.0 tokens/s, at four it was 58.4 to 58.9. The first prefill measured 434.9 tokens/s and the second full prefill measured 727.3. Greedy argmax matched the single-row run at 95 of 96 positions for the multi-token prefixes and 96 of 96 for one retained token. This replay fixes the prefix by construction. It excludes drafting, end-to-end sampling and UI costs, and does not establish any trained draft acceptance rate or output speed.

### Packaged build checks

After the Windows SDK search fix, the final x64 CLI hash prefix is `a8632106b68d`. The packaged HIP backend passed seven synthetic verification cases without the HIP bin directory on PATH. On the same binary and HIP backend, `--isolate-dflash` generated 96 identical synthetic tokens per request, with zero proposals in both A runs and 89 of 89 accepted in both B runs. The packaged API found a synthetic draft in a separate configured folder, retained the expected alternating target output on both requests and unloaded. Muse UD on HIP with `--plain` measured 420.4 input and 21.9 output tokens/s on the 212-token Python prompt at 2,048 context. The native window and API also passed with this target on HIP.

For the real-model regression check, compare Vulkan control `82bd2cccc2c2` at `36adc97` with this CLI on the same RX 9060 XT. Run one idle-checked ABBA block per workload with shared local history, `--candidate-cli`, `--workloads audit code`, `--ctx 16384`, `--tokens 96`, `--measure` and `--require-double`. Both arms use Q4 KV. The rates are fresh single-request medians in tokens/s excluding load.

| Model and workload | Control input | Candidate input | Control output | Candidate output |
| --- | ---: | ---: | ---: | ---: |
| Muse UD audit, no external draft | 588.25 | 586.8 | 23.35 | 23.35 |
| Muse UD code, no external draft | 557.85 | 556.35 | 23.45 | 23.45 |
| Qwen4 audit, native MTP | 2139.25 | 2079.1 | 75.85 | 75.1 |
| Qwen4 code, native MTP | 262.65 | 278.4 | 78.25 | 79.05 |

Muse kept all 52 layers on the GPU, with ordinary prompt lookup available. Both input rates fell by less than 0.3% and both output medians were unchanged. Each of the 16 requests completed 96 tokens without prompt hits, trimming or detected contention. Token and output hashes matched within each model and workload. Neither model met the 2x gate. These runs measure the ordinary routes only. Revisit trained Muse DFlash2 throughput once the exact external draft is authorized for the paired test. Check the backend, verified token counts and quality on each GPU vendor separately.

Qwen4 used `--require-mtp`, with 25 device-resident layers and 15 host-backed layers read by the GPU, 17 to 20 cache slots and no CPU layers. Each audit request proposed 48 tokens and each code request proposed 47. The audit prompt slowed by 2.8% for input and 1.0% for output. The code prompt improved by 6.0% for input and 1.0% for output. With one block and varying cache slots, keep the current MTP policy and avoid attributing the small differences to the new verifier.

## 30 December 2026 - In-process llama.cpp HIP and CUDA dispatch

On Windows x64 with the Radeon RX 9060 XT 16 GiB, driver `32.0.32031.5009`, compare the Rust CLI at `36adc97` (SHA-256 prefix `82bd2cccc2c2`) with the Blood CLI `b4d87a45ca21` and Blood DLL `6ffd25f33683`. The [vendor bridge](BLOOD.md) used llama.cpp `2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5` with HIP kernels built for gfx1200. The benchmark recorded the bridge hash `3823a5a23a0b`. A subsequent logging-only change in `c2088de48159` prevents upstream startup messages splitting the CLI measurements. Keep the raw captures outside Git.

The [paired runner](../scripts/gpu_bench.py) used separate model reports, shared local history and a repeat reason, one idle-checked ABBA block per workload, `--candidate-cli PATH --workloads audit code --ctx 16384 --tokens 96 --measure --require-double`. These are fresh single-request medians in tokens/s. Startup is excluded.

| Model and workload | Control input | Candidate input | Control output | Candidate output |
| --- | ---: | ---: | ---: | ---: |
| Muse UD audit, plain | 588.1 | 757.1 | 22.1 | 21.65 |
| Muse UD code, plain | 559.6 | 368.55 | 23.5 | 21.9 |
| Qwen4 audit, native MTP | 2082.0 | 2131.0 | 75.1 | 76.3 |
| Qwen4 code, native MTP | 272.15 | 279.4 | 77.9 | 79.4 |

Qwen4 used `--require-mtp` on Vulkan with Q4 KV in both arms. The audit and code runs proposed 48 and 47 native tokens respectively. Both arms generated 96 tokens per request, with no cache hits or contention and identical token and text hashes per workload. The small gains in this block missed the 2x gate. Keep the working native MTP route. Replicate only after a material change in placement or verification.

Muse used `--plain --candidate-backend llama-hip`. Both arms had zero cache hits and 96 generated tokens. The Vulkan control used Q4 KV and the HIP candidate F16 KV. Each backend repeated its own output exactly. Greedy outputs differed across backends after 97 common bytes on audit and 153 on code. Both the runtime and cache format changed, so the measurements cannot isolate Blood's cost. The long audit prefill improved, short code prefill regressed, and neither workload passed the 2x gate. Keep this path optional. Revisit if an independently validated cache configuration improves both lengths and output agreement.

For the four earlier rendered prompts, fresh in-process HIP runs with `--plain` at 2,048 context, temperature 0.6, seed 42, top-k 40, top-p 0.95 and min-p 0 gave the following diagnostics. Each included 96 generated tokens. The standalone reference warmed up its resident engine first. These single runs include first-use kernel costs.

| Prompt | Fresh input tok/s | Plain output tok/s |
| --- | ---: | ---: |
| Python intervals | 368.3 | 21.6 |
| TypeScript retry | 402.9 | 21.8 |
| Blue sky | 382.7 | 21.6 |
| Bread rising | 410.9 | 21.9 |

The synthetic integration test (retired harness) exercises DFlash2 proposal verification with deterministic fixtures. A matching draft accepted 31 of 31 proposals and a disagreeing draft accepted zero of 390. Both generated exactly 35 target tokens. The packaged build repeated the checks with explicit HIP at temperature 0 and automatic vendor selection at temperature 0.6. Both modes passed. A final plain Python prompt after the logging fix measured 423.6 input and 21.9 output tokens/s. These synthetic tests establish behavior only. The paired HIP study did not measure a trained DFlash2 draft. The NVIDIA build reached CUDA configuration but this host lacks nvcc and an NVIDIA GPU. Require a separate CUDA build and hardware measurements before drawing conclusions about NVIDIA.

## 30 December 2026 - Blood DFlash2 retest

Windows x64, Radeon RX 9060 XT 16 GiB, driver `32.0.32031.5009`. SHA-256 prefixes were `82bd2cccc2c2` for the Rust CLI at `36adc97`, `c4fbaaa5d298` for the [Blood build](BLOOD.md) and `9ab68ff3747c` for its library. The approved Muse UD-IQ3_XXS target used the [INT4 Q4_K DFlash2 checkpoint](../AGENTS.md) with digest prefix `f60ab6dee108`. The Qwen4 UD-Q3_K_XL shards used native MTP. No target weights were modified.

### Reference prompts

The local BloodInference mini benchmark used the same Muse target and its llama.cpp HIP server, with a Blood measurement client. The table reports medians of two repetitions after warmup, with cache reuse disabled. Each request generated 96 tokens at 2,048 context, seed 42, temperature 0.6, top-k 40, top-p 0.95 and min-p 0. DFlash2 used greedy proposals, maximum 15, no confidence cutoff.

| Prompt | Input tokens | HIP input tok/s, stock to DFlash2 | HIP output tok/s, stock to DFlash2 | Output ratio |
| --- | ---: | ---: | ---: | ---: |
| Python intervals | 212 | 553.4 to 541.8 | 21.8 to 70.3 | 3.23x |
| TypeScript retry | 226 | 588.0 to 572.8 | 21.7 to 59.4 | 2.73x |
| Blue sky | 224 | 582.9 to 402.7 | 21.8 to 43.6 | 2.01x |
| Bread rising | 229 | 566.2 to 550.8 | 21.7 to 45.3 | 2.08x |

### Short Vulkan controls

These are one-off diagnostics with the Blood CLI using the same rendered raw prompts, input lengths, 96-token limit, 2,048 context, temperature, top-k, top-p, min-p and seed as above. The backends implement their own sampler ordering. Each request started fresh with zero prompt hits and zero trimming. Plain used `--plain`. Lookup disabled DFlash and kept the normal prompt lookup policy. DFlash2 used `--dflash-sampling greedy` and had room for all 1,585 MiB of draft matrices in VRAM. The step gate can also select plain or lookup steps. Some of these generated prefixes mostly repeated the question. These are timings for high-overlap generation, with no assessment of finished code quality.

| Prompt | Plain input / output tok/s | Lookup input / output tok/s | DFlash2 input / output tok/s | DFlash2 output vs plain |
| --- | ---: | ---: | ---: | ---: |
| Python intervals | 522.7 / 23.3 | 520.6 / 59.7 | 486.0 / 57.5 | 2.47x |
| TypeScript retry | 548.5 / 23.4 | 550.0 / 27.8 | 517.5 / 25.2 | 1.08x |
| Blue sky | 548.0 / 22.6 | 546.3 / 41.5 | 513.9 / 32.6 | 1.44x |
| Bread rising | 548.9 / 22.8 | 558.3 / 45.8 | 520.1 / 27.9 | 1.22x |

Plain and lookup produced matching token hashes for each prompt. DFlash2 matched those on Python only. With `RAPTOR_DFLASH_GTT=1`, the Python prompt produced the same tokens and 85/95 accepted proposals at 450.7 input and 46.7 output tok/s. Switching the draft sampler to probabilistic with automatic placement gave 486.0 input and 30.9 output tok/s, 69/150 DFlash proposals accepted and a different sampled continuation.

### Fresh paired Vulkan workloads

Each model used a separate [benchmark](../scripts/gpu_bench.py) report with `--candidate-cli`, `--workloads audit code`, `--ctx 16384`, `--tokens 96`, `--measure`, `--require-double`, an idle check and the shared local history. One ABBA block per workload used greedy generation and no thinking. The table reports medians over each arm and the two adjacent candidate-to-control changes. Startup is excluded. No request had a prompt hit, dropped tokens or a contention flag. Some CPU compilation overlapped the trials, so small differences warrant replication.

Muse A used the original default lookup and Drive configuration. B used Blood and `--candidate-dflash`, so this comparison changes both the executable and drafting strategy. The target retained all 52 GPU layers and Q4 KV. The loader assigned 1,371 of 1,585 MiB of draft matrices to VRAM and the rest to GPU reads from system RAM. A 768 MiB allowance covered other allocations. The verifier accepted 47/151 and 43/157 DFlash proposals on audit, 24/150 and 20/120 on code. The audit inputs had 1,779 tokens and code had 179. Neither run order doubled either phase.

Qwen used `--require-mtp`. Both executables placed 25 layers in VRAM, with the GPU reading 15 from host memory and zero running on CPU. They used 20 cache slots and Q4 KV. Each audit prompt had 1,937 tokens with 48 native proposals, and each code prompt had 47 tokens with 47 native proposals. Both workloads matched across all four runs on token, text and console hashes. The audit decode gain reversed in BA.

| Workload | Input tok/s, A to B | Output tok/s, A to B | Input change AB / BA | Output change AB / BA |
| --- | ---: | ---: | ---: | ---: |
| Muse audit | 587.05 to 542.00 | 23.05 to 21.20 | -7.69% / -7.66% | -5.22% / -10.82% |
| Muse code | 559.00 to 525.35 | 23.40 to 19.60 | -6.09% / -5.95% | -17.95% / -14.53% |
| Qwen audit | 1,982.45 to 2,052.55 | 74.15 to 75.25 | +6.99% / +0.18% | +3.58% / -0.53% |
| Qwen code | 269.45 to 272.80 | 76.75 to 78.40 | +2.78% / -0.26% | +3.98% / +0.38% |

Muse audit changed from "three key data points" to "three data points". Both code candidates also changed wording and differed from one another. Their DFlash verification counts differed. The time gate can change the sequence of batch widths, so greedy hash parity needs a separate control.

### Same DFlash2 checkpoint in both arms

To investigate the changed hashes, another ABBA block used the same approved sibling beside the target in both arms. The old Vulkan loader put all draft matrices in GTT. The Blood build budgeted 1,371 MiB in VRAM, with the other 214 MiB in GTT. Draft device allocations including scratch rose from 117,304,336 to 1,555,639,312 bytes. Placement and selector code changed together. No prompt hits, trimming or contention were reported. The same 16,384 context, 96 token limit and `--require-double` applied. The gate failed.

| Workload | Input tok/s, Rust to Blood | Output tok/s, Rust to Blood | Input change AB / BA | Output change AB / BA |
| --- | ---: | ---: | ---: | ---: |
| Muse audit | 513.35 to 539.40 | 19.10 to 21.60 | +6.36% / +3.80% | +15.87% / +10.36% |
| Muse code | 498.20 to 531.90 | 18.90 to 19.95 | +6.18% / +7.35% | +5.29% / +5.82% |

All four audit token and text hashes matched the earlier DFlash2 output. Code matched within each arm and differed between arms. The original ran three draft steps through token 32, while the candidate ran five. Their text diverged on "performance trade-offs" versus "trade-offs".

A diagnostic replay forced `RAPTOR_DFLASH_GTT=1` on the Blood binary. The same 1,779-token audit prompt ran at 516.2 input and 19.1 output tok/s. The 179-token code prompt ran at 496.4 input and 18.5 output tok/s. Neither replay matched the original DFlash token hash. The first 371 audit characters matched before a heading changed. The code sample shared 167 characters before it named a different synchronization primitive. Matching weight placement alone did not fix reproducibility.

### Muse without DFlash2

A final ABBA control omitted the sibling in both arms to isolate the Blood port. All eight 96-token runs used Q4 KV, all 52 GPU layers, no cached or dropped prompt tokens and no detected contention. Each workload matched across both arms on token, text and console hashes. The 2x gate failed.

| Workload | Input tok/s, Rust to Blood | Output tok/s, Rust to Blood | Input change AB / BA | Output change AB / BA |
| --- | ---: | ---: | ---: | ---: |
| Muse audit | 588.70 to 588.35 | 23.10 to 23.10 | -0.05% / -0.07% | 0% / 0% |
| Muse code | 561.10 to 561.35 | 23.50 to 23.50 | -0.41% / +0.50% | 0% / 0% |

**Decision.** Keep Blood builds opt-in and retain the default discovery rules. For this hardware and target use prompt lookup without a draft sibling for ordinary work. The split placement improved both workloads relative to the original DFlash2 implementation, but the default without DFlash2 beat both. Greedy output differences remain an open issue when drafting. Before changing defaults, replay fixed verification widths with identical proposal schedules, compare target logits at the first divergent token and repeat both orders on an idle machine with compilation stopped.

## 30 December 2026 — In-process Blood decoding

The [Blood build](BLOOD.md) changed CPU sampling and speculative decisions while retaining RaptorLLM's Vulkan executors and shaders. The control was origin/main at `36adc97`. SHA-256 prefixes were `82bd2cccc2c2` for the control CLI, `231d7dbdff02` for the candidate CLI and `2d9bb6d9df79` for its Blood 0.0.27 library. The RX 9060 XT 16 GiB ran driver `32.0.32031.5009` on Windows x64.

Each default workload ran one ABBA block with the control first. The paired CLI runner used `--candidate-cli`, `--workloads audit code`, `--ctx 16384`, `--tokens 96`, `--measure`, idle checks, a shared history, `--require-double` and Qwen's `--require-mtp`. Both arms used seed 42, greedy sampling, no thinking and Q4 KV. All 16 requests produced 96 tokens with zero cached or dropped prompt tokens and no reported contention. Token, decoded text and stdout digests agreed within each model and workload. The rates below are medians for fresh single requests. They exclude loading, including the first 45.7 s Muse load.

| Model, workload | Input tokens | Input tok/s, control to Blood | Output tok/s, control to Blood | Input change AB / BA | Output change AB / BA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse audit | 1,779 | 584.45 to 580.60 | 22.95 to 22.05 | -0.34% / -0.98% | -6.52% / -1.31% |
| Muse code | 179 | 547.80 to 546.35 | 23.15 to 23.00 | +0.51% / -1.05% | -0.43% / -0.87% |
| Qwen audit | 1,937 | 2,031.05 to 2,039.50 | 74.40 to 73.80 | +0.46% / +0.37% | +1.52% / -3.01% |
| Qwen code | 47 | 270.45 to 273.40 | 78.75 to 79.85 | +1.90% / +0.32% | +2.32% / +0.50% |

Muse kept all 52 layers on the GPU. Qwen used its native MTP head with 25 resident expert layers and 15 GPU-executed layers backed by system RAM. No expert layers ran on the CPU. Live budgeting yielded 18 to 22 cache slots.

To isolate that variation, a second Qwen ABBA block for each workload set `--cache-ceiling 18` in both arms. All eight requests used 18 slots with the same layer placement, Q4 KV and native MTP. They produced the same tokens and text as the default runs with zero cached or dropped tokens and no reported contention. The doubling check failed again.

| Qwen, 18 slots | Input tok/s, control to Blood | Output tok/s, control to Blood | Input change AB / BA | Output change AB / BA |
| --- | ---: | ---: | ---: | ---: |
| Audit | 2,120.95 to 2,035.90 | 73.65 to 70.65 | -7.09% / -0.89% | -7.32% / -0.93% |
| Code | 276.65 to 276.50 | 77.60 to 77.70 | +1.82% / -1.91% | -0.13% / +0.39% |

A separate sampled coding smoke test used 2,048 context, 64 output tokens, temperature 0.6, top-k 40, top-p 0.95, min-p 0 and seed 42. Muse measured 543.5 input and 23.1 output tok/s with 0 of 8 lookup or Drive proposals accepted. Qwen measured 253.3 input and 71.8 output tok/s with 30 of 37 native proposals accepted. Neither run loaded an external draft.

**Keep Blood opt-in.** Neither model met the 2× gate. Muse decode regressed in both orders. One ABBA block cannot establish small gains. BloodInference's reference changes the external DFlash2 drafter on a llama.cpp HIP server. The later DFlash2 retest above uses the subsequently approved checkpoint. Revisit the port's performance after isolating CPU sampling and verification costs.

## Prefill recovery gate

The Windows RX 9060 XT release comparison used v1.6.0 (`aff375e`) and the 2.0 candidate (`9ad61de`), with the approved GGUFs at 16,384 context and 96 generated tokens. Qwen audit fell from 1,729 to 303 input tok/s with expert placement held at 25 VRAM / 15 host-visible / 0 CPU layers. In separate serialized dispatch profiles the attention-prefill count rose from 10 to 300. Muse audit fell from 533 to 457 input tok/s. Decode medians stayed within 5% in all four model/workload combinations.

In the initial CLI audit, Qwen code matched. Qwen audit and both Muse workloads differed. Muse audit also differed with drafting disabled on both versions. The previous Qwen drafting toggle changed placement and verifier memory, so it cannot isolate MTP. In a later plain API comparison of `9ad61de` with recovered tree `212b462`, Qwen audit first differed at generated token 64, where the top rank changed. Both runs had the same preceding token bytes. The gap between the top two log probabilities was 0.172 on the regressed build and 0.029 on the recovered build. Qwen code and both Muse API prompts matched all 96 generated token bytes. The CLI and API diagnostics used different request paths, so these results classify the observed API divergence separately from the initial CLI differences.

A drafting-disabled Muse CLI replay reproduced the cause on both workloads. With identical input counts, placement and Q4 KV, the recovered package matched v1.6.0 at 96 output tokens. Setting `RAPTOR_PREFILL_CHUNK=64` on the recovered build reproduced the regressed package's output bytes and generated-token hashes. This isolates prefill partitioning as the cause of the Muse CLI divergence.

The recovery candidate gives Qwen4 with GPU-executed experts and dense Vulkan their ordinary prefill batch sizes and checks request control between their bounded submissions. The fallback still slices at up to 64 tokens, including Qwen4 requests that use CPU expert layers. A synthetic Kaggle Tesla T4 check used 1,937 generated rows and 16 toy layers. It used 124 groups at 64 rows versus 16 at 512 rows and produced an exact same-tile retry after interruption at three group boundaries. Cross-tile outputs matched the experiment's numerical tolerance. This check used PyTorch on CUDA.

### Windows Radeon recovery measurements

On 30 December 2026, the RX 9060 XT with driver `32.0.32031.5009` ran one ABBA block per approved model and workload against the v1.6.0 CLI. The recovery CLI SHA-256 starts with `f009e6d5dc6e` and contains the prefill and Stop changes in `f25a6f4`. Qwen used native MTP with 25 resident expert layers, 15 host-visible layers, 38 expert cache slots, and Q4 KV in both arms. All 16 measurements were fresh, completed 96 tokens and reported no contention. The hash of generated CLI output matched across versions within each model and workload.

| Model and workload | Median input tok/s, v1.6 to recovery | Median output tok/s, v1.6 to recovery | Candidate input change, AB / BA | Candidate output change, AB / BA |
| --- | ---: | ---: | ---: | ---: |
| Qwen audit | 1,983.6 → 1,972.2 | 78.85 → 80.45 | +8.4% / −9.0% | +0.1% / +4.0% |
| Qwen code | 270.10 → 258.25 | 85.35 → 87.30 | +4.2% / −12.4% | +13.9% / −7.9% |
| Muse audit | 571.60 → 569.55 | 22.45 → 21.45 | +0.5% / −1.2% | −5.2% / −3.7% |
| Muse code | 545.55 → 564.00 | 22.95 → 23.25 | +7.0% / 0.0% | +4.0% / −1.3% |

The median prefill regression recovered on the audit workload for both models. The 5% gate failed for Qwen audit prefill, Qwen code prefill and decode, and Muse audit decode. The ordered data warrant a replication after the filesystem cache is warm. The packaged API replay using the candidate tree at `d9740ee` and v1.6.0 with drafting disabled also matched all 96 greedy token bytes per model and workload. The earlier divergence is consistent with the changed prefill partitioning in the regressed build. These comparisons do not qualify a speedup claim.

| Native Windows model | Stop acknowledgement | Prefill drain | Same-chat retry ready | Uncached retry input |
| --- | ---: | ---: | ---: | ---: |
| Muse | 5.4 ms | 64.3 ms | 67.3 ms | 7,886 tokens |
| Qwen | 7.3 ms | 3.9 ms | 10.4 ms | 8,856 tokens |

Both windows returned `COBALT` on the same-chat retry without trimming or reusing prompt tokens and completed a separate Stop during decode. Packaged CLI, API tool round trips, OpenCode Read and Edit, disconnect recovery and the short Muse → Qwen → Muse switch passed. The edited files matched the expected bytes and executed correctly. The exact-response coding fixture still fails for Qwen. A replay against both packaged servers confirmed that v1.6.0 and the recovered 2.0 candidate returned byte-for-byte identical replies with the correct number, extra formatting and an explanation. The switch test released all dedicated and shared GPU memory allocated by the server.

The 30-minute soak of the `2517777` Windows x64 package completed 19 Muse → Qwen → Muse cycles, 57 uncached long prompts and 57 streaming disconnects with immediate successful recovery. Every prompt reached the expected model on Vulkan and returned the exact reference number with zero trimming. Median wall time, including model switches, was 39.312 s for Muse at 15,533 input tokens and 14.453 s for Qwen at 15,404 input tokens. Median disconnect recovery was 437 ms for Muse and 234 ms for Qwen. All 19 unload probes measured zero process dedicated and shared GPU bytes. Host private commit above the short-switch baseline peaked at 104.7 MiB and finished 82.6 MiB above baseline, within the 512 MiB soak limit.

The checksum-verified `718f04c` Windows x64 package repeated the native desktop, CLI, API and OpenCode suite. Muse passed 31 assertions. Qwen passed 30, with the same exact-answer formatting failure as v1.6.0. Muse acknowledged Stop in 4.9 ms, drained prefill in 72.4 ms and was ready for same-chat retry in 78.1 ms. Qwen recorded 6.6, 4.7 and 9.6 ms, respectively. The short switch test again ended at zero process GPU bytes.

The same package completed a four-hour Radeon soak. It passed 456 uncached long prompts and 456 streaming disconnect recoveries with zero truncation. All 152 post-unload probes measured zero dedicated and shared GPU bytes for the server. Private commit peaked at 141.8 MiB over the short-switch baseline and ended at 140.6 MiB over baseline, within the 512 MiB limit. The run completed 304 Muse requests and 152 Qwen requests. Median long-request time was 39.446 s for Muse and 14.234 s for Qwen, including model switches. Median disconnect recovery was 437 ms and 234 ms, respectively.

The approved Muse Ora file exposed a Vulkan embedding gap. Its tokenizer table uses IQ3_XXS, which produced zero embeddings in the original shader and led to garbled text from the Windows package. The same GGUF generated coherent text through the CPU executor. A Vulkan test of nonzero IQ3_XXS rows at Ora's embedding width saw a maximum absolute error of 23.6965 before the fix. With the decoder added, single and batched embedding lookup both matched the CPU reference within 0.00001. The Radeon Vulkan release suite passed 60 tests with 19 diagnostics ignored.

The locally built Windows x64 2.0 package with the fix passed all 41 Ora assertions. The RX 9060 XT ran the exact approved file through the native window, CLI, headless API and actual OpenCode Read and Edit calls. OpenCode read the expected value and produced the exact executable file edit. The API passed 4K and 16K retrieval, parallel groups of 1, 2 and 4 clients, streaming disconnect recovery and the post-unload probe at zero GPU bytes. The desktop reported 7.6 ms to acknowledge Stop, 219.4 ms to finish the interrupted prefill and 223.4 ms until the same chat could retry. The retry returned `COBALT` with zero cached or dropped prompt tokens.

The confirmation used the GitHub Windows x64 package whose source tree matched `d9740ee`. A separate desktop process interrupted the Qwen audit block, so those rows do not qualify. Muse audit met the 5% gate in both orders, with candidate input at 584.4 and 583.7 tok/s against 584.1 and 586.7. Muse code prefill missed in the AB pair at 485.6 versus 566.9 tok/s and passed in the BA pair at 564.6 versus 562.5. The full gate remains open.

The post-soak replication used the verified Windows x64 package from tree `212b462`. All 16 rows were uncontended, used fresh input and completed 96 output tokens. Each workload's generated output hash matched across binaries. Qwen used native MTP with 37 expert cache slots in each arm. Its prefill and decode passed the 5% gate in both orders. Muse decode passed both workloads in both orders. Its reverse-order prefill missed for audit (−5.043%) and code (−19.101%).

| Model and workload | Median input tok/s, v1.6 to candidate | Median output tok/s, v1.6 to candidate | Input change, AB / BA | Output change, AB / BA |
| --- | ---: | ---: | ---: | ---: |
| Qwen audit | 2,042.85 → 2,104.15 | 84.95 → 87.15 | +5.82% / +0.34% | +4.19% / +1.04% |
| Qwen code | 254.70 → 259.75 | 90.65 → 92.45 | +3.68% / +0.35% | +3.93% / +0.11% |
| Muse audit | 564.85 → 549.90 | 23.20 → 23.20 | −0.13% / −5.04% | 0.00% / 0.00% |
| Muse code | 477.50 → 431.60 | 23.50 → 23.45 | −0.08% / −19.10% | 0.00% / −0.43% |

A separate three-block Muse replication used the same packaged binaries and produced 24 fresh, uncontended completions with exact output agreement. Audit prefill medians were 578.70 and 578.45 tok/s. Code prefill medians were 477.25 and 388.50 tok/s. Both binaries recorded audit samples near 550 and 579 tok/s and code samples near 388 and 478 tok/s. One of six audit prefill pairs missed the gate by 0.013 percentage points. Three of six code prefill pairs missed by 13.5 to 13.9 percentage points, with candidate changes of −18.5% to −18.9%. Another code pair favored the candidate by 23.5%. All 12 decode pairs cleared the recovery gate.

#### Muse clock diagnosis

Read-only AMD ADL telemetry sampled the prefill window during a separate three-block Muse code comparison of the v1.6.0 package and the `718f04c` Windows package. All 12 requests were fresh and their 96-token outputs matched. Both binaries produced samples in both clock regimes. At 95% or higher reported GPU activity, the six slower requests peaked between 1,813 and 1,873 MHz and delivered 384.7–388.4 input tok/s. The six faster requests reached 2,616–2,716 MHz and delivered 469.9–478.5 input tok/s. Reported memory clock was 2,502 MHz in both groups. The two normal-clock throughput bands followed the core clock on this card.

The [AMD Radeon Developer Panel CLI](https://gpuopen.com/manuals/rdp_manual/radeon_developer_panel_cli/) then set the same card to its Stable mode for both binaries. One instrumented ABBA block per Muse workload held the approved weights, Q4 cache, context and generation length fixed. All output bytes matched. Prefill differed by at most 0.34% in either order, and decode differed by at most 0.47%. The diagnostic restored the card's original Normal mode when it finished.

An independent run then used the existing `scripts/gpu_bench.py --require-recovery` check without sensor polling, with Stable mode set for the full comparison. Both approved models passed the 5% requirement for prefill and decode in both run orders. All 16 runs had zero prompt cache hits and recorded no contention. Each workload completed 96 output tokens with matching output hashes across binaries. Qwen used native MTP, 25 resident expert layers, 15 host-visible expert layers, 37 expert cache slots and 135,002,128 verifier bytes in both arms. The driver returned to Normal mode after the run.

| Model and workload | Median input tok/s, v1.6 to candidate | Median output tok/s, v1.6 to candidate | Input change, AB / BA | Output change, AB / BA |
| --- | ---: | ---: | ---: | ---: |
| Muse audit | 396.95 → 396.60 | 21.00 → 21.00 | −0.05% / −0.13% | 0.00% / 0.00% |
| Muse code | 389.85 → 390.25 | 21.70 → 21.70 | −0.15% / +0.36% | 0.00% / 0.00% |
| Qwen audit | 1,700.40 → 1,700.70 | 69.35 → 69.35 | −0.35% / +0.39% | 0.00% / 0.00% |
| Qwen code | 256.10 → 257.00 | 76.90 → 76.95 | +1.06% / −0.35% | 0.00% / +0.13% |

The controlled result measures the runtime difference at matched clocks. The earlier Normal-mode tests retain their misses and document the launch-to-launch variation a fresh CLI process can see. A Normal-mode ABBA replay also loaded each Muse server and warmed it with an unrelated raw completion. The subsequent code prompts were fresh, and all four completed 96 tokens with identical output. Median prefill changed from 310.01 to 310.42 ms with both servers already resident. This is a separate diagnosis of the packaged API path.

Run the benchmark once for each approved model with distinct output files and a shared local history. Use the v1.6.0 CLI for `$baseline`, the recovered package CLI for `$candidate` and the isolated first model file for `$model`. Add `--require-mtp` for Qwen.

```powershell
python -B scripts/gpu_bench.py --cli $baseline --candidate-cli $candidate --model $model `
  --gpu "AMD Radeon RX 9060 XT" --workloads audit code --ctx 16384 --tokens 96 `
  --measure --idle-timeout 300 --require-recovery --history $history --out $result
```

`--require-recovery` requires at least 95% of baseline fresh input and output tok/s in each adjacent AB and BA pair. Existing output-agreement checks still apply. Use the [package acceptance run](DESKTOP.md#windows-radeon-package-acceptance) to assess Stop and same-chat retry. Use `--require-double` in a separate comparison for the product's 2× claim. Advance to the line-number-aware lookup trial and long-context profiling once there is a measured recovery baseline.

Add `--compare-plain-to $stablePackage` to the Windows acceptance runner to compare greedy log probabilities from the v1.6.0 and candidate packaged servers with drafting disabled. The logs keep each response's prompt length, placement, first divergent token bytes and top-two margins after a shared generated prefix. These are separate diagnostic requests. A changed top rank describes the divergence at that position. The log alone cannot identify which operation changed the logits.

### Synthetic numbered tool lookup

On 30 December 2026, a Kaggle Tesla T4 test used 744 generated token IDs per fixture, six-token suffix matching and up to 16 speculative tokens. The control searched source rows with their display numbers. The trial removed the display numbers from the proposal source. A synthetic GPU target verified each prefix and emitted its own correction on rejection. All output token IDs matched the fixed target in both cases.

| Fixture | Numbered target calls | Normalized target calls | Numbered accepted / proposed | Normalized accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| Copy | 392 | 50 | 353 / 858 | 695 / 695 |
| Two edits | 394 | 63 | 351 / 858 | 682 / 712 |
| Fresh tokens | 744 | 744 | 0 / 0 | 0 / 0 |

The candidate derives separate lookup sources from numbered tool excerpts. The original excerpts remain in the prompt and its cache keys. For an ordinary greedy API request, `RAPTOR_NUMBERED_LOOKUP=1` allows up to four recent OpenCode Read results to supply proposals after a raw-source lookup miss. Both arms must use the same `RAPTOR_LOOKUP_BLOCK` verifier reservation. The trial only uses a sanitized excerpt after matching its tool call ID and checking that the displayed line range is contiguous. It needs 16 matching generated tokens and a long enough continuation in a single excerpt. The target verifies every proposal.

Run `python -B -m scripts.numbered_lookup --help` for the real-model trial. It keeps the verifier shape and solo scheduler fixed, disables native MTP in both arms to isolate lookup, and runs ABBA for each approved benchmark model. It checks full numbered-copy output, an uncached prompt after model reload, and an executable file edit through OpenCode. Hashes of generated token IDs give exact parity for the two API prompts, and the report requires a numbered-source verification in both enabled arms.

On 30 December 2026, the RX 9060 XT ran this trial using the Windows package built from the `d9740ee` source tree. Both arms reserved 128 verification rows. Qwen's first block varied between 35 and 36 expert cache slots. The matched replication capped it at 35 and recorded identical placement in both arms. All four ABBA outputs for each API fixture matched exactly within each model. Both enabled copy requests for each model verified two numbered-source spans. The fresh probes verified zero numbered-source spans and reused zero prompt tokens. All eight OpenCode edits passed the byte comparison and executable checks.

| Model | Copy median, control to numbered | Fresh median, control to numbered | OpenCode edit median, control to numbered |
| --- | ---: | ---: | ---: |
| Muse | 9.00 s → 3.19 s | 10.84 s → 10.85 s | 43.11 s → 44.63 s |
| Qwen | 3.50 s → 1.68 s | 5.22 s → 5.26 s | 10.58 s → 9.11 s |

Keep numbered lookup opt-in. The exact-copy improvement held in both orders on this fixture. The short OpenCode edit did not show a consistent improvement across models.

### Matched active-session comparison

After the numbered lookup trial, run `python -B -m scripts.slot_mtp` on the packaged Windows Radeon server at 16K context. With the approved isolated Qwen shards, it runs ABBA blocks with 1, 2 and 4 concurrent requests. Both arms attach the native head and reserve space at the same draft depth. The control suppresses slot drafting and the candidate enables it where the scheduler supports it. The current scheduler pauses native drafting during row batching or interleaved prefill. Admission includes pending prefill, so the runner also requires the requested number of rows in a measured decode forward. Drafts in a multi-request block can come from time spent decoding alone. Check the recorded KV format, expert placement and verifier bytes before comparing timings. The runner reports per-request queue time and first-text latency, and separately reports committed tokens per millisecond across the group. With `--opencode`, it also measures actual file edits and their executable checks. Use `--policy yield` for a second comparison against the current native policy.

The RX 9060 XT passed the Windows `2517777` trial at 1, 2 and 4 measured decode rows. Both arms used a 16,384-token Q4 cache, 24 resident and 16 host-backed expert layers, 32 expert cache slots and 201,859,088 verifier bytes. All 28 fresh completions matched by generated-token hash within their occupancy and prompt. All 28 OpenCode edits passed their exact and executable checks.

| Occupancy | Committed tokens/ms, control to native | Median queue time, control to native | Median first text, control to native | Median edit-group time, control to native |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.05515 → 0.06176 | 0 → 0 ms | 305 → 305 ms | 13.53 → 13.80 s |
| 2 | 0.07562 → 0.07755 | 134 → 134 ms | 594 → 563 ms | 39.55 → 39.20 s |
| 4 | 0.09457 → 0.09544 | 432 → 439 ms | 758 → 766 ms | 78.20 → 80.38 s |

Native MTP proposed 65 tokens in each enabled single-session request. It proposed zero tokens in the enabled two- and four-session groups. The small multi-session timing differences do not establish a drafting benefit. Keep the current native scheduling policy.

For long-context work, the Windows runner records first-text and full-request wall time with token usage for fresh, identical, suffix-edited and early-edited requests. Start Qwen at 32K before raising the limit for finalists. Use CLI `--prompt-file` and `RAPTOR_GPU_PROFILE=1` in separate runs for individual Vulkan pipeline totals. Serialized dispatch profiles can rank sparse indexing and expert matmuls. Exposed PCIe wait requires measuring the normal overlapping copy queue.

The Qwen package from `d9740ee` retrieved the correct number on the RX 9060 XT for all four 32K cases on 30 December. Each request received 32,306 input tokens with zero trimming. Model load preceded the requests.

| Case | First text | Full request | Reused prompt tokens |
| --- | ---: | ---: | ---: |
| Fresh | 20.259 s | 20.358 s | 0 |
| Identical | 0.104 s | 0.168 s | 32,301 |
| Suffix edit | 1.214 s | 1.283 s | 30,720 |
| Early edit | 19.693 s | 19.761 s | 0 |

The separate serialized profile measured 18.189 s of GPU dispatch time. Sparse attention took 7.729 s (42.5%), grouped expert matrix products took 2.359 s (13.0%), and index scoring, selection and pooling took 0.791 s (4.3%). Test a four-key sparse-attention tile against the default eight-key tile with the same Q4 cache and require a faster full request. The 32K fresh baseline also qualifies the bounded Qwen disk-prefix prototype for a restart trial.

An AMD Radeon GPU Profiler capture on the same Windows card used the ordinary overlapping copy queue. It recorded 84 main submissions and 47 copy submissions across 4.896 s of main-queue time. The idle intervals around 45 recorded copy-wait boundaries totalled 31.21 ms, a 0.64% upper bound on exposed copy wait in this sample. The median boundary gap was 0.639 ms and the median copy submission ran for 18.94 ms. These gaps include driver and submission delay. The capture does not retain the timeline semaphore values needed to account for each wait individually. This profile supports testing sparse attention first and gives no evidence that host KV staging would improve this request.

The `212b462` Windows x64 package ran an ABBA trial with Q4 KV, an equal verifier reservation and 32 expert cache slots. All four fresh requests evaluated 32,306 tokens without trimming. Their exact generated-token hashes matched. The four-key tile reduced full-request time from 19.651 to 16.115 s in AB and from 19.603 to 16.050 s in BA, improvements of 18.0% and 18.1%. The explicit `vk-sparse-bt4` tuner candidate uses a separate 32K benchmark prompt and retains the default profile validation for both run orders, both phases, cache precision and greedy agreement.

In a matched serialized profile of that 32K request, both tiles issued 190 sparse-attention dispatches. Their combined sparse-attention time fell from 7,728.51 to 4,322.20 ms (−44.1%). Total GPU dispatch time fell from 18,240.4 to 14,836.7 ms (−18.7%). The 24 resident and 16 host-backed expert layers, 32 cache slots, 135,002,128 verifier bytes and generated token hash matched.

At longer contexts, the same package compared eight keys with four in that order, with equal Q4 KV capacity, expert placement and generated token hashes. All eight requests returned the expected reference number with zero trimming. Warm repeats reused every input token except the final five. The tested default used 22 resident and 18 host-backed expert layers at 127,746 tokens, and 19 resident and 21 host-backed layers at 249,646 tokens. The long-context comparison contains one fresh and one repeated request per variant and context.

| Qwen input tokens | Default first text, fresh | Four-key first text, fresh | Default → four-key full time, fresh | Default → four-key full time, repeat |
| ---: | ---: | ---: | ---: | ---: |
| 127,746 | 89.934 s | 74.627 s | 90.033 → 74.724 s (−17.0%) | 0.220 → 0.228 s |
| 249,646 | 207.665 s | 174.915 s | 207.755 → 175.002 s (−15.8%) | 0.252 → 0.267 s |

The regressed `9ad61de` package previously took 271.55 and 732.32 seconds to first text on these cold prompts. The four-key tile is available as an experimental prefill setting. These measurements show a cold-context benefit and slightly longer warm repeats in the two longer cases.

The runtime tuner screened a separate 32,075-token creative prompt in ABBA order with native MTP, Q4 KV, 37 expert cache slots and 135,002,128 verifier bytes. Median prefill rose from 1,659.30 to 2,031.05 tok/s. Both arms were internally repeatable but generated different token hashes and text, so the tuner selected no profile. In a separate drafting-disabled API replay with matched placement, the first difference between tiles occurred at token 13 in both orders. The top-two log probability gap was 0.0016 with eight keys and 0.202 with four. Each tile repeated all 96 generated token bytes. The change in greedy rank exists without drafting. Keep the eight-key default. A future tile needs a full-request gain and parity on the long generation as well as the retrieval fixtures.

In the separate snapshot trial with the default eight-key tile, a 32K cold request completed in 19.603 s. The initial snapshot run completed in 20.357 s including persistence. The new server process restored 32,301 tokens, produced the same greedy token hash and completed in 0.761 s after model load. The first text arrived in 0.656 s. Editing the reference near the beginning forced zero reuse and correctly returned the replacement value. The single snapshot occupied 480,275,428 bytes (458.0 MiB). The largest increase in peak private commit from model load was 518.4 MiB during the save. Restore increased it by 408.3 MiB. A superseded prefix and a staging file are bounded by 512 MiB each during replacement.

The `718f04c` package repeated this trial after seeding a staging file with an incomplete header. It replaced the orphaned staging file with a valid snapshot and restored 32,301 tokens in 0.817 s after restart and model load, with the same generated-token hash and correct misses on edited prefixes.

A narrow Radeon comparison after the sparse-kernel result used the approved Qwen shards, a 2,048-token context, fresh 686-token retrieval requests and drafting disabled. All four Vulkan → HIP → HIP → Vulkan requests returned `7341`. The native HIP graph executor reported F16 KV and Vulkan used Q4 KV. Their respective median prefill rates were 34.75 and 1,235.75 tok/s, and decode medians were 33.35 and 49.65 tok/s on four-token responses. The observed wall times included separately measured model startup. This checks the existing short-context HIP path with its supported cache configuration. Keep Vulkan for the long-context work, where HIP also lacks the corresponding sparse path.

### Standalone Blood comparison

A separate Windows experiment compared RaptorLLM 1.5.0 with Blood 0.0.27 using llama.cpp b13815 and the original Muse and Qwen benchmark files. Each runtime reproduced its own CPU output in the paired raw-code runs. The outputs differed across runtimes. CPU decode measured 1.80 and 1.84 tok/s for Muse, and 2.30 and 7.26 tok/s for Qwen. The reference used eight CPU threads and the Radeon server was active during the CPU measurements.

In the Radeon Vulkan follow-up, the resident Muse runs kept the token embedding in VRAM on both sides. Raptor decoded at 23.10–23.45 tok/s and Blood at 7.86–8.02 tok/s. Qwen decoded at 64.90–67.25 tok/s in Raptor and 16.39–21.65 tok/s in Blood. Raptor executed 17 host-backed expert layers on the GPU while Blood used CPU buffers for experts from 16 layers. The Vulkan runs also differed in greedy output. The standalone runtime stays in its experiment worktree. The comparison documents the measured configurations, and a placement study needs equivalent expert execution.

## 28 December 2026

The baseline was v1.3.0 (`66b9c7b`). The default now uses the faster prompt search and enables single-token recycling on eligible misses. The target still verifies every proposed token. Native MTP, target expert routing, KV precision and Vulkan dispatch thresholds are unchanged.

The results below cover synthetic fixtures and archived traces. The approved Muse and Qwen files were missing. Fresh model throughput, output agreement and native Qwen MTP still need verification. The evidence does not establish a 2× speedup.

### Prompt lookup

[Prompt lookup](../crates/raptor-engine/src/lookup.rs) searches up to 32,768 tokens in reverse. A single scan checks the shared three-token ending, skipping chunks of 64 without the final token. It preserves the most recent match in the highest available tier (six, four, then three tokens). The [reference tests](../crates/raptor-engine/src/lookup/recency.rs) matched the previous function on 131,068 binary sequence and cap combinations plus chunk, window and overlap boundaries.

The first scalar implementation regressed on edits. The chunk filter fixed that. In a Windows CPU release rerun after other builds finished, five ABBA blocks gave these median times per lookup.

| Synthetic input | Original | Current |
| --- | ---: | ---: |
| 16,384-token miss | 33,867.0 ns | 1,675.3 ns |
| 8,192-token repeated passage | 4,660.7 ns | 713.3 ns |
| One repeated token | 79.7 ns | 92.1 ns |

Keep the scan. The largest saving was about 32 microseconds per lookup. The repeated-token regression was about 12 ns. Revisit if common-token workloads regress at request scale.

After removing the research code, all 13 lookup checks passed in the CPU release build. A timing rerun during concurrent compilation confirmed the direction on the long miss (45,073.2 → 1,955.0 ns), edit (6,089.3 → 1,154.3 ns) and single repeated token (99.4 → 102.5 ns). Use the quieter run above for absolute timings.

### Single-token recycling

Leave `RAPTOR_RECYCLE_MISS` unset or set it to `1` for the default. Use `0` before startup to disable the fallback. An eligible solo greedy request can propose one token after a lookup miss if the last token has the same successor in three consecutive observations. Only committed history counts. A conflicting transition or table collision resets the count. The 1,024-entry table uses 12 KiB of payload and resets on context shift. Existing matches, dedicated drafters and ranked lookup take precedence. The usual cost gate can decline a proposal.

In a simulated 2,048-token replay, repeated pairs needed 1,110 target calls versus 2,026 without recycling, with 2,180 rows in either case. A copied passage with one edit needed 261 versus 262 calls. Random IDs and cyclic records saw no reduction.

On a Radeon RX 9060 XT (15.92 GiB, driver 32.0.32031.5009, Windows Vulkan), the [synthetic request tests](../crates/raptor-engine/tests/cpu_synth.rs) exercised acceptance, rejection, rollback, corrections and conflicting observations across a page boundary. They compared token IDs, text and termination to plain greedy output. The matrix also covered sampling, log probabilities, short limits and repeated requests against one loaded target.

The uninstrumented comparison uses eight fresh processes in OFF–ON–ON–OFF then ON–OFF–OFF–ON order. Each of the 512 request pairs passed output checks. Each cell below sums the decoder's measured milliseconds on 32 requests per arm. The control has ordinary recency lookup enabled and recycling explicitly disabled. The small synthetic model predicts the next integer. These sums cannot predict Muse throughput.

| Fixture | Off ms | Default ms | Recycled proposals accepted | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Consistently correct | 87.101 | 60.460 | 216/216 | Faster in 4/4 adjacent pairs |
| Consistently wrong | 84.391 | 88.699 | 0/54 | Slower in 4/4 pairs |
| Alternating right and wrong | 82.758 | 78.340 | 48/99 | Faster in 3/4 pairs |
| Conflicting evidence | 87.146 | 82.477 | 0/0 | No recycling activity |
| Copied passage | 29.036 | 26.855 | 0/0 | Ordinary lookup accepted 476 drafts in the default arm |
| Short output limit | 15.220 | 12.999 | 21/21 | 1–8 output tokens |
| Log probabilities | 81.877 | 83.712 | 0/0 | Ineligible |
| Seeded sampling | 81.357 | 82.317 | 0/0 | Ineligible |

The control and default summed to 548.886 and 515.860 ms on this artificial mixture. One of the four adjacent pairs regressed. Even inactive cases vary, so do not treat this as a speed qualification.

Keep recycling enabled with the existing cost gate. An extra rule to stop after the first rejection reduced diagnostic rejections from 19 to 14. A faulty test assumed every copied passage would trigger a draft, invalidating five of eight timing processes. The test now permits the gate to decline an exact match. We discarded the timing block and removed the extra rule. Retry only with a workload that recovers from an early wrong guess.

A follow-up with tracing passed all 192 output comparisons (64 each on default Q4, Q4 with recycling off and Q8). The three runs saw 4, 0 and 116 recycled verifications. Timing was unstable. These counts do not establish a cache effect.

**Separate precision failure** · The existing CPU-versus-Vulkan synthetic suite passed 12 and failed 10 comparisons with default Q4. Turning recycling off reproduced the same ten failures and numerical errors. Q8 passed all 22. The affected cases were Canvas, Gemma 2, Gemma 4 MoE, LFM2 MoE, Mistral 3 and its mask drafting check, MiniCPM5 MoE, Nanbeige, OLMo 2 and Spark. These fixtures directly compare executor results. Keep the default KV precision and existing tolerances unchanged. Investigate the quantization differences separately. A Q8 pass does not clear Q4.

### Changes excluded from the engine

The tests below were exploratory. Their prototypes were removed after measurement. The results describe the research build based on the same baseline.

* **Breadth-first recycling** used 15,169 proposals versus 154 for recency on repeated pairs. A single edit needed 442 simulated target calls versus 262. The replay used seed 42, 2,048 prompt IDs, 2,048 continuation IDs and depth seven. Reconsider only if the design protects long matches and pays for off-path rows.
* **Tree attention** passed independent ancestor-mask checks at 16 and 32 rows on a Kaggle T4. On the RX 9060 XT, synthetic Q4, Q8 and K8/V4 paths matched 600/600 greedy readouts against serial dense attention. Committing 1, 3 or 6 rows from a 32-row tree and perturbing discarded branches matched clean KV and continuation output bit for bit in 18/18 cases. These were prescribed paths. Integration still needs model-driven branch selection, complete state rollback, scratch measurements and faster full requests with equivalent output.
* **Dispatch changes** lacked a full-step crossover. One 6,656-square IQ3_XXS projection took 96.4, 104.9, 133.2, 194.1, 184.0 and 198.5 microseconds at 1, 4, 8, 9, 16 and 32 rows. The existing switch to cooperative matrices occurs at nine rows. Revisit with multiple layers and measured end-to-end costs.

### Expert-aware branch pruning

The second Kaggle T4 study finished. Across nine synthetic settings (seed 391, 512 trees per setting, 31 rows, four layers, eight active experts of 128), the change in expected path length ranged from −0.0082 to +0.0014 rows. A local grouped projection with a cap of 20 experts retained 11 rows for either policy. Expert weighting helped Q3_K (245.9 → 216.1 µs), hurt IQ3_S (171.9 → 175.5 µs) and hurt Q4_K (177.5 → 188.2 µs). These measurements exclude selection and transfer costs.

Archived Qwen4 serial routes showed how often a cap could fit across all host-backed layers 25–39. With an anchor plus three rows, a 20-expert cap fit 0/252 audit windows and 5/252 code windows. We then used historical routes to estimate synthetic siblings and evaluated four seeds with 129 overlapping windows per workload per seed. The soft penalty was fitted on a separate agent trace. Each column reports expected path rows excluding the anchor and the count over budget out of 516 scenarios.

| Ranking with historical routes | Audit expected rows / over budget | Code expected rows / over budget |
| --- | ---: | ---: |
| Four-row limit | 1.5903 / 0 of 516 | 1.5903 / 0 of 516 |
| Probability | 1.7807 / 200 | 1.8667 / 226 |
| Full expert weighting | 1.7734 / 236 | 1.8637 / 247 |
| Soft weighting | 1.7829 / 207 | 1.8722 / 229 |
| Protected highest-probability chain | 1.6677 / 191 | 1.7544 / 222 |

Expected rows exclude the anchor. Over budget means at least one of layers 25–39 exceeded the archived 34 or 35 slots. Full weighting lost on path length, added IDs and overshoot on both workloads. Soft weighting increased both ID demand and overshoot. Protecting a chain reduced overshoot at a path-length cost. With exact future routes, soft weighting still violated the existing pre-deduplication reservation on 411/516 and 488/516 scenarios.

**Decision** · Rule out these history-based ranking policies for the present engine. Keep the conservative reservation and every target expert. Reopen only with a cheap predictor of actual sibling routes, a safe reservation and measured wall time per correct committed token. Meeting the reservation alone does not establish a win.

### Saved comparisons and benchmark checks

* [Trace comparison](../crates/raptor-app/src/desktop/runs.rs) pins two saved run IDs across sorting and paging. It compares prefill, decode, TTFT, cache counts and draft costs and suppresses deltas under mismatched conditions. The original 64-row browser fixture tested the v1.3.0 browser implementation. The native desktop now provides this comparison under **Performance**.
* [Benchmark harness](../scripts/gpu_bench.py) now labels workload regime and overlap and adds prose. Complete solo traces report accepted per step, accepted/ms and committed/ms using summed whole-step time. The initial token belongs to prefill. End markers need not emit a token. A terminal trace with a proposal but no verification originally passed the recycling activity check. The regression test reproduced the false positive. The check now uses verified counts. Compare `--step-trace` diagnostic runs separately from uninstrumented speed gates.
* [Placement calibration](../scripts/tune_placement.py) now holds the existing cross-worktree reservation and clears inherited `RAPTOR_*` and `RAPTOR_*` settings before applying trial overrides. The script continues to write a recommendation only.

### Historical verification of the v1.3.0 browser build after removing the prototypes

The final Windows x64 test build used the locked dependencies and the rebuilt frontend. The CLI and desktop hashes matched the extracted ZIP. In an isolated CPU session the CLI hardware check ran and the desktop returned HTTP 200 for `/health`, `/`, `/ui` and `/v1/raptor/status`. Both pages matched their source assets. The notice generator reported four dependencies without separate license files.

| Local test artifact | SHA-256 |
| --- | --- |
| RaptorLLM-Windows-x64.zip | `5b8369f3c7c397415046192dc2eb802f1b1515f5f1c64026634878837455e6ae` |
| RaptorLLM.exe | `d109a7b2cf13a92bc6b88f1c710e479cc5d8358d319f5903370c98f8e40ff542` |
| raptor-cli.exe | `714fef3fb89435c716cd9e6b1eef62f099b751db383c9e112407bcefdaf04df9` |

Rust formatting, workspace Clippy and both no-default-feature checks passed. The engine-only check emitted 15 warnings. The CPU engine library reported 111 passed and 25 ignored. CPU synthetic integration reported 21 passed. The default-feature lookup filter passed 12 tests, overlapping the CPU suite. The server telemetry filter passed 4 tests. All 39 frontend and 51 Python tests passed. GPU access was disabled for this final build check. Earlier Vulkan findings remain separate, including the ten Q4 discrepancies. Model-dependent tests that exit early provide no coverage of the missing weights.

## Earlier results worth preserving

| Previous trial | Result and decision | Revisit only when |
| --- | --- | --- |
| [Ranked suffix lookup](DRIVE-COST.md), Muse | Exact edit fell from 87.00 to 70.35 tok/s. Fresh audit stayed at 23.70. Keep recency. | A new ranker protects the longest recent chain and wins on separate fresh cases. |
| [Wide 256-row lookup](DECODE-RX9060XT.md) | Docstring edit gained 2.50× Muse and 3.12× Qwen. Rename gained 1.71× and 1.50×. Leave opt-in for high overlap. | The workload or reservation changes. Score fresh tasks separately. |
| [Native Qwen depth](DRIVE-COST.md) | Depth three with 24 slots gave 56.95 code tok/s versus 80.40 at 32. Smaller fill counts concealed host bypass. | Compare equal placement and actual union demand. |
| [Host staging](RDNA4-PLACEMENT.md) | Bypass improved decode 78.1 → 81.8 but prefill fell 1,602.2 → 1,249.1. Keep the staged default. | Matched ABBA measurements improve both phases. |
| [Dense cooperative matrices](GPU-TESTING.md) | Large batches accelerated prefill. Dense decode stayed near 23 tok/s in the recorded trial. | A small-batch run proves the selected pipeline and time crossover. |
| [Cache precision](KV-COMPARISON.md) | Q4 reduced packed KV space 44.4% vs Q8 with pooled PPL change +0.28%. The Qwen code slice changed +0.74%. Preserve tested precision. | New quality evidence covers both models and long contexts. |
| [Fresh paired tuning](INFERENCE-TUNING.md) | Candidate audit/code output was 23.60/23.55 for Muse and 82.25/84.75 for Qwen. Both missed 2×. | An independent change can improve prefill and decode without output drift. |
| [Strict answer check](DRIVE-COST.md) | Qwen returned the same incorrect single-number answer on control and candidate. Digest agreement alone did not ensure correctness. | Rerun the task with an explicit expected-answer check. |

## Reproduction and duplicate detection

Run the CPU lookup reference and timing tests in a release build. Keep the filter in place to avoid unrelated ignored tests.

```powershell
cargo test --locked --release -p raptor-engine --lib lookup:: -- --include-ignored --nocapture --test-threads=1
python -B -m unittest scripts.test_gpu_bench scripts.test_tune_placement scripts.test_runtime scripts.test_drafters scripts.test_drive_training scripts.test_decode_study
```

On an exclusive Vulkan device with isolated settings and no inherited model or draft overrides, run the two synthetic tests below. Repeat the matrix alone with `RAPTOR_RECYCLE_MISS=0` for the control. Omit step tracing for timing runs of the matrix.

```powershell
$env:RAPTOR_DRAFT = 'off'
$env:RAPTOR_DFLASH = '0'
$env:RAPTOR_STEP_TRACE = '1'
cargo test --locked --release -p raptor-engine --test cpu_synth vk_recycling_default_matches_plain_greedy -- --ignored --exact --nocapture --test-threads=1
cargo test --locked --release -p raptor-engine --test cpu_synth vk_recycling_request_matrix -- --ignored --exact --nocapture --test-threads=1
```

For real-model checks use the [approved files and release procedure](../AGENTS.md). Set `$baseline` and `$candidate` to the two release CLIs, `$gpu` to the device selector, `$driver` to the driver version and `$model` to the validated GGUF or first shard. Use a new `$output` path per model. Set `$extra = @()` for Muse and `$extra = @('--require-mtp')` for Qwen.

```powershell
python -B scripts/gpu_bench.py --cli $baseline --candidate-cli $candidate --gpu $gpu --driver $driver --model $model --workloads audit code --ctx 16384 --tokens 96 --measure --idle-timeout 360 --blocks 3 --require-double --history $history --out $output @extra
```

For a separate Muse diagnostic use the candidate CLI alone with `--trial recycle-miss` and omit `--require-double`. The trial sets recycling to `0` for A and `1` for B, enables step tracing and checks `runtime.recycling`. Zero verified recycled candidates makes the workload inconclusive and fails the check. Use uninstrumented runs for throughput comparisons.

Set `$history` to a dedicated local JSONL file shared across trials. Supply `--history $history` alongside a fresh `--out` report name. The harness logs a start and a final status with per-arm medians, failed checks or an interruption type. A matching completed run stops before generation. Use `--repeat-reason "new cooling configuration"` to record why a repeat is useful. Interrupted runs can be retried with fresh output paths. Without `--history`, existing workflows stay unchanged.

The fingerprint includes executable hashes, device and supplied driver, model and shard names and sizes, trial settings, prompt hashes, sampling options, blocks and context. Identical filenames and sizes cannot prove identical weights. Record the approved revision and actual placement in the study. A passed run satisfies the checks requested for that run only. The 2× claim needs both phases of both workloads for both models in both run orders, with native MTP on Qwen.
