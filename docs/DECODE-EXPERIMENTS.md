# Decode experiment log

Check this log before repeating a trial. For each new result record the date, code or binary identity, control, changed variable, workload, output checks, timing, decision and reason to retry. Keep raw traces local.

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
