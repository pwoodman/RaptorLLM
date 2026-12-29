# RX 9060 XT inference and Drive study

## Scope and baseline

The reference is the Radeon optimization worktree's tested source on top of `a433dd8`. The CLI control was rebuilt from those inputs before editing. The desktop control comes from its verified portable package. The working checkout and other worktrees were left unchanged. The engine, server, shaders, example trainer, frontend, tests and validation tools for that baseline came from the Radeon worktree. The worktree's local inputs list and task-only patch are in the build directory. No pack or application was installed.

## Implementation

- The RDNA 4 decode path dispatches dedicated single-token IQ3_S and Q4_K matvec shaders with speculative decoding enabled. IQ3_S handles alternating two-byte alignment, stages the grid once and decodes groups of four signed codes. Q4_K reads one packed scale header and two data vectors per lane. Four-byte offsets without 16-byte alignment retain the general kernel. Both preserve 32-lane reduction order, half-block partial sums and Q8 activation scales. Dense integer prefill also uses supported cooperative matrices on short partial tiles above eight rows, subject to the existing matvec dispatch preferences. Use `RAPTOR_VK_SINGLE=0` to exercise the general path.
- A live Qwen text sequence can keep one extra host copy of the recurrent state and token prefix. A prompt with at least 2,048 new tokens before its last assistant marker takes the extra snapshot on a native prefill boundary at least 256 tokens before that marker. Exact repeats retain the later snapshot. An edit can reuse the earlier one only if all of its tokens match. The checkpoint travels with neither parked conversations nor concurrent slots. Image resets, scratch evaluation and cache invalidation discard it. The existing `RAPTOR_NO_LINEAR_SNAP` switch applies.
- Cache fills iterate through adjacent chunks of one expert before moving to another, overlap gate/up and down reads and limit work for small tensors. The automatic RDNA 4 placement planner prefers later experts when layer sizes tie. This preserves the byte budget, tier counts and cache capacity at any given budget. Routing, quantization, context reservations and KV precision stay unchanged.
- The batcher reuses per-step storage and finishes additional short pending prompts only inside the remaining native chunk budget. It checks a 50 ms elapsed-time threshold before starting another prompt. A kernel already started can take longer. Overlapping Qwen requests defer their drafter warmup until a solo step can supply a fresh hidden row. Interleaved tokens still use target inference.

## Reproduction

Run the build and packaging commands in the project guide. Extract the archive to a clean portable folder. With the two approved model snapshots available locally, run the following commands from the worktree root.

```powershell
python -B scripts/validate_windows.py --folder target/portable --gpu "9060 XT" --out target/quality --contexts 16384 --clients 1 2 4 8 --batch-tokens 64
cargo build --locked --release -p raptor-app --example drive_train
python -B scripts/drive_training.py --out target/study --models $qwen $muse --tokens 48 --gpu "9060 XT" --driver $driver --require-goal
python -B scripts/drive_training.py --out target/study --rescore --require-goal
```

Use validated, isolated model paths for the training command. Supply the first Qwen shard alongside the second. Use the GPU benchmark with separate output names per workload suite and model.

```powershell
python -B scripts/gpu_bench.py --cli $baseline --candidate-cli $candidate --model $model --driver $driver --gpu "9060 XT" --workloads audit code --ctx 16384 --tokens 96 --measure --idle-timeout 360 --require-double --out $output
```

Append `--require-mtp` for Qwen. To profile kernels, use `--workloads code --kernel-profile` and remove `--require-double`. Profiling serializes dispatches. Keep those timings separate from unprofiled requests. The benchmark uses the idle timeout to wait for the cross-worktree GPU reservation as well. The trainer accepts `--reservation-timeout 3600` to wait up to an hour for that reservation. Neither tool removes a lock held by another process. The benchmark returns 1 on a missed doubling target. The trainer and independent scorer return 2 when a domain misses its evidence threshold.

## Drive evaluation design

The [additional tasks](../scripts/drive_families.txt) use sections for domain and split. Each line contains an operation identifier, prompt and optional exact answer, separated by vertical bars. The original training and development families remain pinned. Both previous held-out sets are retired. The larger bundle contains 91 training prompts in 73 families, 40 development prompts in 40 families and 415 new held-out tasks. The development set supplies ten cases per domain for the existing one-to-five-token replay and rule selection. Each model generates its own continuations. Freeze the selected pack before the first test case.

The held-out tasks cover 110 code, 105 CLI, 100 agent and 100 website cases. There are 130 explicit answer checks, including 100 JSON objects. All cases compare token and text hashes across rotated off, existing rules and experimental rules. Generated commands, code and actions are never executed. Agreement cannot establish semantic correctness on the remaining cases. The nominal family count measures curated tasks, which may still be correlated by language, prompt format or skill. The gate requires 100 proposed tokens per domain, 20% reach, 90% acceptance and one-sided family bootstrap bounds, retained volume and reach, matching outputs and no failed checks. The pack stays local.

## Release measurements

The Radeon RX 9060 XT had 15.92 GiB of VRAM with driver 32.0.32031.5009, on a Ryzen 7 3800X system. All model loads used the approved, size-checked files in isolated directories. Muse placed all 52 layers on the GPU. Qwen kept 25 expert layers in VRAM and cached GPU reads from system memory for the other 15. No experts ran on the CPU. Both models used Q4 KV. Qwen used its own MTP head on every CLI comparison.

### Fresh single requests

Each row is one control, candidate, candidate, control sequence. Rates are medians in tokens per second with a 16,384-token context, seed 42, greedy sampling and 96 output tokens. Input excludes loading. All 16 requests used zero cached tokens, dropped zero tokens and matched their workload's control output hash and token counts. The idle monitor flagged no contention.

| Model | Task | Input tokens | Input control | Input candidate | Output control | Output candidate |
|---|---|---:|---:|---:|---:|---:|
| Muse | audit | 1779 | 551.20 | 564.85 | 23.50 | 23.60 |
| Muse | code | 179 | 430.90 | 432.35 | 23.45 | 23.55 |
| Qwen | audit | 1937 | 1,995.60 | 2,080.95 | 80.55 | 82.25 |
| Qwen | code | 47 | 253.55 | 259.20 | 80.50 | 84.75 |

Neither model met the twofold goal. A single block gives no reliable confidence interval. Muse code input measured 386.6 to 476.6 in the first order and 475.2 to 388.1 in reverse. The Qwen audit control had 31 cache slots on the first pass and 32 on the second. Both candidates had 32. The short code prompts have different lengths across models because of their tokenizers and templates.

### GPU time and transfers

The separate serialized code profiles counted the same number of decode dispatches in both builds. IQ3_S includes the candidate's remaining 120 general dispatches per run. The timings below are medians of two summed dispatch times per build.

| Muse path | Calls per request | Control ms | Candidate ms | Reduction |
|---|---:|---:|---:|---:|
| IQ3_S | 11,402 | 1,692.00 | 1,686.82 | 0.3% |
| Q4_K | 20,024 | 1,620.92 | 1,580.32 | 2.5% |

IQ3_S was slower in one order. Its small difference is inconclusive. Q4_K was faster in both orders.

At 32 slots the unprofiled Qwen code run went from 8,315 hits and 3,925 misses to 8,596 hits and 3,644 misses in both orders. Fills fell from 6,687,948,800 to 6,209,142,784 bytes, a 7.2% reduction. The equal-capacity audit comparison fell from 4,132 to 3,872 misses. Across the separate profiles cache capacity varied from 30 to 32. Comparing only the two 32-slot profiles, 1,576 fill dispatches took 277.18 ms in the control and 261.02 ms in the candidate, or 19.1% and 18.2% of profiled GPU time. The placement and shader changes were measured together. Other routing distributions may favor different layers.

### Qwen desktop prefix reuse

The 16K test sent 15,922 input tokens and received four output tokens. Both builds returned the same answer on each corresponding request. Changing the early key produced the new answer. The table shows the first sweep including desktop request overhead. In the reverse order the corresponding suffix times were 9.797 and 1.281 seconds. All four cached token counts repeated exactly.

| Request | Control cached | Candidate cached | Control seconds | Candidate seconds |
|---|---:|---:|---:|---:|
| Fresh | 0 | 0 | 9.359 | 9.453 |
| Repeat | 15,917 | 15,917 | 0.172 | 0.172 |
| Suffix edit | 0 | 14,336 | 9.703 | 1.282 |
| Early edit | 0 | 0 | 9.782 | 10.062 |

The extra copy trades host memory and export time for suffix reuse. Edits before the checkpoint still require recomputation.

### Continuous batching

Each model ran in candidate then control order and again in control then candidate order. The control desktop matched the published Radeon measurement hash. The short test times the full group of client-specific answers. The sustained test synchronizes arrivals and counts 64 generated tokens per client over wall time, including queueing and prefill. Muse reused 144 or 176 prompt tokens per client with identical cache counts across builds. Qwen reused zero. These desktop measurements are separate from the fresh CLI numbers above.

| Model | Clients | Short control s | Short candidate s | Sustained control tokens/s | Sustained candidate tokens/s |
|---|---:|---:|---:|---:|---:|
| Muse | 1 | 1.328 | 0.227 | 22.49 | 22.48 |
| Muse | 2 | 2.500 | 0.391 | 38.35 | 38.56 |
| Muse | 4 | 4.773 | 0.734 | 60.66 | 60.28 |
| Muse | 8 | 9.461 | 1.422 | 80.55 | 80.58 |
| Qwen | 1 | 0.523 | 0.546 | 47.88 | 47.60 |
| Qwen | 2 | 0.820 | 0.821 | 61.13 | 62.16 |
| Qwen | 4 | 1.625 | 1.531 | 64.85 | 67.50 |
| Qwen | 8 | 2.750 | 2.758 | 61.10 | 61.55 |

The table reports medians. All isolated markers, disconnect recovery and unload checks passed. Muse benefited from short prefill, while sustained throughput was essentially flat at eight clients and slightly down at four. Qwen at four improved from 63.94 to 66.70 and from 65.76 to 68.31 tokens/s. At eight it fell from 62.77 to 62.02 and rose from 59.43 to 61.09. Short Qwen latency also varied by order. The changes do not establish a sustained eight-client speedup. Qwen continues to split rows into groups bounded by the smallest expert cache and the number of routed experts per row.

### Build verification

The selected test suites passed 121 engine tests, 57 Vulkan tests, 104 server tests, 35 frontend tests and 41 Python tests. Ignored and filtered tests are excluded. The full workspace CI matrix was outside this run. Both release binaries matched their extracted ZIP copies. Portable hardware enumeration, embedded pages, health and status endpoints, CLI generation, desktop chat and unload ran successfully. The full packaged checks passed 40/40 for Muse and 39/40 for Qwen. Qwen returned the correct value 30 with Markdown and an explanation on both the control and candidate. That violates the single-number assertion, which remains strict.

| Artifact | SHA-256 |
|---|---|
| Control CLI | `b19ef69a0a993db5427ccbe3d0ef77bea21591b59c3cc367cd13f3686b928ebe` |
| Control desktop | `e61b7b7ffb1dda794f07ef93cd5d89d9a96f57bd99794b8c26ee5376bf9d3514` |
| Candidate CLI | `3ecda47bfed7233717d46e15fcf90e1b1bfaa14c67a398ede4b2c7d2a976d674` |
| Candidate desktop | `b2e20ccd55796626bbd219c4dc2e891779e4e8ee985fc2f94ea477e4831cbd48` |
| Portable ZIP | `3263c93b5629ebf021d010964496eafd5d07100cec148a5904aaea14b05b86e6` |
| Drive trainer | `ec9a1d3fdb7805213a0a7d6b16ec6e6ee356c6bcacfa0c266c288e6bfb63a720` |

## Drive results

The 48-token cap and greedy decoding were fixed across all three arms. Training and the separate rescore both returned 2 for the qualification gate. Neither pack was promoted. All 2,490 runs completed on Vulkan. For each of the 830 model and task combinations, both rule sets reproduced the token and text hashes of generation with Drive disabled. The same explicit checks failed in all three arms.

| Model | Domain | Existing accepted / proposed | Experimental accepted / proposed | Tasks reached | Checks passed | Lower 95% token / mean |
|---|---|---:|---:|---:|---:|---:|
| Muse | Code | 29 / 206 | 19 / 56 | 37 / 110 | 4 / 5 | 22.9% / 16.7% |
| Muse | Agent | 0 / 0 | 31 / 52 | 26 / 100 | 67 / 100 | 39.4% / 24.7% |
| Muse | CLI | 0 / 10 | 8 / 21 | 11 / 105 | 5 / 5 | 23.5% / 15.0% |
| Muse | Website | 0 / 110 | 596 / 641 | 71 / 100 | 17 / 20 | 90.7% / 80.1% |
| Qwen | Code | 0 / 2 | 4 / 5 | 5 / 110 | 1 / 5 | 40.0% / 40.0% |
| Qwen | Agent | 0 / 0 | 19 / 22 | 10 / 100 | 50 / 100 | 66.7% / 63.0% |
| Qwen | CLI | 0 / 0 | 3 / 3 | 2 / 105 | 3 / 5 | 0.0% / 0.0% |
| Qwen | Website | 0 / 0 | 7 / 8 | 7 / 100 | 2 / 20 | 62.5% / 60.0% |

Muse accepted 654 of 770 proposals (84.9%) across 145 of 415 tasks. Website cases dominated the result. Their 93.0% token acceptance masks a mean of 86.0% across reached tasks, with three failed checks. Muse code accepted ten fewer tokens than the existing rules. Qwen accepted 33 of 38 proposals (86.8%) across 24 of 415 tasks. Each Qwen domain was short by 78 to 97 proposals even before evaluating precision. Three CLI acceptances give too little evidence for a meaningful lower bound. The earlier samples were collected on different prompts and are excluded from these totals.

Strict checks passed on 93 of 130 Muse and 56 of 130 Qwen tasks. Among the failed checks, three Muse and ten Qwen outputs reached the token cap. The hashes alone cannot distinguish reasoning, formatting and truncation errors. Future training should use new families, keep this test set retired from training and collect more proposals outside the concentrated website results.

## Local evidence

The evidence archive includes the reference inputs patch against `a433dd87f44d8d7699af12b0552e82a9aa6d1822`, followed by the task patch against reference tree `e2fbf6c2bf1dcde53ddc9d9d9927be29b916777d`. Apply them in that order on a clean base. The source manifest records file digests. The observations include CLI runs, kernel counters and desktop measurements. The study folder holds the split, frozen configurations, scores and per-arm observations, with Qwen in `model-0` and Muse in `model-1`. The archive excludes model weights and experimental packs.
