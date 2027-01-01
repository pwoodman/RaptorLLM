# Qwen4 expert placement study on the RX 9060 XT

Keep the current dynamic cache. Test a larger cache per host-backed layer with native MTP before changing GPU placement. This study measures expert loads during ordinary decode. It does not establish a throughput improvement.

[Betelgeuse's placement study](https://github.com/Betelgeuse-AI/Betelgeuse/blob/75127080058ba4963f883b6c3615f975b8818a90/research/qwen4/route-pipeline.md) combines calibrated resident experts with shared dynamic banks, pinned backing and overlapping copies. Their [replay tool](https://github.com/Betelgeuse-AI/Betelgeuse/blob/75127080058ba4963f883b6c3615f975b8818a90/scripts/qwen4/replay-placement.cpp) motivated two smaller experiments on Vulkan. Both keep all eight routed experts. Neither implements CUDA virtual memory or pools slots across layers.

## Offline Blood replay

The [Blood trace tool](../scripts/expert_blood/main.blood) computes cache priorities, chooses pinned slots and replays dynamic or shared banks. Both [profile](../scripts/expert_profile.py) and [replay](../scripts/expert_replay.py) accept its executable through `--blood`. Python still validates the input files and writes the same comma-separated results. Without the flag the scripts use the Python reference. The tool runs once per study input and receives the selected traces over standard input as JSON. It holds those traces in memory and never loads a model or uses a GPU.

With the [Blood toolchain](BLOOD.md#build-on-windows-x64) available, run these commands from the checkout root. The tests create synthetic traces. The last two commands assume separate 40-layer calibration and evaluation traces in `target`.

```powershell
New-Item -ItemType Directory -Force target | Out-Null
Push-Location scripts/expert_blood
blood check
blood lint
blood test --engine native
blood build -o ../../target/experts.exe
Pop-Location
python -m unittest scripts.test_expert_replay scripts.test_decode_study
python scripts/expert_profile.py target/train.txt --layers 40 --slots 60 --span 16 --blood target/experts.exe
python scripts/expert_replay.py target/train.txt target/test.txt --layers 40 --slots 32 --pins 4 --bank 8 --blood target/experts.exe
```

## Live counters

The existing local CLI reported 25 resident and 15 host-backed layers. Setting `RAPTOR_QWEN4_GTT_EXPERTS_MB=6656` for the child process put 24 layers in VRAM and 16 in host memory. All expert computation stayed on the GPU. The new placement adds 416 MiB of host weights and another potential prefill staging copy. Expert payload includes resident and cached weights only. Each host layer has 256 experts totalling 416 MiB. Compute the payload as resident MiB plus host layers times slots times 1.625 MiB.

| Request | Resident / host | Slots per host layer | Expert payload MiB | GPU misses through step 224 | Replayed misses over 255 steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Audit | 25 / 15 | 34 | 9980.75 | 8215 | 9615 |
| Audit | 24 / 16 | 46 | 9932.00 | 6802 | 7948 |
| Code | 25 / 15 | 35 | 10005.125 | 7263 | 8329 |
| Code | 24 / 16 | 47 | 9958.00 | 5731 | 6558 |

The GPU reported 17.2% and 21.1% fewer misses at the last common counter sample. Routing traces matched byte for byte across placements for each workload. The first output token comes from prefill. Each 256-token answer produced 255 complete decode steps with counters every 32 steps. Replaying the indicated layer sets matched all seven cumulative miss counts on each of the five original captures, including calibration. The larger cache can still lose time to extra layer transfers and dispatches.

The existing local executable and the published source differ. These captures use layers 25 through 39 for the original cache and 24 through 39 for the trial, based on tensor sizes, placement order and counter agreement. The [later placement policy](INFERENCE-TUNING.md) favors keeping later layers resident at equal size. Its plain path also supports prefill seeding. Replaying the original traces over layers 24 through 38 at the original slot counts gives 9272 and 7512 misses before seeding. Treat this as a sensitivity check. Reconfirm the actual layers, initial state and counters for each build.

Separate default-placement repeats produced the same CLI stdout SHA-256 as the 16-layer trials. The audit repeat overlapped another GPU process and had 33 slots. Both repeats are used only for answer verification.

| Prompt | SHA-256 of CLI stdout |
| --- | --- |
| Audit | `cc94e5887daa9a5838b4d30f573bc4c6f0eef3bc0de2dd5606ba4cdf89d88da6` |
| Code | `9b84829a84f21d0bee445d7aa3304fe21dea03a6eed7089733d561676e0f29c5` |

## Reserving slots within the original cache

Rank experts by frequency on the independent agent prompt, breaking ties by lower ID. Charge every pinned expert once even if unused. Simulate the remaining slots with the [Vulkan resolver](../crates/raptor-vk/shaders/moe_cache_resolve.comp) using bonus 4 and cap 16. Start each evaluation with empty dynamic slots. Count loads across the 15 host layers over all 255 steps.

| Fixed slots per layer | Audit loads | Code loads |
| ---: | ---: | ---: |
| 0 | 9615 | 8329 |
| 2 | 9914 | 8529 |
| 4 | 10262 | 8735 |
| 8 | 11116 | 9130 |
| 17 | 13084 | 10084 |
| 25 | 16349 | 11697 |

Even excluding initial loads, eight pins increased misses to 10996 and 9010. This rules against taking slots from these small dynamic caches based on one unrelated prompt. Larger shared banks, richer calibration and related multi-turn tasks remain open questions.

## Reproduction and limits

- Local release CLI 0.19.0, SHA-256 `1dd04b462ee24af364294dba396731dbea895b40b7fa53125360a2c89c18f33c`. Windows, RX 9060 XT 15.92 GiB, driver 32.0.32031.5009. Qwen4 UD-Q3_K_XL revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad` with both approved shard sizes checked. No external checkpoint.
- Use the cross-worktree reservation and plain environment from [gpu_bench.py](../scripts/gpu_bench.py) at `66b9c7b`. Run one fresh Vulkan process per prompt from its `prompt()` function using agent, audit and code. Set `RAPTOR_QWEN4_TRACE` to a fresh file per process and `RAPTOR_QWEN4_PROF=1`. Use no thinking, greedy sampling, seed 42, context 16384 and 256 output tokens. The three prompt lengths were 76, 1937 and 47 with zero prompt hits and zero drafts. Repeat audit and code with the 6656 MiB override. Clear the trace and profiling flags before timing.
- The [offline tool](../scripts/expert_replay.py) accepts single-row traces of 40 layers by default. It cannot infer skipped batched steps or model identity. Use independently captured, complete traces from the same weights. Supply only cached layers. The default includes every layer for hypothetical comparisons. Trace files are local diagnostics and excluded from Git.

```powershell
$r = 'target/route-study'
python -B scripts/expert_replay.py "$r/agent.txt" "$r/audit.txt" --host-layers (25..39) --slots 34 --pins 2 4 8 17 25
python -B scripts/expert_replay.py "$r/agent.txt" "$r/code.txt" --host-layers (25..39) --slots 35 --pins 2 4 8 17 25
python -B scripts/expert_replay.py "$r/agent.txt" "$r/audit16.txt" --host-layers (24..39) --slots 46 --pins 0
python -B scripts/expert_replay.py "$r/agent.txt" "$r/code16.txt" --host-layers (24..39) --slots 47 --pins 0
python -B -m unittest scripts.test_expert_replay scripts.test_gpu_bench scripts.test_tune_placement scripts.test_decode_study
```

The CPU was busy and profiling adds overhead. Use [paired release measurements](GPU-TESTING.md) on an idle machine with native MTP, separate fresh prefill and generation rates, actual slot counts and output agreement before considering any default change. The 6656 MiB value is specific to these layer sizes and this diagnostic. Do not generalize it to other GPUs or models.

## Candidate implementation

The placement tuner probes the balance policy only with `python -B scripts/tune_placement.py --balance` and the usual model, GPU and output arguments. It rejects a run that fails to increase both host layer count and per-layer cache capacity as planned.

The following controls are opt-in. They leave quantization, the selected experts and cache precision intact. The error handling for failed recurrent rollback or slot save applies by default. It discards the reusable prefix and prevents a cancelled slot with incomplete state from seeding the next turn.

| Paired benchmark option | Engine control | Behavior |
| --- | --- | --- |
| `--trial balance` | `RAPTOR_CACHE_BALANCE=1` | On the automatic discrete RDNA 4 Qwen4 path, give back one promoted layer when this buys at least one additional routing group per cached layer in the initial plan. Manual budgets take precedence. Live verifier allocations can still reduce the final cache. |
| `--cache-priorities $scores` | `RAPTOR_CACHE_PRIORITIES` | Redistribute spare slots across host layers with equal expert byte cost. Preserve total slots per group, the per-layer ceiling and at least 32 slots where available. Pass one integer from 50 to 150 per layer. Invalid profiles fall back to equal allocation. |
| `--trial fill-overlap` | `RAPTOR_QWEN4_FILL_OVERLAP=1` | With deferred barriers and complete short cache lookups, schedule the shared down projection alongside the gate and up transfers and defer its sigmoid. |
| `--trial pair` | `RAPTOR_VK_PAIR=1` | Use a two-row weight decoder for dense IQ3_S and aligned Q4_K matvecs on discrete RX 90 devices with accelerated integer dot products. It requires a two-row batch, so a plain generation workload may never exercise it. |
| `--trial depth-yield` | `RAPTOR_DEPTH_YIELD=1` | Compare measured extra tokens and elapsed step time separately at each verification depth. Automatic native drafting probes plain decode too. Fixed depth still takes precedence. |

Use the [paired runner](../scripts/gpu_bench.py) with separate output paths and one option at a time. Check that the intended path ran using placement logs or a separate kernel profile. Run the paired tests with the approved weights on an idle compatible device before adopting a new default. Use the code below with a separate calibration trace from the same model and an observed slot count. The weighted comparison fails if B never produces a nonuniform allocation.

```powershell
$scores = python -B scripts/expert_profile.py target/route-study/agent.txt --layers 40 --slots 46 --span 16
python -B scripts/gpu_bench.py --cli $candidate --gpu "9060 XT" --model $qwen --cache-priorities $scores --workloads audit code --ctx 16384 --tokens 96 --require-mtp --measure --idle-timeout 360 --out target/weighted.jsonl
python -B scripts/expert_replay.py target/route-study/agent.txt target/route-study/audit16.txt --host-layers (24..39) --slots 46 --bank 8 --pins 0
```

### Trace comparisons

Using the earlier 16-host-layer captures, all 16 host layers have the same byte cost. Weighted allocation used the calibration trace at each workload's actual uniform slot count and span 16. Shared banks are an offline simulation with equal total capacity, sequential layer execution and one clock tick per decode step. The runtime keeps separate slot maps. The simulation cannot estimate contention, synchronization or extra transfer costs.

| Policy | Audit misses, 46 slots on average | Code misses, 47 slots on average |
| --- | ---: | ---: |
| Separate, uniform | 7948 | 6558 |
| Separate, weighted | 7965 | 6508 |
| Shared groups of 4 | 8032 | 6506 |
| Shared groups of 8 | 8041 | 6418 |
| Shared groups of 10 and 6 | 8042 | 6489 |
| One shared group of 16 | 8057 | 6391 |

Every shared layout increased audit misses and reduced code misses. Keep shared replacement experimental. Static weighted allocation is also workload dependent.

### Independent synthetic GPU experiment

A private Kaggle Tesla T4 job used generated skewed routing distributions, 256 experts per layer, eight active experts, 128 calibration steps and 256 test steps. The shifting workload rotates IDs by 97 halfway through. At equal slice sizes the baseline uses 256 + 15 x 34 = 766 expert slots including one fully resident layer. The wider and weighted layouts use 752 slots. Counters exclude the initial fully resident allocation. The weighted split assigns 54 slots to each of the first eight layers and 40 to the rest. It illustrates the effect of redistribution independently of the engine's calibration algorithm.

| Synthetic misses | Stable | Shifted |
| --- | ---: | ---: |
| One resident and 15 cached layers at 34 slots | 12553 | 12828 |
| 16 cached layers at 47 slots | 11247 | 11399 |
| 16 cached layers at 54 or 40 slots | 11130 | 11361 |

An independent 6656-wide, 1024-output integer projection had zero maximum difference between separate and paired rows. These are synthetic PyTorch checks. They cannot verify the Vulkan dispatch, GGUF unpacking, floating-point reduction order, driver synchronization, server decoding or throughput. No project files or weights were sent to the GPU service.
