# Vulkan KV cache comparison

Tested December 26, 2026 on Windows with a Radeon RX 9060 XT 16 GB and Ryzen 7 3800X. Q8 is the reference for the comparisons below. The AMD APU override for systems with at most 16 GiB of RAM remains HK8V4.

## Default selection

**Q4 is the new standard Vulkan paged KV layout.** It stores 32 keys and 32 values in 40 bytes, down from 72 for Q8. This saves 44.4% of the packed KV space and fits 1.8 times as many full blocks in the same budget. The planner at 16,384 tokens and 15 GiB available VRAM reported 205.16 to 123.91 MiB on Qwen and 475.31 to 264.06 MiB on Muse. Qwen's indexer also takes space. These estimates cover KV storage only.

Use `RAPTOR_KV_QUANT=q8` to restore the previous format or `hk8v4` to keep 8-bit keys with rotated 4-bit values. Some small models with unusually large key components are sensitive to 4-bit keys. The measurements cover only the two GGUFs and GPU listed here.

### Quality retest

The table compares relative perplexity against Q8 for the same input tokens and positions. The documentation columns use 320 Qwen and 256 Muse predictions. The independent source-code columns use 384 predictions on each model at depths 512, 1,536, 3,072 and 4,096. A dash means the combination was not measured. The Q8 documentation reference and the earlier TurboQuant results come from the previous comparison below.

| Layout | Bytes per block pair | Qwen docs | Muse docs | Qwen code | Muse code |
|---|---:|---:|---:|---:|---:|
| `q8` | 72 | +0.00% | +0.00% | +0.00% | +0.00% |
| `q4` | 40 | -0.35% | +0.39% | +0.74% | +0.28% |
| `hq4` | 40 | +0.67% | +0.49% | +0.75% | -0.11% |
| `hk8v4` | 56 | +0.51% | +0.22% | +2.06% | +0.12% |
| `k8v4` | 56 | -1.15% | +1.13% | - | - |
| `tq4nc` | 40 | +0.48% | +0.40% | - | - |
| `hk4v2` | 32 | - | +3.29% | - | - |

Q4 had the smallest pooled perplexity increase of the three compressed finalists (+0.28% versus +0.44% for HQ4 and +0.79% for HK8V4). This uses the difference in mean loss across all 1,344 positions. Q4 predicted 899 actual next tokens correctly, compared with 903 for Q8. On Qwen the counts were 157 versus 157 on documentation and 317 versus 318 on code. On Muse they were 134 versus 132 and 291 versus 296. Close averages can hide changes on individual tokens or context windows.

### Speed retest

The first pass used explicit layout overrides with the same binary as the quality probes. The reverse pass tested the four finalists with the rebuilt release binary, leaving `RAPTOR_KV_QUANT` unset for the new default. Each cell is mean tokens per second across the two passes for the finalists. K8V4 and TQ4NC have one fresh pass each. Each process started with an empty prompt cache. The prompts, output limits and sampling settings match the generation test below. Every output matched the Q8 reference for its task. Timings exclude startup and model loading. With only two runs, sub-percent differences are not evidence of a sustained speed advantage.

| Layout | Qwen prefill | Qwen decode | Muse prefill | Muse decode |
|---|---:|---:|---:|---:|
| `q8` | 1264.30 | 106.45 | 359.80 | 25.25 |
| `q4` | 1214.25 | 105.35 | 360.85 | 25.15 |
| `hq4` | 1227.55 | 104.80 | 357.15 | 25.00 |
| `hk8v4` | 1221.15 | 107.30 | 357.45 | 24.90 |
| `k8v4` | 1193.50 | 105.60 | 359.20 | 25.20 |
| `tq4nc` | 1218.30 | 103.50 | 355.50 | 23.50 |

## Original TurboQuant, FibQuant and Q8_0 comparison

**TQ3V2 stays opt-in.** It saves 61.1% of the Q8 KV allocation but increased perplexity in all nine sampled windows. The 4-bit norm-corrected TurboQuant variant had the smallest average shift among the three smaller caches in this comparison. It saves 44.4% of KV space. Even that format changed individual predictions, and its Qwen window at depth 1,024 had 7.3% higher perplexity than Q8.

**Q8_0 with FWHT tracked FP16 closely in average loss.** The most likely token differed from FP16 at 13 of 320 Qwen positions and 8 of 256 Muse positions. The test covers two quantized models on one documentation sample, so the results do not establish losslessness on production workloads.

### Teacher-forced quality

Each depth contributes 64 consecutive predictions with the original input tokens supplied at every step. Mean negative log likelihood (NLL) uses the full vocabulary in natural log units. Relative perplexity (PPL) is `100 * (exp(mean NLL - reference mean NLL) - 1)`. Lower is better. Correct counts top predictions that matched the text. Agreement counts top predictions that matched the FP16 KV run, including when that prediction was wrong. Small differences in these short windows can be noisy.

### Qwen4 35B A3B UD-Q3_K_XL

320 positions at depths 256, 1,024, 2,048, 4,096 and 8,192.

| Layout | Bytes | Mean NLL | PPL vs Q8 | PPL vs FP16 | Correct | Agree with FP16 |
|---|---:|---:|---:|---:|---:|---:|
| `f16` | 128 | 1.9964 | -0.39% | +0.00% | 159 | 320 |
| `q8` | 72 | 2.0003 | +0.00% | +0.39% | 157 | 300 |
| `hq8` | 72 | 1.9997 | -0.05% | +0.34% | 157 | 307 |
| `tq4nc` | 40 | 2.0051 | +0.48% | +0.88% | 157 | 292 |
| `fib3` | 32 | 2.0328 | +3.30% | +3.71% | 159 | 289 |
| `tq3v2` | 28 | 2.0403 | +4.09% | +4.50% | 160 | 280 |

### Muse Glimmer 1.5 30B UD-IQ3_XXS

256 positions at depths 256, 1,024, 2,048 and 4,096.

| Layout | Bytes | Mean NLL | PPL vs Q8 | PPL vs FP16 | Correct | Agree with FP16 |
|---|---:|---:|---:|---:|---:|---:|
| `f16` | 128 | 1.9219 | +0.03% | +0.00% | 132 | 256 |
| `q8` | 72 | 1.9216 | +0.00% | -0.03% | 132 | 250 |
| `hq8` | 72 | 1.9231 | +0.14% | +0.12% | 131 | 248 |
| `tq4nc` | 40 | 1.9257 | +0.40% | +0.37% | 128 | 233 |
| `fib3` | 32 | 1.9924 | +7.33% | +7.30% | 134 | 219 |
| `tq3v2` | 28 | 2.1103 | +20.76% | +20.73% | 125 | 209 |

The Q8 probes were repeated after integrating the new layouts. Both model outputs were byte-identical to the baselines paired with the original TQ3V2 runs. All comparisons verify the same prompt tokens and positions. The 4-bit TurboQuant Qwen probe also reproduced byte for byte after aligning the CPU and GPU rounding logic.

### Generation and throughput

Rates are tokens per second, averaged across two fresh processes per layout and model in opposite orders. Each run used Vulkan, a 16,384-token context limit, temperature zero, seed 42, the model's standard MTP settings and no cached prompt. Times exclude model loading. Treat small differences as indicative given the short runs and run-to-run variation.

| Layout | Qwen prefill | Qwen decode | Muse prefill | Muse decode | Muse retrieval |
|---|---:|---:|---:|---:|---:|
| `f16` | 1341.2 | 104.9 | 361.0 | 25.3 | 12/12 |
| `q8` | 1272.8 | 105.2 | 359.5 | 25.2 | 12/12 |
| `hq8` | 1201.0 | 106.1 | 357.5 | 25.0 | 12/12 |
| `tq4nc` | 1211.0 | 102.6 | 353.9 | 23.5 | 12/12 |
| `fib3` | 1216.4 | 104.2 | 350.0 | 24.1 | 12/12 |
| `tq3v2` | 1277.6 | 107.0 | 356.2 | 24.8 | 12/12 |

- Qwen received a raw counting sequence from 1 to 900 (4,395 tokens), then generated 192 tokens. All runs produced identical bytes, including the truncated final number at the token limit. Each accepted 117 of 117 draft tokens.
- Muse received a 74-record shipping ledger (1,185 tokens) and had to retrieve 12 six-digit seals in a specified order with thinking disabled. Every run returned the same valid JSON integer array with all 12 correct in 48 tokens. This simple task missed changes that were visible in the next-token probe.

## Layouts

Set `RAPTOR_KV_QUANT` before starting the process. These experiments use the native Vulkan paged-attention path. The sizes count one full block of 32 keys and 32 values with metadata and padding. They exclude model weights, recurrent state, page tables, memory reserved for other features, and unused space in partial blocks.

- `f16` stores each component directly in half precision. The model weights still use the same GGUF quantization. This reference isolates KV storage precision.
- `q8` is the existing 8-bit layout with a float32 scale per 32 components.
- `hq8` applies a normalized Fast Walsh-Hadamard Transform to Q, K and V, and the inverse to the output. Each Q8_0 block stores a half-precision scale, 32 signed bytes and two padding bytes for 32-bit addressing. The rotation preserves inner products in exact arithmetic. The rounding still changes the cache.
- `tq4nc` adapts the [turboquant_4bit_nc preset](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/layers/quantization/turboquant/config.py) from [vLLM 0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0). Keys use a normalized Hadamard rotation, Gaussian Lloyd-Max levels and a correction to recover the half-precision norm of the entire key head. Values use uniform 4-bit quantization over the head's range. Raptor repeats the metadata per 32 components to allow independent reads. This tests the algorithm with Raptor's layer coverage, memory layout and kernels. Upstream vLLM performance and layer exemptions can differ.
- `fib3` implements [FibQuant](https://arxiv.org/html/2605.11478v1) on 32-component blocks of K and V. A fixed Haar orthogonal rotation mixes each block. Each pair maps to the nearest of 64 two-dimensional centroids from a Fibonacci spiral with Lloyd refinement. Each block stores 16 six-bit indices plus a float32 norm. Head widths that are not multiples of 32 use smaller FWHT blocks to stay within each head. The writer searches all 64 centroids. The codebooks can be regenerated with `python scripts/kv_codebooks.py` and NumPy.
- `tq3v2` is the earlier Raptor [TurboQuant-MSE](https://arxiv.org/abs/2504.19874) adaptation. It uses randomized FWHT, 3-bit keys and 2-bit values, each with a block RMS. It does not include a residual sketch. The name is local to this project.

## Verify the KV codebooks

The [Blood generator](../scripts/kv_blood/codebooks.blood) fits the eight positive Gaussian levels for TurboQuant and the 64 two-dimensional FibQuant centers. It normalizes the input, refines four initial spirals, splits empty cells and selects the run with the lowest mean squared error. The [Python driver](../scripts/kv_codebooks.py) supplies the same seeded NumPy random draws and writes the shared Rust and GLSL literals after rounding to float32. This development tool uses synthetic data only.

From the repository root with Blood 0.0.27, NumPy and an existing Cargo target directory, compare both implementations against the checked-in tables.

```powershell
Push-Location scripts/kv_blood
blood check
blood lint
blood test --engine native
blood build -o ../../target/kvtools.exe
Pop-Location
python scripts/kv_codebooks.py --check
python scripts/kv_codebooks.py --blood target/kvtools.exe --check
```

Both checks compare the exact bytes in [fib.inc](../crates/raptor-vk/shaders/fib.inc) and [tq4.inc](../crates/raptor-vk/shaders/tq4.inc). Omit `--check` only when deliberately regenerating these files.

## Score probes with Blood

The same executable also [scores predictions](../scripts/kv_blood/main.blood). Pass `--blood target/kvtools.exe` to [kv_compare.py](../scripts/kv_compare.py) to compare token IDs and probe positions, accumulate full-vocabulary negative log likelihood, measure the perplexity change and count top-1 agreement and correct predictions. The CLI and layout selection are unchanged.

For previously captured probes, use the [depth comparison tool](../scripts/depth_compare.py). It groups consecutive candidate positions, skips missing reference positions, substitutes the lowest candidate log probability for absent tokens and averages loss only where both observations exist. This is a shortlist estimate of KL divergence. It does not replace the full-vocabulary loss in the KV report.

```powershell
python scripts/depth_compare.py cmp --blood target/kvtools.exe $reference $candidate
python -m unittest -v scripts.test_kv_blood
```

The [offline tests](../scripts/test_kv_blood.py) build the helper with Blood and Clang, compare synthetic probe reports and reject mismatched inputs. The shader byte comparison also needs NumPy.

## Reproducing the quality check

Build the release CLI with `cargo build --locked --release -p raptor-app --bin raptor-cli` and provide a UTF-8 file long enough for the last depth and its 64 predictions. Use a fresh output directory for each model. The probe script runs each mode in its own process and verifies identical token IDs and positions before computing differences. The `auto` option removes the KV environment override in the child to exercise the default.

```powershell
python scripts/kv_compare.py --cli target/release/raptor-cli.exe --model $model --prompt-file $text --out target/kv-qwen --depths 256,1024,2048,4096,8192 --modes q8 auto q4 hq4 hk8v4 k8v4 hk4v2 tq4nc
```

To repeat the source-code check, use `crates/raptor-engine/src/engine/generate.rs` with `--steps 96 --depths 512,1536,3072,4096 --modes q8 q4 hq4 hk8v4` for both models.

For the documentation check on Muse use `--depths 256,1024,2048,4096`. Put `f16` first in `--modes` to compare directly against half precision. These measurements used a snapshot of the README, architecture and configuration guides concatenated with LF separators (SHA-256 `d3053d3fcab1a4bee4c9f53d59c159dd1909110e7e93821b03d0631c64e4943f`). The guides evolve, so regenerating the text may change the scores.
