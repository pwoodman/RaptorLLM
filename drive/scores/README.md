# Raptor Drive holdout scores

AMD Radeon RX 9060 XT, driver 32.0.32031.5009. Each model answered 82 fresh prompts with a 48-token limit, 16,384 context, greedy sampling and seed 42. No prompt cache hits.

The 90% goal applies to both token acceptance and the mean over prompts with proposals. We require at least 100 proposals by token count and 20% prompt reach per pack. The text arm supplies the acceptance sample. The pretokenized arm repeats it for timing.

Speed measures output tokens per wall second including prefill and output decoding. The IDs arm skips input tokenization. Model loading, pack construction and warmup are excluded. Drive off retains native speculation. Output hashes measure agreement, not task correctness.

[Machine-readable results](scores.json)

[Run environment and dataset manifest](environment.json)

## Development comparison

We compared automatic packs with a second fit using 34 additional public training tasks. Each fit ran twice and produced identical bytes. The table shows replay on 26 separate development traces. Only the automatic packs went to live testing. [All candidate passes](development.json)

| Target | Training | Pack bytes | Rules | Selected pass | Development acceptance |
| --- | --- | ---: | ---: | ---: | ---: |
| Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf | auto | 204,580 | 5,658 | 2 | 81.2% |
| Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf | extra | 404,666 | 10,356 | 2 | 81.5% |
| Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf | auto | 324,658 | 6,254 | 1 | 65.5% |
| Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf | extra | 545,148 | 10,336 | 1 | 65.5% |

Pass 0 fits the base templates. Pass 1 expands training. Pass 2 caps learned drafts at two tokens. A retry must retain at least 75% of both accepted tokens and prompts reached. The larger training partition added little on these traces, so we kept the smaller packs.

## Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf

**90% goal — missed.** vulkan (AMD Radeon RX 9060 XT), q4 KV, native MTP off. [Raw paired observations](score-Muse.jsonl)

Pack `4d73c4db0bb9b0b2575b973776366dfe07f5b8adb770d3391e948f5a7b3542bb` uses 204,580 bytes on disk and 143,124 bytes of CPU token data across 5,658 rules. This excludes hash table overhead. No additional GPU weights are loaded. The target verifier still uses GPU memory.

Calibration selected pass 2 in 176.8 ms. Mean prompt encoding took 320.0 µs.

| Domain | Accepted / proposed | Acceptance | Mean per hit | Prompts hit | Accepted / output |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 124 / 260 | 47.7% | 38.0% | 57 / 82 | 3.4% |
| agent | 41 / 62 | 66.1% | 62.9% | 10 / 12 | 8.7% |
| code | 63 / 162 | 38.9% | 29.3% | 41 / 62 | 2.2% |
| pc | 20 / 36 | 55.6% | 55.3% | 6 / 8 | 6.0% |

| Input | Phase | Off tok/s | On tok/s | Δ tok/s | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| text | prefill | 523.45 | 523.85 | +0.41 | +0.08% |
| text | decode | 23.34 | 23.64 | +0.29 | +1.25% |
| text | end to end | 18.52 | 18.70 | +0.19 | +1.00% |
| ids | prefill | 522.71 | 517.25 | -5.46 | -1.04% |
| ids | decode | 23.20 | 23.78 | +0.58 | +2.51% |
| ids | end to end | 18.43 | 18.75 | +0.32 | +1.76% |

Drive changed the output on 0 text and 0 pretokenized prompts. Input mode changed the output on 0 prompts.

## Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf

**90% goal — missed.** Vulkan (qwen4exp), q4 KV, native MTP on. [Raw paired observations](score-Qwen.jsonl)

Pack `47d02782eb67f5b7fc6411312f0ac63cae3e81ea5c8bc6e549cbb3e35f1f8a48` uses 324,658 bytes on disk and 259,784 bytes of CPU token data across 6,254 rules. This excludes hash table overhead. No additional GPU weights are loaded. The target verifier still uses GPU memory.

Calibration selected pass 1 in 117.1 ms. Mean prompt encoding took 82.8 µs.

| Domain | Accepted / proposed | Acceptance | Mean per hit | Prompts hit | Accepted / output |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 55 / 126 | 43.7% | 38.9% | 21 / 82 | 1.4% |
| agent | 12 / 21 | 57.1% | 64.0% | 5 / 12 | 2.4% |
| code | 26 / 80 | 32.5% | 23.6% | 13 / 62 | 0.9% |
| pc | 17 / 25 | 68.0% | 63.3% | 3 / 8 | 4.4% |

| Input | Phase | Off tok/s | On tok/s | Δ tok/s | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| text | prefill | 456.36 | 463.39 | +7.03 | +1.54% |
| text | decode | 54.09 | 52.82 | -1.26 | -2.33% |
| text | end to end | 38.98 | 38.42 | -0.56 | -1.43% |
| ids | prefill | 459.64 | 453.89 | -5.75 | -1.25% |
| ids | decode | 53.74 | 52.83 | -0.91 | -1.69% |
| ids | end to end | 38.83 | 38.25 | -0.58 | -1.48% |

Drive changed the output on 0 text and 0 pretokenized prompts. Input mode changed the output on 0 prompts.

## Dataset provenance

The held-out tasks combine original PC, agent and coding prompts with disjoint rows from [McEval-Instruct](https://huggingface.co/datasets/Multilingual-Multimodal-NLP/McEval-Instruct) (CC BY-SA 4.0) and [Hermes Function Calling](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) (Apache 2.0). Only metrics, task identifiers and digests are shared. This is a custom text-generation benchmark. No tools or generated actions were executed.

The test partition uses 30 coding and 6 tool-use tasks from the two training files. Original tasks add 32 coding languages, 8 PC tasks and 6 agent tasks. One prompt per language gives a breadth check. It cannot establish per-language quality. The scores apply only to the exact pack hashes shown, independently of catalog releases.
