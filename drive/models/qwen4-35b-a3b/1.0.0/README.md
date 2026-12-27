# Qwen4 35B A3B · drafter v1.0.0

Same statistical pack as engine 1.0.0, built from 60 coding templates. Tests on Dec 26–27 include a second audit block because timings varied. All runs are retained.

[Download pack](https://github.com/pwoodman/RaptorLLM/releases/download/drafter-qwen4-35b-a3b-v1.0.0/drafter-qwen4-35b-a3b-v1.0.0.raptor) · [All versions](https://github.com/pwoodman/RaptorLLM/tree/main/drive/models/qwen4-35b-a3b) · [Raw measurements](https://github.com/pwoodman/RaptorLLM/blob/drafter-qwen4-35b-a3b-v1.0.0/drive/models/qwen4-35b-a3b/1.0.0/runs.jsonl)

**MoE** · 5,690 rules · 320,224 bytes · pack format 1 · requires RaptorLLM 1.1.0 or newer

## Performance

Tested 2026-12-27 with engine 1.1.0 on AMD Radeon RX 9060 XT, driver 32.0.32031.5009.
Tested GGUF `Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf`.

| Workload | Input off → on (tok/s) | Output off → on (tok/s) | Pack output range | Output change | Accepted / proposed | Output hashes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rust tutorial | 235.90 → 253.70 | 76.95 → 79.40 | 79.2–79.6 | +3.2% | No proposals | Matched |
| Production audit | 1890.40 → 2008.95 | 74.00 → 74.80 | 42.2–76.0 | +1.1% | No proposals | Matched |
| Python copy | 310.80 → 327.85 | 74.75 → 62.00 | 61.5–62.5 | -17.1% | 54/60 (90.0%) | Matched |

Python copy exact-text check **passed**. This task repeats the prompt and measures reuse. Rust and audit measure fresh generation.

16 uncached requests, 16,384 context, up to 96 output tokens, temperature zero, seed 42, Vulkan. Each workload alternates Drive off, on, on, off on the same binary. Rates are medians excluding startup. Acceptance combines only Drive proposals. Native MTP and prompt lookup remain available in both modes.

No proposals means the pack did not draft for that prompt. Rate differences on those rows do not show an acceptance benefit. Matching hashes show agreement on these samples only.

## Identity

- Pack SHA-256 `ca93320c59caaaa73d413654b08237f4c06ed5d661d5f169c7366fe80c197d11`
- Target fingerprint `942245afad0c5ca22b60725e048d73e40737aaba31d2f2e8a616c93424b7edd5`
- Tested CLI SHA-256 `7719d6bdda428f75c273034de5dd3eec87abb48200669b868513ea055773211c`
