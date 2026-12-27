# Muse Glimmer 1.5 30B · drafter v1.0.0

Same statistical pack as engine 1.0.0, built from 60 coding templates. Tests on Dec 26–27 include a second copy block because timings varied. All runs are retained.

[Download pack](https://github.com/pwoodman/RaptorLLM/releases/download/drafter-muse-glimmer-1-5-30b-v1.0.0/drafter-muse-glimmer-1-5-30b-v1.0.0.raptor) · [All versions](https://github.com/pwoodman/RaptorLLM/tree/main/drive/models/muse-glimmer-1-5-30b) · [Raw measurements](https://github.com/pwoodman/RaptorLLM/blob/drafter-muse-glimmer-1-5-30b-v1.0.0/drive/models/muse-glimmer-1-5-30b/1.0.0/runs.jsonl)

**Dense** · 7,409 rules · 410,349 bytes · pack format 1 · requires RaptorLLM 1.1.0 or newer

## Performance

Tested 2026-12-27 with engine 1.1.0 on AMD Radeon RX 9060 XT, driver 32.0.32031.5009.
Tested GGUF `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf`.

| Workload | Input off → on (tok/s) | Output off → on (tok/s) | Pack output range | Output change | Accepted / proposed | Output hashes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rust tutorial | 556.85 → 558.55 | 23.10 → 23.30 | 23.3–23.3 | +0.9% | No proposals | Matched |
| Production audit | 588.10 → 585.60 | 23.20 → 23.25 | 23.2–23.3 | +0.2% | No proposals | Matched |
| Python copy | 496.10 → 501.80 | 68.05 → 67.85 | 43.0–68.2 | -0.3% | 96/100 (96.0%) | Matched |

Python copy exact-text check **passed**. This task repeats the prompt and measures reuse. Rust and audit measure fresh generation.

16 uncached requests, 16,384 context, up to 96 output tokens, temperature zero, seed 42, Vulkan. Each workload alternates Drive off, on, on, off on the same binary. Rates are medians excluding startup. Acceptance combines only Drive proposals. Native MTP and prompt lookup remain available in both modes.

No proposals means the pack did not draft for that prompt. Rate differences on those rows do not show an acceptance benefit. Matching hashes show agreement on these samples only.

## Identity

- Pack SHA-256 `edd035aceb07e9f9c7a223ce98db0f6f4f3afe28a22b273bf2998679da746693`
- Target fingerprint `347256e59cad70e00ecc49114cb09730f8cd4f89d35a6c978942ca98ad632b4a`
- Tested CLI SHA-256 `7719d6bdda428f75c273034de5dd3eec87abb48200669b868513ea055773211c`
