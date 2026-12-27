# Raptor Drive catalog

Select a model for its version history or a version for benchmarks and downloads. RaptorLLM 1.1.0 and later can install these inside **Settings → Raptor Drive → Check GitHub**.

[Manage releases](../docs/DRAFTER-RELEASES.md) · [Engine installer](https://github.com/pwoodman/RaptorLLM/releases/latest) · [Machine-readable catalog](catalog.json)

| Model | Type | Latest | Tested | Rust off → on (tok/s) | Audit off → on (tok/s) | Python copy off → on (tok/s) | Copy acceptance |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [Muse Glimmer 1.5 30B](models/muse-glimmer-1-5-30b/) | Dense | [v1.0.0](models/muse-glimmer-1-5-30b/1.0.0/) | 2026-12-27 | 23.10 → 23.30 (no proposals) | 23.20 → 23.25 (no proposals) | 68.05 → 67.85 | 96/100 (96.0%) |
| [Qwen4 35B A3B](models/qwen4-35b-a3b/) | MoE | [v1.0.0](models/qwen4-35b-a3b/1.0.0/) | 2026-12-27 | 76.95 → 79.40 (no proposals) | 74.00 → 74.80 (no proposals) | 74.75 → 62.00 | 54/60 (90.0%) |

Rates compare the same executable with Drive disabled and enabled. Results are hardware-specific. The copy test measures repeated code and is separate from fresh generation. See each report for hardware, input rates, output agreement, full acceptance counts, and raw runs.
