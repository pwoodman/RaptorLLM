# RaptorLLM Engine — Codex instructions

## Working agreement

Review the relevant [feature map](docs/FEATURE-MAP.md) entries before editing. Update affected tasks, entry points and checks in the same PR.

Persist through implementation and verification. If blocked, finish independent work and report the concrete blocker, completed work, and remaining checks. Preserve the user's files, settings, models, and concurrent work.

## Approved local models

Use **only** the exact GGUF files below for real-model tests, smoke tests, profiling, calibration, and benchmarks. The two Qwen shards form one model. This list governs development and testing only. Keep the application's model support general.

| Model | Approved filename | Bytes |
| --- | --- | ---: |
| Muse Glimmer 1.5 30B dense | `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` | 13124419872 |
| Muse Glimmer 1.5 30B Ora 3.1 bpw, mixed IQ and K-quants | `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` | 10740545472 |
| Muse Glimmer 1.5 30B DFlash2 draft, INT4 Q4_K with BF16 and F32 tensors | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1883980192 |
| Qwen4 35B A3B MoE, first shard | `Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf` | 19360743520 |
| Qwen4 35B A3B MoE, second shard | `Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf` | 11520258240 |

Local directories relative to `$HOME/.cache/huggingface/hub/` on the reference machine

- Muse — `models--unsloth--Muse-Glimmer-1.5-30B-GGUF/snapshots/3fd47b689ebdc2e160b537717cae869a85e1811a/`
- Qwen — `models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL/`

The locally supplied Muse Ora file is under `$HOME/models/GGUF/Muse-Glimmer-1.5-ora/` on the reference machine. Its local revision has SHA-256 `96dafa5e967489dd0b4fdecd9a1854588f6b667bcc1e86de1534bd3ca9e63c52`. Its quantized tensors use IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K, Q5_K and Q6_K. Use the main GGUF by itself for package acceptance.

Use the listed DFlash2 checkpoint only as the draft for the approved Muse UD-IQ3_XXS target. The local revision under `$HOME/models/GGUF/Muse-Glimmer-1.5-ora/` has SHA-256 `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`. Verify it before testing.

Check filenames and lengths before loading. Pass Qwen's first shard with both shards in the same directory. Ignore partial files. Never download, substitute, convert, requantize, or use an unlisted model or unlisted external draft checkpoint for testing. Check environment overrides and test defaults before running model-dependent tests. Isolate test model folders. Synthetic unit fixtures and the approved weights' native prediction heads are allowed.

If a file is missing or wrong, skip that model, report it, and continue other checks. Only expand this list when the user explicitly adds or approves an entry. Record each new model's exact filenames, quantization, sizes, and local revision here. Finding another model on disk does not approve it.

## Branches and worktrees

1. Before editing, check `git status --short --branch`, `git worktree list`, `git remote -v`, and the intended base. Verify the target repository and common ancestry before preparing a PR. This fork has an upstream remote and local work may differ from the remote default branch.
2. Create a fresh `codex/<short-task>` branch per independent task. Prefer a separate worktree, especially for concurrent work or a dirty checkout. Keep linked checkouts together in the existing `RaptorLLM-worktrees` directory beside the main checkout. From the main checkout, use `git worktree add -b codex/<short-task> ../RaptorLLM-worktrees/<short-task> <verified-base>`. From a linked checkout, use `../<short-task>` for the destination. Continue an existing task on its own branch.
3. A new worktree contains committed files only. Check that it has this guide and the intended engine, frontend, and packaging sources. If needed, carry over just the required uncommitted inputs into the isolated tree. Keep a record of those inputs and exclude unrelated changes from the patch. Never reset, stash, clean, or switch another task's checkout.
4. Keep build outputs, test state, logs, ports, and packages separate per worktree. Serialize GPU runs across worktrees. Stage only intended files. Keep weights, personal paths, credentials, caches, and local binaries out of Git.

## Native desktop standard

RaptorLLM is a native desktop application. Move product UI, installer, updater and packaging logic into Blood. Keep native Rust bindings and the portable fallback working. Keep native Raptor executors self-contained by default. The [optional Windows runtime](docs/OFFICIAL-RUNTIME.md) uses pinned upstream Vulkan libraries in process. Keep the two packages separate and never fall back to a helper server. Use the in-process engine with no browser launch, WebView, HTML assets, Node or required listener. Keep the separate raptor-server API and raptor-cli working. Preserve the model directory, user settings and chat history. Keep GPU kernels in their shader languages and development-only utilities separate from shipped code.

Build desktop, CLI, API and packaging tools together from one lockfile. Follow [docs/DESKTOP.md](docs/DESKTOP.md) for native Windows 11 x64, Ubuntu and Arch x86-64 packages. Verify executable architectures, assets, notices, CLI hardware output, the actual window, API health, status and absence of HTML routes. Run the original Muse and Qwen benchmark models and any approved variant affected by the change one at a time through CLI and desktop generation. Verify backend, response and unload. Distinguish cross-builds from native execution. Back up installed software before any requested local replacement.

## Performance and quality

- Before repeating a decode experiment, check [the experiment log](docs/DECODE-EXPERIMENTS.md). Record the control, changed variable, evidence, decision and conditions for revisiting it, including negative results. Use a shared local `--history` JSONL file for paired CLI studies and `--repeat-reason` for intentional replications. Keep raw reports outside Git.
- Preserve weight quantization, routing quality and cache precision. Prefer a compact, quality-tested KV cache. Keep a fully fitting model on the GPU. For overflow, account for live VRAM, KV, scratch and verification buffers. Distinguish GPU reads from system RAM from CPU computation. Measure placement changes on the actual hardware.
- Compare baseline and candidate release builds on an otherwise idle GPU. Use `scripts/gpu_bench.py` with `--candidate-cli`, `--workloads audit code`, `--ctx 16384`, `--tokens 96`, and separate output files per model. Require native MTP for Qwen when testing defaults. Record hardware, driver, settings, hashes, placement, token counts, cache hits, and output agreement.
- Report fresh single-request input and output tokens/s separately for both models. Keep startup, cached prompts, high-overlap edits, and aggregate throughput separate. The 2× goal requires both phases on both models in both run orders. Use `--require-double` to verify that claim. Report regressions and failed goals honestly. Check prior evidence in `docs/GPU-TESTING.md`, `docs/RDNA4-PLACEMENT.md`, and `docs/KV-COMPARISON.md`.

## Before a pull request

- Use the [release checklist](docs/RELEASE.md). Include all required sources and tests in the PR. When work remains local, name its branch and outstanding files in the handoff. Never describe a local package or unmerged PR as shipped.
- Before tagging, fetch origin, review `python scripts/release_guard.py --inventory` on each development machine and check every pending task against the candidate. Record the decision and evidence in the release manifest. Run the guard on the clean merged checkout. Never copy fingerprints forward without reviewing the changes.
- Test the final diff before opening or updating a PR. Follow the current `.github/workflows/ci.yml` and `CONTRIBUTING.md` for formatting, Clippy, feature checks, unit tests, and native desktop checks. Run relevant regressions after fixes. For documentation-only changes, verify commands, paths, links, and whitespace.
- For inference changes, run the engine and Vulkan release tests serially with `cargo test --locked --release -p raptor-engine --lib -- --test-threads=1` and the same command for `raptor-vk`. Run applicable server tests, both real-model checks above, and `python -m unittest scripts.test_gpu_bench scripts.test_tune_placement` for benchmark changes. Inspect ignored tests before enabling any that require weights.
- Review the complete branch diff against the verified base, run `git diff --check` and `git diff --cached --check`, and check for unrelated files. Summarize user-visible changes, tests and results, performance evidence when applicable, risks, and any skipped checks. Fix failures before marking ready. Never claim unrun checks passed.
- Keep commits and PRs focused. Push, open a PR, merge, tag, or publish a release only when authorized. Verify required CI results before merging.
