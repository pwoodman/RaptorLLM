# Raptor Drive on Windows

Raptor Drive proposes short continuations of code using token sequences from a coding corpus or from earlier in the same request. The target model verifies every proposal and corrects the first mismatch. When confidence is low the engine falls back to its existing decoding strategy, including native MTP where available. The drafter has no authority to alter the model prompt, skip experts or force output tokens.

## Choose a drafter

1. Open **My models** and add the folder containing the GGUF. You can also download a model in Model Hub.
2. Click **Raptor Drive** on the model, or open **Settings → Raptor Drive** and choose a downloaded native text model. The compatibility check reads GGUF metadata and the tokenizer without loading the GPU weights.
3. Choose an option below. Downloading or changing a setting unloads that target if active. The next load applies the saved choice. This replaces the previous saved pack for this model.
4. Open Chat and load the model. To test coding, set Thinking to Off and temperature to zero. Ask for a complete edited file or code with recurring patterns. Visit Raptor Drive to check proposed and accepted token counts since load.

| Option | Behavior |
| --- | --- |
| Automatic | Build in memory from the bundled corpus on load, even offline. |
| Build locally | Fit a token n-gram model with the selected tokenizer. Optionally paste extra code, one example per line, up to 4,096 bytes per line and 64 KiB total. A CPU performs this step. |
| Check GitHub | List compatible versions from the [catalog](https://github.com/pwoodman/RaptorLLM/tree/main/drive). See measured output rates and test details before choosing. Checking leaves your model loaded and saved pack unchanged. |
| Download a version | Fetch the selected GitHub release asset. Verify size, SHA-256, format, target fingerprint, token IDs and rule count before saving. Select an older version here to roll back. |
| Restore automatic | Remove this model's saved override. |
| Turn off | Disable Raptor Drive for this target. The engine's original MTP and prompt lookup settings still apply. |

The initial packs cover **Muse Glimmer 1.5 30B** (dense) and **Qwen4 35B A3B** (MoE). They contain prediction tables learned from 60 small, original coding templates with identifier variations. They contain no third-party GGUF weights. The training step counts next-token frequencies over variable-length contexts. It does not fine-tune neural weights. A single template per coding profile provides limited coverage. For specialization add representative patterns from your own code. Avoid confidential fragments. The trainer can preserve subsequences as token IDs. Saved packs reside under `.raptor-drive` in the base models folder. A model identifier determines the saved filename. An incompatible pack falls back to automatic mode.

The local management API accepts a catalog ID on `POST /v1/ocak/drive` with an action of `inspect`, `check`, `build`, `download`, `auto` or `off`, and optional `examples` text for builds. Only check and download contact GitHub. Pass the chosen offer’s `sha256` from `check` when downloading. The catalog is fetched from this repository’s main branch over HTTPS. Its integrity depends on the GitHub account. Downloads are restricted to the repository’s drafter releases. Local examples are sent to your local server and never used for a GitHub request. The management route is excluded from the guest server. Remote administration cannot build or download packs.

## Inference limits

The first version targets Windows Vulkan with a compatible verifier, standard non-hybrid decoders and the Qwen4 experimental architecture. An explicit draft model, DFlash, other dedicated drafting heads, images, constrained generation, thinking budgets, logprobs, unsupported backends and concurrent slots can bypass this path. Normal sampling keeps target-side token draws and respects the existing verification capacity. The CLI uses automatic mode independently of the server. Use `raptor-cli run --drive-pack FILE.raptor` with the usual model and prompt options to test a specific pack. Set `RAPTOR_DRAFT=off` before launch to disable the feature globally. To audit the CLI, set `OCAK_MTP_PROFILE=1` and inspect the separate Raptor Drive counter.

Dense prediction requires at least three context tokens. MoE uses five and applies a higher frequency threshold and longer backoff after misses. Requests can also reuse exact repeated spans. Each new proposal has at most five tokens. Qwen4's greedy path uses one checkpoint and restores and replays a partial prefix when it exceeds native snapshot capacity. The original optional long-block lookup is separate. GPU arithmetic can differ between batch shapes, so exact outputs on every prompt and a universal throughput gain are not guaranteed. Measure generated tokens per second with and without drafting on your tasks.

## Packaging and updates

The setup EXE installs under the current user's LocalAppData Programs folder. Start contains **RaptorLLM** and **Update RaptorLLM**. Close both binaries before updating. A portable user can run **Update RaptorLLM.cmd** in the extracted directory. Run `powershell -NoProfile -File .\update.ps1 -CheckOnly` for a read-only check. The updater uses the stable release version, exact ZIP name, size and SHA-256 supplied by GitHub. It refuses downgrades and malformed downloads. It relies on the security of the publishing account and HTTPS. Windows binaries are unsigned. Never expose the administrative port to the internet.

Engine releases use v-prefixed tags. Drafter releases have separate tags and never require a Windows installer rebuild for a compatible pack. Use [the maintainer guide](https://github.com/pwoodman/RaptorLLM/blob/main/docs/DRAFTER-RELEASES.md) to add a version or reproduce a benchmark.
