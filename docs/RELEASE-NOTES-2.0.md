# RaptorLLM 2.0.0 candidate notes

RaptorLLM 2.0.0 is in release qualification. Release packages are available as build artifacts from the draft pull request.

The candidate changes the product and package names to RaptorLLM and retains compatibility paths for earlier settings, routes and profile data. The native application runs inference in process. The separate headless API and CLI ship in the same package.

The product, engine and bundled Drive runtime share version 2.0.0. Drive packs retain their independent versions and format checks. A catalog entry requiring engine 2.0.0 or earlier passes the version threshold; one requiring a later version does not. Existing v1 packs remain supported subject to target, format and pack validation. No pack requirement or compatibility claim has been updated based on the version change alone.

## Runtime and verification

- Vulkan prefill checks cancellation between bounded GPU submissions while preserving the normal batching path for dense and GPU-executed Qwen4 prefill. The Windows package verified Stop and same-chat retry for both approved benchmark models on the RX 9060 XT.
- Vulkan decodes IQ3_XXS token embeddings used by Muse Glimmer Ora 3.1 bpw. The exact approved Ora file passed all 41 checks across the Windows native desktop, CLI, API and OpenCode on the RX 9060 XT.
- The Windows package exercised native chat, CLI generation, API tool calls and real OpenCode Read and Edit operations. A four-hour run completed 456 long prompts and 456 disconnect recoveries across 152 cycles. The server reported zero GPU bytes after each unload. Post-unload private commit peaked at 142 MiB above the short-switch baseline, within the 512 MiB test limit.
- The Windows x64 installer passed a disposable install and rollback check. An interactive install created both Start menu shortcuts in an isolated profile. The launch shortcut pointed at the packaged executable, and its target opened the native window.
- Render built the Linux DEB and Arch archives. Both packages launched the native window in Xvfb, and their copied checksums matched the build report. See [release build evidence](RELEASE.md#render-candidate-build).

## Optional trials

- Numbered OpenCode lookup retains the original tool messages in the prompt and verifies each proposal. The exact-copy fixture improved on both models, while edit times varied by model.
- Qwen4 can prototype a restartable Vulkan text prefix with `RAPTOR_QWEN4_SNAPSHOT_DIR`. The Windows package restored 32,301 cached tokens in 0.82 seconds after model load and reproduced the fresh output.
- The four-key Qwen4 sparse-attention trial reduced cold prefill time in the long retrieval fixtures. The tuner rejected it after a longer greedy completion changed tokens. The default uses eight keys.

See [configuration](CONFIGURATION.md) for trial settings and the [Radeon experiment log](DECODE-EXPERIMENTS.md) for workloads, controls and qualification results. Both benchmark models passed the paired 5% recovery check when the GPU clocks were controlled. The normal-clock Muse tests showed two launch-to-launch throughput bands on both builds. The 2× product-wide throughput target still needs verification.
