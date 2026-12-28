# RaptorLLM feature map

Start with a task and follow the links to its implementation and checks. Read the [agent guide](../AGENTS.md) before running tests that load models. See [desktop installation and verification](DESKTOP.md) for supported packages and storage locations.

[Models and downloads](#models-and-downloads) · [Chat and APIs](#chat-and-apis) · [Inference](#inference) · [Diagnostics and distribution](#diagnostics-and-distribution)

## Models and downloads

The [native desktop entry point](../crates/ocak-cli/src/desktop/main.rs) creates the Rust window, runtime and application state. The [desktop client](../crates/ocak-cli/src/desktop/client.rs) calls the [Axum routes](../crates/ocak-server/src/lib.rs) in process. Local desktop use requires no listening port.

| Task | Where to start | Tests or guide |
| --- | --- | --- |
| Browse curated picks or search Hugging Face | [Model Hub](../crates/ocak-cli/src/desktop/library.rs) reads the [curated catalog](../crates/ocak-cli/src/desktop/catalog.json) and queries the [Hugging Face routes](../crates/ocak-server/src/routes/hf.rs). | [Catalog integrity test](../crates/ocak-cli/src/desktop/library.rs) |
| Review a file, download all shards, resume a transfer, or chat with a completed model | Follow `review_files` and `downloads` in the [native library UI](../crates/ocak-cli/src/desktop/library.rs) into the [transfer implementation](../crates/ocak-server/src/hf.rs). CLI [`pull`](../crates/ocak-cli/src/hf.rs) provides terminal access. | [Chat handoff test](../crates/ocak-cli/src/desktop/library.rs) and [first conversation](../README.md#first-conversation) |
| Choose a download location or rescan existing libraries | [My models](../crates/ocak-cli/src/desktop/library.rs) manages [registered folders](../crates/ocak-server/src/folders.rs). The [GGUF catalog](../crates/ocak-gguf/src/catalog.rs) identifies models, shards and skipped files. | [Folder integration tests](../crates/ocak-server/tests/model_folders.rs) |
| Load, unload or delete a model, select a GPU or change the idle timeout | [My models](../crates/ocak-cli/src/desktop/library.rs) and [Settings](../crates/ocak-cli/src/desktop/ui.rs) use the [admin handlers](../crates/ocak-server/src/routes/admin.rs) and [server state](../crates/ocak-server/src/state.rs). | [Progress, idle and deletion tests](../crates/ocak-server/src/tests.rs) |
| Estimate fit or change a model's context window | [Context controls](../crates/ocak-cli/src/desktop/library.rs) save [per-model settings](../crates/ocak-server/src/contexts.rs). A changed size takes effect on reload. CLI [`assess`](../crates/ocak-cli/src/assess.rs) uses the [fit estimator](../crates/ocak-engine/src/fit.rs). | [Configuration](CONFIGURATION.md) |
| Configure Raptor Drive for a model | [Drive controls](../crates/ocak-cli/src/desktop/library.rs) call [pack management](../crates/ocak-server/src/drive.rs). The [drafter](../crates/ocak-engine/src/raptor.rs) proposes continuations for the target model to verify. | [Drive options and compatibility](RAPTOR-DRIVE.md) |

## Chat and APIs

Use **Settings → Inference API** to share the desktop model with other clients. The separate [`raptor-server` process](../crates/ocak-cli/src/bin/ocakd.rs) loads its own models. Both paths use the [server route table](../crates/ocak-server/src/lib.rs).

| Task | Where to start | Tests or guide |
| --- | --- | --- |
| Send or stop a reply, count tokens or adjust generation settings | [Chat](../crates/ocak-cli/src/desktop/chat.rs) builds the request. The [desktop client](../crates/ocak-cli/src/desktop/client.rs) decodes streamed events. Check the [chat handler](../crates/ocak-server/src/routes/openai.rs) for server limits. | [Conversation tests](../crates/ocak-cli/src/desktop/chat.rs) and [fragmented event tests](../crates/ocak-cli/src/desktop/client.rs) |
| Save, reopen or delete a conversation | [Recent](../crates/ocak-cli/src/desktop/chat.rs) reads the [chat store](../crates/ocak-server/src/routes/chats.rs). Check the revision on updates. The desktop keeps chat records separate from request telemetry. | [Files and compatibility](DESKTOP.md#files-and-compatibility) |
| Attach files or transcribe audio | Follow the [file picker](../crates/ocak-cli/src/desktop/chat.rs) through [attachments](../crates/ocak-server/src/routes/attachments.rs), [document extraction](../crates/ocak-server/src/documents/) or [vision](../crates/ocak-server/src/vision.rs). Standalone [audio transcription](../crates/ocak-server/src/routes/audio.rs) uses a separate API. | [Attachment tests](../crates/ocak-cli/src/desktop/client.rs) and [audio tests](../crates/ocak-engine/tests/hostile_audio.rs) |
| Integrate an API client or coding agent | [OpenAI routes](../crates/ocak-server/src/routes/openai.rs) handle chat, completions and embeddings. [Anthropic routes](../crates/ocak-server/src/routes/anthropic.rs) handle messages and token counts. CLI [`connect`](../crates/ocak-cli/src/connect.rs) configures clients. | [Server reference](SERVER.md) |
| Share inference with another client | [Settings](../crates/ocak-cli/src/desktop/ui.rs) controls the [guest listener](../crates/ocak-server/src/sharing.rs). Review [host access checks](../crates/ocak-server/src/security.rs) and the inference route allowlist before changing access. | [Sharing integration tests](../crates/ocak-server/tests/sharing.rs) |

## Inference

| Task | Where to start | Tests or guide |
| --- | --- | --- |
| Recognize a model and render a prompt | Follow the [GGUF reader](../crates/ocak-gguf/src/gguf.rs), [architecture registry](../crates/ocak-engine/src/arch.rs), [tokenizer](../crates/ocak-tok/src/tokenizer.rs) and [chat templates](../crates/ocak-tok/src/template.rs). | [Supported models](MODELS.md) |
| Generate tokens or constrain JSON output | The [single-request loop](../crates/ocak-engine/src/engine/generate.rs) uses [sampling](../crates/ocak-engine/src/sampler.rs) and [JSON constraints](../crates/ocak-engine/src/engine/json.rs). For concurrent requests follow the [batcher](../crates/ocak-server/src/batch.rs) into [slots](../crates/ocak-engine/src/engine/slots.rs). | [Synthetic executor tests](../crates/ocak-engine/tests/cpu_synth.rs) |
| Trace speculative decoding | Follow [draft selection](../crates/ocak-engine/src/engine/drafts.rs), [native prediction heads](../crates/ocak-engine/src/mtp.rs), [DFlash](../crates/ocak-engine/src/dflash.rs) or [Drive](../crates/ocak-engine/src/raptor.rs) into the [decode loop](../crates/ocak-engine/src/engine/generate.rs). The [cost gates](../crates/ocak-engine/src/draft_gate.rs) control eligible draft lengths. | [Engine tests](../crates/ocak-engine/src/engine/tests.rs) |
| Investigate a repeated span or a recycled token | [Prompt lookup](../crates/ocak-engine/src/lookup.rs) prefers a matching suffix. On eligible greedy misses, three consistent earlier transitions can propose one successor. Check the [step trace](../crates/ocak-engine/src/engine/profile.rs) for the proposal and its verification result. | [Recency tests](../crates/ocak-engine/src/lookup/recency.rs) and [decode experiments](DECODE-EXPERIMENTS.md) |
| Diagnose memory placement or expert caching | [Free GPU memory](../crates/ocak-engine/src/gpu_mem.rs) informs the [memory plan](../crates/ocak-engine/src/engine/memory.rs). Trace allocations through the [Vulkan loader](../crates/ocak-engine/src/vk_exec/load.rs), [Qwen4 executor](../crates/ocak-engine/src/qwen4_vk.rs) and [expert cache](../crates/ocak-engine/src/expert_cache.rs). | [Placement measurements](RDNA4-PLACEMENT.md) |
| Change KV storage or prompt reuse | See [paged KV](../crates/ocak-kv/src/lib.rs), [Vulkan KV layouts](../crates/ocak-engine/src/vk_exec/kv.rs) and [prefix snapshots](../crates/ocak-engine/src/engine/prefix.rs). | [KV quality and speed comparison](KV-COMPARISON.md) |
| Trace execution on a device | Follow the [CPU](../crates/ocak-engine/src/cpu_exec.rs), [HIP](../crates/ocak-engine/src/hip_exec.rs) or [Vulkan](../crates/ocak-engine/src/vk_exec.rs) executor. Vulkan [command recording](../crates/ocak-vk/src/recorder/) dispatches [compute shaders](../crates/ocak-vk/shaders/). | [Vulkan tests](../crates/ocak-vk/src/tests.rs) and [GPU testing](GPU-TESTING.md) |

## Diagnostics and distribution

| Task | Where to start | Tests or guide |
| --- | --- | --- |
| Run from a terminal | The [CLI](../crates/ocak-cli/src/bin/ocak.rs) executes [`run`](../crates/ocak-cli/src/run.rs) locally. [`chat`](../crates/ocak-cli/src/chat.rs) and [`top`](../crates/ocak-cli/src/top.rs) talk to a server. | [Command line and API](../README.md#command-line-and-api) |
| Inspect recent runs, hardware or model placement | [Performance](../crates/ocak-cli/src/desktop/ui.rs) reads status, request traces and the engine profile. [Telemetry](../crates/ocak-server/src/telemetry.rs) and the [trace journal](../crates/ocak-server/src/telemetry/journal.rs) share inference records across desktop, server and CLI sessions. | [Telemetry persistence and privacy tests](../crates/ocak-server/src/telemetry.rs) |
| Compare two saved runs | [Request history](../crates/ocak-cli/src/desktop/runs.rs) pins runs by ID across filtering and paging. Check the comparison rules before interpreting changes in prefill, decode or accepted drafts per millisecond. Matching settings alone cannot establish output parity. | [Run comparison tests](../crates/ocak-cli/src/desktop/runs.rs) |
| Compare inference builds or tune placement | Start with the [GPU benchmark](../scripts/gpu_bench.py), [placement tuner](../scripts/tune_placement.py) or [runtime calibration](../scripts/tune_runtime.py). Check the [experiment log](DECODE-EXPERIMENTS.md) before repeating a study. | [Benchmark](../scripts/test_gpu_bench.py), [placement](../scripts/test_tune_placement.py) and [runtime tests](../scripts/test_runtime.py) |
| Build and update the native app | The [binary definitions](../crates/ocak-cli/Cargo.toml) cover the desktop, CLI and headless server. The [packager](../crates/raptor-package/src/main.rs) builds Windows and Linux packages using [third-party notices](../crates/raptor-package/src/bin/raptor-notices.rs). The [Windows setup and updater](../crates/raptor-package/src/bin/raptor-setup.rs) handle local installation. | [Package workflow](../.github/workflows/packages.yml) and [Windows smoke tests](../ci/smoke_windows.py) |
| Publish a separately versioned Drive pack | Follow the [pack tooling](../scripts/drafters.py) and [catalog](../drive/README.md). The [runtime version](../drive/version.txt) belongs to the engine release. | [Pack tests](../scripts/test_drafters.py) and [release guide](DRAFTER-RELEASES.md) |

Keep this map focused on implemented features. Use the [architecture guide](ARCHITECTURE.md) for crate internals and the [historical gap register](FEATURE-GAPS.md) for earlier browser comparisons.
