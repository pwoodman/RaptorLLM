# Blood migration inventory

**The migration is partial.** The Blood feature executes real scheduling, verification, model-reading and tokenizer algorithms. The single-request driver can now ask for an anchor, context shift, draft attempt, MTP pair or ordinary forward separately. Rust still executes significant policy and model logic. The [desktop and installer](BLOOD.md#desktop-and-distribution) also use Blood in the native x64 product build. Enabling Blood alone cannot establish whole-engine parity.

The starting worktree at `36adc97` plus local changes had 251 Rust files, 16 Blood files including the manifest, 156 compute shaders, four GLSL and two shader include files, one C file, one C++ file, four vendor patches, 42 Python files and four PowerShell files. The current totals below include the local additions. See [build instructions](BLOOD.md), [hardware interface](BLOOD-HARDWARE.md), [architecture](ARCHITECTURE.md), [feature map](FEATURE-MAP.md) and [experiment evidence](DECODE-EXPERIMENTS.md).

[Ownership](#implementation-ownership) · [Native interfaces](#native-interfaces-and-hot-paths) · [Dependencies](#external-inference-dependencies) · [Counts](#source-counts) · [ABI index](#abi-index) · [Cargo graph](#dependency-index) · [All files](#file-index)

## Reading the inventory

| Class | Meaning |
| --- | --- |
| A | Algorithm implemented in Blood. The corresponding host file may still have a Rust reference or additional work. |
| B | Portable logic that can move now, including reference implementations and development utilities. |
| C | Requires supporting work such as a tensor graph, tokenizer data model, codec or compatible protocol. |
| D | Native interface for Rust object lifetimes, OS services, transport, toolchains or a required library ABI. |
| E | Hardware-specific kernels, intrinsics, driver calls, shader compilation or device resources. |
| U | Generated numerical data from pinned upstream sources. Excluded from implementation credit. |
| G | Verified compiler or runtime blocker. None established by this audit. |

A slash means a file mixes responsibilities. B and C indicate outstanding migration work even when a file also carries D or E. The classes describe the dominant responsibilities at file granularity. They do not authorize retaining every line in a mixed file. Python, shell, PowerShell and CI helpers remain development tools. A B classification there does not make them runtime requirements.

## Implementation ownership

Names in the Blood column refer to modules in the [shared package](../crates/raptor-engine/blood/). The ABI index connects each to its exact binding files. Checks identify test coverage and required comparisons. Consult the [integrated test results](DECODE-EXPERIMENTS.md#windows-acceptance-and-decision) for actual hardware runs. A test entry in the source does not establish that it passed on a particular device.

| Component | Blood ownership | Remaining implementation, duplicate paths and prerequisites | Verification |
| --- | --- | --- | --- |
| CPU tensors | `cpu_ops` uses SIMD for RMS normalization and signed Walsh transforms. | Rust dispatches slices, handles attention and retains transcendental operations for numerical agreement. | Check row tails, head boundaries, inverse transforms and scalar comparisons in the CPU library tests. |
| Model layout and conversion | `model_config` walks each layer and validates expert geometry. `matrix` checks a named adapter range. `shrink` selects projections, computes savings and chooses output suffixes. | Rust decodes GGUF metadata, indexes JSON records, synchronizes seek/read and streams quantization windows. | Exercise geometry boundaries, concurrent BF16/F32 reads and synthetic conversion with both feature sets. |
| Speech and media | `audio_features` handles framing, mel filters, packing and standardization. `asr` detects pauses, loops and transcript boundaries. `encoder_math` handles GELU and normalization. `media` expands prompt positions, keys and rotary offsets. | Audio codecs, FFT, scalar log conversion, encoder graphs, device buffers and host prefill calls remain native. | Test padded and short waveforms, silence, token fragments, grid extents and cache reuse inside a media span. |
| Diffusion | `diffusion` samples CPU rows, advances per-request noise, ranks entropy and decides convergence. `canvas_gpu` checks page counts, allocation sizes and position limits before upload. | The host owns model outputs, embeddings and dispatch. GPU selection runs in a compute shader. | Exercise fixed seeds, masked logits, entropy ties and stopping limits. |
| Document and turn policy | `server_policy` chooses one-shot reasoning mode and validates document fields, spreadsheet gaps, image filters and expansion limits. | Rust owns XML and PDF parsing, codecs, buffers and response assembly. | Run server document, malicious input and response fixtures. |
| Recurrent checkpoints | `checkpoints` computes rolling page keys and ordered prefill snapshot positions. | [Cache host](../crates/raptor-engine/src/engine/prefix.rs) stores executor state, skips existing entries and evicts by budget. | Page and interval boundaries, high token IDs, partial prefixes and cached offsets against the Rust reference. |
| Starter suggestions and About | `starter` applies fit thresholds and selects alternatives. `desktop` validates backend labels and versions. | [Catalogue](../crates/raptor-server/src/starter.rs) decodes headers and supplies placement reports. [About](../crates/raptor-app/src/desktop/about.rs) draws the window. | Memory and disk boundaries, shared GPU and CPU cases, vision fallback and unknown backend strings. |
| Solo prompt evaluation | `prefill` merges recurrent, edit and turn checkpoints, splits non-interruptible work, chooses MTP tail collection and submits segments. | Rust [generate](../crates/raptor-engine/src/engine/generate.rs) supplies snapshots, images, page handles, request checks and warm-up calls. [Round](../crates/raptor-engine/src/engine/round.rs) retains a Rust segment scheduler. | Segment parity across cache offsets and chunk sizes, malformed boundaries, aborted submission and retry, [control tests](../crates/raptor-engine/src/engine/control_tests.rs). |
| Single-request decoding | `generation` owns stage transitions, budgets, shift dimensions, eligibility, lookup cooldown, Drive bounds and fallbacks. | Rust still handles admission options, slot handoff, cancellation and deadline reads, token delivery, proposal construction and executor calls. The Rust driver and plan reference remain available. | Round transitions, fallback termination, source-plan combinations, shift and handoff cases. |
| Verification and rollback | `commit` owns the accepted prefix, EOG exclusion, stop retention, restore index, bonus or correction token and chain feedback. | Rust lends the sampler, handles callback errors, applies recurrent restore, warms MTP and injects DFlash taps. The Rust reference distinguishes probabilistic rejection from an equal token ID. | Direct and sampled parity, stops, rejection, panic recovery, missing bonus, synthetic DFlash and native MTP comparisons. |
| Sampling and constraints | `sampling`, `candidates`, `logprobs`, `grammar` and `stop` implement raw log-softmax, stable top-k, draws, penalties, candidate filtering, target verification, JSON masks, reasoning limits and streaming matches. | Rust [sampler](../crates/raptor-engine/src/sampler.rs) keeps parameters, recent IDs, seed state and reference code. Rust owns response formatting, [schema compilation](../crates/raptor-tok/src/schema.rs), mask caches, token markers and stop output storage. | RNG and row parity, grammar and schema fixtures, stop precedence, [constrained Drive](../crates/raptor-engine/src/engine/constrained_drive_tests.rs). |
| Speculation | `depth`, `pace`, `lookup`, `dflash` choose widths and retries, match suffixes, plan draft windows and score BF16 selector tables. | Rust [draft gate](../crates/raptor-engine/src/draft_gate.rs), [lookup](../crates/raptor-engine/src/lookup.rs), [Drive](../crates/raptor-engine/src/raptor.rs), [MTP](../crates/raptor-engine/src/mtp.rs) and [DFlash](../crates/raptor-engine/src/dflash.rs) keep references, model state, attribution, gates, cost observations and device recording. | Gate, suffix, selector and constrained-draft tests. Compare cost per committed token and greedy token hashes. |
| Raptor Drive | `training` classifies prompts and computes family consensus, prefix thresholds and rank. `drive` indexes both pack formats, gates legacy predictions, selects bindings, compares up to eight recent continuations, searches profile fallbacks and filters numeric, delimiter and end tokens. | [Rust](../crates/raptor-engine/src/raptor/domains.rs) encodes prompt bindings, groups training examples, selects calibration trials and retains reference algorithms. The [adapter](../crates/raptor-engine/src/raptor/drive.rs) lends offsets and token bytes. Serialization, pack validation, journal and device calls stay in Rust. | Compare family votes, local consensus, duplicate ordinals, profile priority, native gates and constrained proposals. |
| Concurrent execution | `slots` plans active rows, epochs, pages, MTP depth and segment boundaries. It dispatches sampling, page reservation, exhaustion handling and final text draining in slot order. `schedule` and `requests` bound admission and route work. | Rust [batch plan](../crates/raptor-engine/src/engine/batch_plan.rs) preserves the reference. [Slots](../crates/raptor-engine/src/engine/slots.rs) and [server batcher](../crates/raptor-server/src/batch.rs) own queues, mutable sequences, sampling, cancellation, handover and device calls. | Batch-plan comparisons, mixed slot budgets, server tests. A synthetic interleaved prefill test checks retries. Fairness under sustained load needs separate evidence. |
| KV and memory | `pager`, `placement`, `schedule` implement page matching and eviction, placement budgets, expert slot allocation, prefix checkpoint choices, KV caps and pacing. `memory` handles dense spill and FFN splits, expert overflow, KV geometry, ring sizing, lease limits, wrapped tables and safe resume points. | [Rust pager](../crates/raptor-kv/src/lib.rs), [prefix handling](../crates/raptor-engine/src/engine/prefix.rs), [memory planning](../crates/raptor-engine/src/engine/memory.rs) and [expert cache](../crates/raptor-engine/src/expert_cache.rs) keep reference paths, model-specific sizing, disk state, device synchronization, the SWA lease queue and telemetry. | Page ownership, eviction, retained windows, dense split comparisons, fixed allocation and expert budget boundaries. Check dedicated and shared memory on hardware. |
| GGUF and models | `gguf` validates headers, metadata spans, typed arrays, shard suffixes, 32 quantization layouts, tensor dimensions, offsets and byte ranges. | [Reader](../crates/raptor-gguf/src/gguf.rs) and [binding](../crates/raptor-gguf/src/blood.rs) retain reference parsing, mapping, named value materialization, file discovery and shard joining. CPU block definitions, [catalog](../crates/raptor-gguf/src/catalog.rs), architecture registry, configuration, local draft matching and SafeTensors stay Rust. | Typed metadata parity with partial headers, shard suffixes, malformed tensor tests, catalog pairing and model folders. |
| Text input and output | `tokenize` and `merge` handle text cleanup, special spans, ASCII classification, pre-token boundaries, metaspace, fallback IDs, merge ranking, byte-level BPE and incremental UTF-8. | [Tokenizer](../crates/raptor-tok/src/tokenizer.rs) and [bindings](../crates/raptor-tok/src/blood.rs) retain reference paths, vocabulary ownership, Unicode classes, tokenizer-specific transformations and SentencePiece dictionary scoring. [Chat templates](../crates/raptor-tok/src/template.rs) still use MiniJinja. | Unicode, overlaps, unknowns, fragmented UTF-8, literal fences, hostile templates and tokenizer fixtures. |
| Qwen4 and dense Vulkan | `qwen_graph` emits chunk pass and copy plans, mixer modes, FFN liveness, consecutive attention indexing, verification and recurrent rollback strategy. `vulkan` sizes dense scratch and selects terminal rows and split points. | [Qwen4 recorder](../crates/raptor-engine/src/qwen4_vk.rs) and [dense recorder](../crates/raptor-engine/src/vk_exec.rs) still construct and record operations, own tensors, snapshots and transfers. A general graph representation with explicit buffer lifetimes remains necessary. | [Qwen chunk and verification tests](../crates/raptor-engine/src/qwen4_vk/graph.rs), [dense planner](../crates/raptor-engine/src/vk_exec/graph.rs), Vulkan unit tests and trained-model comparisons. |
| Other executors | Shared scheduling, placement and sampler algorithms apply where the executor supports them. | Rust model implementations, CPU math, HIP graph recording, audio encoders, vision projectors, canvas denoising, recurrent and hybrid architectures need validated graph operators, precision contracts and parity fixtures. CPU SIMD and GPU kernels remain native. | CPU synthetic models, hostile input tests, Vulkan and HIP fixtures. The approved real models cover only part of this surface. |
| Application | `requests` selects CLI input, context sizes, trimming, effort, JSON and template flags, protected reasoning budgets, queue limits and solo routing. `stream` scans fragmented markers and chooses content, reasoning and tool transitions. [History](../crates/raptor-engine/blood/history.blood) orders files, applies cursors, preserves deletion markers and commits revisions. [Fleet transport](../crates/raptor-engine/blood/transport.blood) decodes chunked bodies. | [CLI](../crates/raptor-app/src/bin/raptor_cli.rs), [server](../crates/raptor-server/src/lib.rs) and [state](../crates/raptor-server/src/state.rs) keep argument parsing, configuration, JSON bodies, HTTP transport, response construction, sessions, logging, downloads, attachments and metrics. Rust request and stream references remain. | Routing permutations, context limits, fragmented messages, server and package acceptance. |
| Desktop, distribution and tools | [Blood](../crates/raptor-engine/blood/desktop.blood) drives the frame sequence, navigation, window configuration, chat edits, shortcut targeting, task ranking and code fences. [Text rendering](../crates/raptor-engine/blood/rich_text.blood) chooses spans, links, colors and fonts. [Distribution](../crates/raptor-package/blood/package_plan.blood) selects x86-64 assets, shortcut targets and Linux metadata. [Archive code](../crates/raptor-package/blood/archive.blood) writes Debian ar, ZIP and compressed tar and verifies ZIP entries before staging them. [Setup](../crates/raptor-package/blood/installer.blood) selects upgrades, validates payloads and drives install and rollback. | The [native UI](../crates/raptor-app/src/desktop/ui.rs) still paints controls and calls model and session services. The [package host](../crates/raptor-package/src/lib.rs) binds Blood to Rust filesystem, digest, HTTPS and shell operations. The [offline Blood trace tool](EXPERT-REPLAY.md#offline-blood-replay) computes expert priorities and replays pinning and bank choices. Python validates the trace files and writes reports. The [Blood codebook generator](KV-COMPARISON.md#verify-the-kv-codebooks) fits the KV centroids from seeded synthetic samples. [KV and depth metrics](KV-COMPARISON.md#score-probes-with-blood) use the same executable. Benchmarks, fixture builders, experiment code, CI and release checks are separate tools. | Architecture, DLL digest, notices, portable and installer smoke, native window, API, cancellation and unload checks in [desktop validation](DESKTOP.md). |

## Native interfaces and hot paths

- All Blood exports use borrowed slices, fixed-layout records or scalar arguments. The native Cargo build emits `raptor.h`. Match argument order, widths, mutability and lifetime before changing the bindings. The runtime trap check lives in [the shared Rust library](../crates/raptor-engine/blood/lib.rs). Callback addresses are synchronous 64-bit values and must never escape their request. The inventory checks names only.
- Text prefill crosses once per request and calls Rust once per segment. The solo driver calls Rust for each requested action. Preselected verification streams a matched range in one callback. Stateful CPU sampling alternates draw and emit callbacks because the sampled history changes after each accepted token. An early EOG restores the row before that token, while a stop in visible text retains its row. Cancellation reads and stream I/O remain host operations.
- Tokenization lends rank tables and scratch for a complete BPE fragment. SentencePiece can call Rust for each pair. JSON masking scans vocabulary bytes in Blood. Parser updates, reasoning checks, stop matching, gate observations, page operations and stream scans can still cross per token, per byte or per chunk. A whole Qwen4 chunk shares one layer plan. Individual Vulkan command recordings and HIP runtime calls stay native.
- The [desktop renderer](../crates/raptor-app/src/desktop/interface.rs) reads a layout once and requests each next frame operation with updated UI state. The installer uses a separate embedded library so it can install onto an empty machine.

## External inference dependencies

## Implementation boundaries

In Blood builds, architecture metadata, admission and eviction decisions, model switch confirmation, hardware interpretation, preset parsing, document selection and text layout, RTF decoding, buffered OpenAI event generation and shader codebook packing now run in Blood. Rust retains live state, locks, hardware reads, archive and XML decoders, HTTP transport and backpressure. The generated GGML constants carry upstream attribution. The packaging host still handles filesystem handles, cryptographic checks, Windows dialogs and shell operations. Portable builds and their policy duplicates remain until supported builds can require Blood.

These ownership categories describe current execution, without certifying independent provenance. The default executors still require source replacement and regression testing. Unresolved native code and compatibility paths do not count as Blood migration.

The default build uses Raptor Vulkan, HIP and CPU implementations. On x86-64 Windows and GNU/Linux, an [optional executor](OFFICIAL-RUNTIME.md) loads official llama.cpp libraries in process. Blood plans expert placement and retains generation policy. Rust manages the shared library and session lifetime. A C adapter translates calls to the pinned public API. The legacy vendor experiments describe earlier revisions only.

Other inference dependencies include `half`, `bytemuck` and `rayon` for tensor and CPU work, `ash`, HIP runtime libraries and HIPRTC for device execution, `memmap2` and OS bindings for storage, Unicode crates and MiniJinja for tokenizer and template compatibility, and Symphonia and Opus for audio decoding. Serde, Axum, Tokio, document and image libraries support application requests. The Blood compiler and runtime, Clang, GPU SDKs, and shader tools are outside Cargo's dependency graph. The separate CubeCL experiment is development-only.

## Refresh and interpretation

Run from the worktree root with Python 3.11 or later.

```powershell
python scripts/blood_inventory.py --write
python scripts/blood_inventory.py --check
python scripts/blood_inventory.py --json
```

The [generator](../scripts/blood_inventory.py) reads tracked and non-ignored untracked files from Git and counts physical lines, including comments, inline tests, feature alternatives and patch context. Separate test files, examples, CI workflows, tool manifests, build scripts and template fixtures count as development inputs. All implementation Blood modules count once. The package manifest contributes no Blood implementation lines. Data catalogs, binary fixtures, weights, saved reports, build output, generated headers and documentation are excluded. Lockfile package versions are enumerated separately.

Portable inference includes shared execution policy, model loading, tokenizer, KV, model math and CPU orchestration. GPU recorders and mixed native executors remain separate because their portable and device portions coexist in the same files. The overall inference total includes both of those groups. Application includes shared request and stream policies even though their bindings live inside the engine crate. The source shares measure language composition only. The ownership table identifies what runs in Blood and where substantial Rust implementations remain. Neither line share nor the number of exports measures migration completion, latency or output quality.

<!-- generated by scripts/blood_inventory.py -->

## Source counts

| Scope | Files | Lines | Blood files | Blood lines | Blood share of lines |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portable inference | 126 | 65,527 | 39 | 5,637 | 8.60% |
| Executors and native interfaces | 39 | 35,865 | 0 | 0 | 0.00% |
| GPU backends and shader source | 142 | 42,712 | 0 | 0 | 0.00% |
| CLI, API and application logic | 64 | 28,030 | 13 | 1,407 | 5.02% |
| Desktop and distribution | 29 | 12,157 | 5 | 834 | 6.86% |
| Development, tests and build | 131 | 27,808 | 3 | 608 | 2.19% |
| Overall inference including GPU | 307 | 144,104 | 39 | 5,637 | 3.91% |
| Application including desktop | 93 | 40,187 | 18 | 2,241 | 5.58% |
| All inventoried project source | 531 | 212,099 | 60 | 8,486 | 4.00% |

File counts by language include build inputs and test sources.

Blood 64, C 1, GLSL 114, PowerShell 3, Python 51, Rust 264, Shell 8, TOML 18, YAML 8.

## ABI index

The Blood packages declare 202 named exports. Each row associates the exact export names with the Rust files declaring them. An export without a Rust declaration may be used inside Blood.

| Blood source | Rust declarations | Symbols |
| --- | --- | --- |
| [crates/raptor-engine/blood/architecture.blood](../crates/raptor-engine/blood/architecture.blood) | [crates/raptor-engine/src/arch.rs](../crates/raptor-engine/src/arch.rs) | `raptor_network` |
| [crates/raptor-engine/blood/asr.blood](../crates/raptor-engine/blood/asr.blood) | [crates/raptor-engine/src/audio/asr.rs](../crates/raptor-engine/src/audio/asr.rs) | `raptor_asr_boundary`, `raptor_asr_cut`, `raptor_asr_looping`, `raptor_asr_piece`, `raptor_asr_silent` |
| [crates/raptor-engine/blood/audio_features.blood](../crates/raptor-engine/blood/audio_features.blood) | [crates/raptor-engine/src/audio/mel.rs](../crates/raptor-engine/src/audio/mel.rs) | `raptor_audio_bands`, `raptor_audio_frame`, `raptor_audio_pack`, `raptor_audio_plan`, `raptor_audio_standardize` |
| [crates/raptor-engine/blood/candidates.blood](../crates/raptor-engine/blood/candidates.blood) | [crates/raptor-engine/src/blood/sampler.rs](../crates/raptor-engine/src/blood/sampler.rs) | `raptor_decode_rows_v2` |
| [crates/raptor-engine/blood/canvas_gpu.blood](../crates/raptor-engine/blood/canvas_gpu.blood) | [crates/raptor-engine/src/vk_exec/canvas.rs](../crates/raptor-engine/src/vk_exec/canvas.rs) | `raptor_canvas_end`, `raptor_canvas_grid` |
| [crates/raptor-engine/blood/checkpoints.blood](../crates/raptor-engine/blood/checkpoints.blood) | [crates/raptor-engine/src/engine/prefix.rs](../crates/raptor-engine/src/engine/prefix.rs) | `raptor_prefix_keys`, `raptor_snap_points` |
| [crates/raptor-engine/blood/codebook.blood](../crates/raptor-engine/blood/codebook.blood) | [crates/raptor-gguf/src/iq_tables.rs](../crates/raptor-gguf/src/iq_tables.rs) | `raptor_iq_lanes` |
| [crates/raptor-engine/blood/commit.blood](../crates/raptor-engine/blood/commit.blood) | [crates/raptor-engine/src/engine/round.rs](../crates/raptor-engine/src/engine/round.rs) | `raptor_commit_rows` |
| [crates/raptor-engine/blood/cpu_ops.blood](../crates/raptor-engine/blood/cpu_ops.blood) | [crates/raptor-cpu/src/ops.rs](../crates/raptor-cpu/src/ops.rs) | `raptor_cpu_hadamard`, `raptor_cpu_head_rms`, `raptor_cpu_rms` |
| [crates/raptor-engine/blood/depth.blood](../crates/raptor-engine/blood/depth.blood) | [crates/raptor-engine/src/blood/gates.rs](../crates/raptor-engine/src/blood/gates.rs) | `raptor_chain_depth`, `raptor_choose`, `raptor_length`, `raptor_observe`, `raptor_rate`, `raptor_safe_depth` |
| [crates/raptor-engine/blood/desktop.blood](../crates/raptor-engine/blood/desktop.blood) | [crates/raptor-app/src/desktop/about.rs](../crates/raptor-app/src/desktop/about.rs) | `raptor_backend_label`, `raptor_display_version` |
| [crates/raptor-engine/blood/desktop.blood](../crates/raptor-engine/blood/desktop.blood) | [crates/raptor-app/src/desktop/chat.rs](../crates/raptor-app/src/desktop/chat.rs) | `raptor_chat_edit`, `raptor_chat_shortcut` |
| [crates/raptor-engine/blood/desktop.blood](../crates/raptor-engine/blood/desktop.blood) | [crates/raptor-app/src/desktop/interface.rs](../crates/raptor-app/src/desktop/interface.rs) | `raptor_desktop_next`, `raptor_interface`, `raptor_workspace` |
| [crates/raptor-engine/blood/desktop.blood](../crates/raptor-engine/blood/desktop.blood) | [crates/raptor-app/src/desktop/markdown.rs](../crates/raptor-app/src/desktop/markdown.rs) | `raptor_message_block` |
| [crates/raptor-engine/blood/desktop.blood](../crates/raptor-engine/blood/desktop.blood) | [crates/raptor-app/src/desktop/onboarding.rs](../crates/raptor-app/src/desktop/onboarding.rs) | `raptor_setup_rank` |
| [crates/raptor-engine/blood/dflash.blood](../crates/raptor-engine/blood/dflash.blood) | [crates/raptor-engine/src/blood/dflash.rs](../crates/raptor-engine/src/blood/dflash.rs) | `raptor_place`, `raptor_selector`, `raptor_window` |
| [crates/raptor-engine/blood/diffusion.blood](../crates/raptor-engine/blood/diffusion.blood) | [crates/raptor-engine/src/canvas.rs](../crates/raptor-engine/src/canvas.rs) | `raptor_diffuse`, `raptor_diffusion_row` |
| [crates/raptor-engine/blood/document_parts.blood](../crates/raptor-engine/blood/document_parts.blood) | [crates/raptor-server/src/documents/zip.rs](../crates/raptor-server/src/documents/zip.rs) | `raptor_document_claim`, `raptor_document_target` |
| [crates/raptor-engine/blood/drive.blood](../crates/raptor-engine/blood/drive.blood) | [crates/raptor-engine/src/raptor/drive.rs](../crates/raptor-engine/src/raptor/drive.rs) | `raptor_drive_index`, `raptor_drive_legacy`, `raptor_drive_predict` |
| [crates/raptor-engine/blood/encoder_math.blood](../crates/raptor-engine/blood/encoder_math.blood) | [crates/raptor-engine/src/nn.rs](../crates/raptor-engine/src/nn.rs) | `raptor_encoder_gelu`, `raptor_encoder_norm` |
| [crates/raptor-engine/blood/generation.blood](../crates/raptor-engine/blood/generation.blood) | No direct declaration | `raptor_lookup_ready` |
| [crates/raptor-engine/blood/generation.blood](../crates/raptor-engine/blood/generation.blood) | [crates/raptor-engine/src/engine/round.rs](../crates/raptor-engine/src/engine/round.rs) | `raptor_draft_plan`, `raptor_feedback`, `raptor_generate` |
| [crates/raptor-engine/blood/gguf.blood](../crates/raptor-engine/blood/gguf.blood) | [crates/raptor-gguf/src/blood.rs](../crates/raptor-gguf/src/blood.rs) | `raptor_attributes`, `raptor_float_array`, `raptor_header`, `raptor_integer_array`, `raptor_shard`, `raptor_string_ends`, `raptor_tensor_descriptors` |
| [crates/raptor-engine/blood/grammar.blood](../crates/raptor-engine/blood/grammar.blood) | [crates/raptor-tok/src/blood_grammar.rs](../crates/raptor-tok/src/blood_grammar.rs) | `raptor_json_byte`, `raptor_json_complete`, `raptor_json_mask`, `raptor_reasoning_next`, `raptor_reasoning_observe` |
| [crates/raptor-engine/blood/hardware.blood](../crates/raptor-engine/blood/hardware.blood) | [crates/raptor-sysfs/src/amdgpu.rs](../crates/raptor-sysfs/src/amdgpu.rs) | `raptor_gpu_memory`, `raptor_host_memory` |
| [crates/raptor-engine/blood/history.blood](../crates/raptor-engine/blood/history.blood) | [crates/raptor-server/src/routes/chats.rs](../crates/raptor-server/src/routes/chats.rs) | `raptor_chat_commit`, `raptor_chat_id`, `raptor_history_index`, `raptor_history_read` |
| [crates/raptor-engine/blood/logprobs.blood](../crates/raptor-engine/blood/logprobs.blood) | [crates/raptor-engine/src/sampler.rs](../crates/raptor-engine/src/sampler.rs) | `raptor_logprobs` |
| [crates/raptor-engine/blood/lookup.blood](../crates/raptor-engine/blood/lookup.blood) | [crates/raptor-engine/src/blood.rs](../crates/raptor-engine/src/blood.rs) | `raptor_block`, `raptor_lookup`, `raptor_lookup_step`, `raptor_lookup_turn`, `raptor_lookup_worth`, `raptor_successor`, `raptor_suffix` |
| [crates/raptor-engine/blood/markup.blood](../crates/raptor-engine/blood/markup.blood) | [crates/raptor-server/src/documents/html.rs](../crates/raptor-server/src/documents/html.rs) | `raptor_markup` |
| [crates/raptor-engine/blood/matrix.blood](../crates/raptor-engine/blood/matrix.blood) | [crates/raptor-engine/src/safetensors.rs](../crates/raptor-engine/src/safetensors.rs) | `raptor_matrix_range` |
| [crates/raptor-engine/blood/media.blood](../crates/raptor-engine/blood/media.blood) | [crates/raptor-engine/src/engine/images.rs](../crates/raptor-engine/src/engine/images.rs) | `raptor_media_layout` |
| [crates/raptor-engine/blood/memory.blood](../crates/raptor-engine/blood/memory.blood) | [crates/raptor-engine/src/engine/memory.rs](../crates/raptor-engine/src/engine/memory.rs) | `raptor_expert_overflow`, `raptor_kv_geometry` |
| [crates/raptor-engine/blood/memory.blood](../crates/raptor-engine/blood/memory.blood) | [crates/raptor-engine/src/engine/stock.rs](../crates/raptor-engine/src/engine/stock.rs) | `raptor_stock_placement` |
| [crates/raptor-engine/blood/memory.blood](../crates/raptor-engine/blood/memory.blood) | [crates/raptor-engine/src/fit.rs](../crates/raptor-engine/src/fit.rs) | `raptor_dense_resident`, `raptor_dense_split` |
| [crates/raptor-engine/blood/memory.blood](../crates/raptor-engine/blood/memory.blood) | [crates/raptor-engine/src/swa_pool.rs](../crates/raptor-engine/src/swa_pool.rs) | `raptor_swa_fit`, `raptor_swa_holds`, `raptor_swa_plan`, `raptor_swa_resume`, `raptor_swa_table` |
| [crates/raptor-engine/blood/merge.blood](../crates/raptor-engine/blood/merge.blood) | [crates/raptor-tok/src/blood.rs](../crates/raptor-tok/src/blood.rs) | `raptor_encode_bpe`, `raptor_merge`, `raptor_merge_rules` |
| [crates/raptor-engine/blood/model_config.blood](../crates/raptor-engine/blood/model_config.blood) | [crates/raptor-engine/src/config/geometry.rs](../crates/raptor-engine/src/config/geometry.rs) | `raptor_expert_width`, `raptor_grid_step`, `raptor_prepare_grid` |
| [crates/raptor-engine/blood/pace.blood](../crates/raptor-engine/blood/pace.blood) | [crates/raptor-engine/src/blood/gates.rs](../crates/raptor-engine/src/blood/gates.rs) | `raptor_step`, `raptor_turn` |
| [crates/raptor-engine/blood/pager.blood](../crates/raptor-engine/blood/pager.blood) | [crates/raptor-engine/src/blood/pager.rs](../crates/raptor-engine/src/blood/pager.rs) | `raptor_export_page`, `raptor_pager_alloc`, `raptor_pager_init`, `raptor_pager_insert`, `raptor_pager_match`, `raptor_pager_release` |
| [crates/raptor-engine/blood/placement.blood](../crates/raptor-engine/blood/placement.blood) | [crates/raptor-engine/src/expert_cache.rs](../crates/raptor-engine/src/expert_cache.rs) | `raptor_expert_plan` |
| [crates/raptor-engine/blood/placement.blood](../crates/raptor-engine/blood/placement.blood) | [crates/raptor-engine/src/gpu_mem.rs](../crates/raptor-engine/src/gpu_mem.rs) | `raptor_placement_budget` |
| [crates/raptor-engine/blood/placement.blood](../crates/raptor-engine/blood/placement.blood) | [crates/raptor-engine/src/lib.rs](../crates/raptor-engine/src/lib.rs) | `raptor_prefill_rows` |
| [crates/raptor-engine/blood/placement.blood](../crates/raptor-engine/blood/placement.blood) | [crates/raptor-engine/src/qwen4_vk.rs](../crates/raptor-engine/src/qwen4_vk.rs) | `raptor_affordable`, `raptor_head_slots`, `raptor_host_layers`, `raptor_promotions`, `raptor_route_layers` |
| [crates/raptor-engine/blood/placement.blood](../crates/raptor-engine/blood/placement.blood) | [crates/raptor-engine/src/seq_store.rs](../crates/raptor-engine/src/seq_store.rs) | `raptor_slot_capacity` |
| [crates/raptor-engine/blood/prefill.blood](../crates/raptor-engine/blood/prefill.blood) | [crates/raptor-engine/src/engine/round.rs](../crates/raptor-engine/src/engine/round.rs) | `raptor_prefill` |
| [crates/raptor-engine/blood/presets.blood](../crates/raptor-engine/blood/presets.blood) | [crates/raptor-gguf/src/preset.rs](../crates/raptor-gguf/src/preset.rs) | `raptor_presets` |
| [crates/raptor-engine/blood/qwen_graph.blood](../crates/raptor-engine/blood/qwen_graph.blood) | [crates/raptor-engine/src/qwen4_vk/graph.rs](../crates/raptor-engine/src/qwen4_vk/graph.rs) | `raptor_qwen_attention`, `raptor_qwen_graph`, `raptor_qwen_rollback`, `raptor_qwen_verify` |
| [crates/raptor-engine/blood/relay.blood](../crates/raptor-engine/blood/relay.blood) | [crates/raptor-server/src/routes/relay.rs](../crates/raptor-server/src/routes/relay.rs) | `raptor_relay_chat` |
| [crates/raptor-engine/blood/requests.blood](../crates/raptor-engine/blood/requests.blood) | [crates/raptor-engine/src/engine.rs](../crates/raptor-engine/src/engine.rs) | `raptor_reply_reserve`, `raptor_trim_prompt` |
| [crates/raptor-engine/blood/requests.blood](../crates/raptor-engine/blood/requests.blood) | [crates/raptor-engine/src/request.rs](../crates/raptor-engine/src/request.rs) | `raptor_cli_context`, `raptor_prompt_source`, `raptor_protected_reply`, `raptor_queue_ready`, `raptor_reasoning_limit`, `raptor_reply_plan`, `raptor_route_request`, `raptor_thinking` |
| [crates/raptor-engine/blood/residency.blood](../crates/raptor-engine/blood/residency.blood) | [crates/raptor-server/src/state/admission.rs](../crates/raptor-server/src/state/admission.rs) | `raptor_model_switch`, `raptor_share_budget` |
| [crates/raptor-engine/blood/residency.blood](../crates/raptor-engine/blood/residency.blood) | [crates/raptor-sysfs/src/governor.rs](../crates/raptor-sysfs/src/governor.rs) | `raptor_admit_model`, `raptor_idle_models`, `raptor_resident_bytes` |
| [crates/raptor-engine/blood/rich_text.blood](../crates/raptor-engine/blood/rich_text.blood) | [crates/raptor-app/src/desktop/markdown.rs](../crates/raptor-app/src/desktop/markdown.rs) | `raptor_paint_text` |
| [crates/raptor-engine/blood/rtf.blood](../crates/raptor-engine/blood/rtf.blood) | [crates/raptor-server/src/documents/rtf.rs](../crates/raptor-server/src/documents/rtf.rs) | `raptor_rtf_read` |
| [crates/raptor-engine/blood/sampling.blood](../crates/raptor-engine/blood/sampling.blood) | No direct declaration | `raptor_verify` |
| [crates/raptor-engine/blood/sampling.blood](../crates/raptor-engine/blood/sampling.blood) | [crates/raptor-engine/src/blood.rs](../crates/raptor-engine/src/blood.rs) | `raptor_prefix`, `raptor_propose` |
| [crates/raptor-engine/blood/sampling.blood](../crates/raptor-engine/blood/sampling.blood) | [crates/raptor-engine/src/blood.rs](../crates/raptor-engine/src/blood.rs), [crates/raptor-tok/src/blood_grammar.rs](../crates/raptor-tok/src/blood_grammar.rs) | `raptor_mask` |
| [crates/raptor-engine/blood/schedule.blood](../crates/raptor-engine/blood/schedule.blood) | [crates/raptor-engine/src/engine/memory.rs](../crates/raptor-engine/src/engine/memory.rs) | `raptor_host_kv`, `raptor_kv_pages` |
| [crates/raptor-engine/blood/schedule.blood](../crates/raptor-engine/blood/schedule.blood) | [crates/raptor-engine/src/engine/prefix.rs](../crates/raptor-engine/src/engine/prefix.rs) | `raptor_checkpoint`, `raptor_keep_head`, `raptor_resume` |
| [crates/raptor-engine/blood/schedule.blood](../crates/raptor-engine/blood/schedule.blood) | [crates/raptor-engine/src/lib.rs](../crates/raptor-engine/src/lib.rs) | `raptor_admit`, `raptor_batch_chunk` |
| [crates/raptor-engine/blood/schedule.blood](../crates/raptor-engine/blood/schedule.blood) | [crates/raptor-engine/src/submit_pace.rs](../crates/raptor-engine/src/submit_pace.rs) | `raptor_record_time`, `raptor_submit_layers`, `raptor_submit_rows` |
| [crates/raptor-engine/blood/server_policy.blood](../crates/raptor-engine/blood/server_policy.blood) | [crates/raptor-server/src/documents/legacy.rs](../crates/raptor-server/src/documents/legacy.rs) | `raptor_ole_kind`, `raptor_word_header`, `raptor_word_visible` |
| [crates/raptor-engine/blood/server_policy.blood](../crates/raptor-engine/blood/server_policy.blood) | [crates/raptor-server/src/documents/office.rs](../crates/raptor-server/src/documents/office.rs) | `raptor_office_run`, `raptor_sheet_column`, `raptor_sheet_gap` |
| [crates/raptor-engine/blood/server_policy.blood](../crates/raptor-engine/blood/server_policy.blood) | [crates/raptor-server/src/documents/pdfimg.rs](../crates/raptor-server/src/documents/pdfimg.rs) | `raptor_pdf_claim`, `raptor_pdf_filter`, `raptor_pdf_jpeg`, `raptor_pdf_pixels` |
| [crates/raptor-engine/blood/server_policy.blood](../crates/raptor-engine/blood/server_policy.blood) | [crates/raptor-server/src/oneshot.rs](../crates/raptor-server/src/oneshot.rs) | `raptor_turn_mode`, `raptor_turn_open` |
| [crates/raptor-engine/blood/shrink.blood](../crates/raptor-engine/blood/shrink.blood) | [crates/raptor-gguf/src/shrink.rs](../crates/raptor-gguf/src/shrink.rs) | `raptor_shrink_estimate`, `raptor_shrink_suffix`, `raptor_shrink_tensor` |
| [crates/raptor-engine/blood/slots.blood](../crates/raptor-engine/blood/slots.blood) | [crates/raptor-engine/src/engine/batch_plan.rs](../crates/raptor-engine/src/engine/batch_plan.rs) | `raptor_execute_slots`, `raptor_next_segment`, `raptor_plan_slots`, `raptor_slot_draft` |
| [crates/raptor-engine/blood/starter.blood](../crates/raptor-engine/blood/starter.blood) | [crates/raptor-server/src/starter.rs](../crates/raptor-server/src/starter.rs) | `raptor_starter_fit`, `raptor_starter_picks` |
| [crates/raptor-engine/blood/stock_cache.blood](../crates/raptor-engine/blood/stock_cache.blood) | [crates/raptor-engine/src/engine/stock.rs](../crates/raptor-engine/src/engine/stock.rs) | `raptor_stock_cache` |
| [crates/raptor-engine/blood/stop.blood](../crates/raptor-engine/blood/stop.blood) | [crates/raptor-engine/src/stop.rs](../crates/raptor-engine/src/stop.rs) | `raptor_stop_build`, `raptor_stop_push` |
| [crates/raptor-engine/blood/stream.blood](../crates/raptor-engine/blood/stream.blood) | [crates/raptor-engine/src/stream.rs](../crates/raptor-engine/src/stream.rs) | `raptor_stream_scan`, `raptor_stream_tag` |
| [crates/raptor-engine/blood/switch.blood](../crates/raptor-engine/blood/switch.blood) | [crates/raptor-app/src/desktop/switch.rs](../crates/raptor-app/src/desktop/switch.rs) | `raptor_switch_panel` |
| [crates/raptor-engine/blood/tokenize.blood](../crates/raptor-engine/blood/tokenize.blood) | [crates/raptor-tok/src/blood.rs](../crates/raptor-tok/src/blood.rs) | `raptor_ascii_bpe_pieces`, `raptor_bpe_pieces`, `raptor_clean_prompt`, `raptor_emit_text`, `raptor_metaspace`, `raptor_specials`, `raptor_text_prefix`, `raptor_unicode_ids` |
| [crates/raptor-engine/blood/training.blood](../crates/raptor-engine/blood/training.blood) | [crates/raptor-engine/src/raptor/domains.rs](../crates/raptor-engine/src/raptor/domains.rs) | `raptor_drive_profile`, `raptor_drive_vote` |
| [crates/raptor-engine/blood/transport.blood](../crates/raptor-engine/blood/transport.blood) | [crates/raptor-federation/src/bridges.rs](../crates/raptor-federation/src/bridges.rs) | `raptor_fleet_chunks` |
| [crates/raptor-engine/blood/vulkan.blood](../crates/raptor-engine/blood/vulkan.blood) | [crates/raptor-engine/src/vk_exec/graph.rs](../crates/raptor-engine/src/vk_exec/graph.rs) | `raptor_vk_scratch`, `raptor_vk_tail` |
| [crates/raptor-package/blood/archive.blood](../crates/raptor-package/blood/archive.blood) | [crates/raptor-package/src/lib.rs](../crates/raptor-package/src/lib.rs) | `raptor_archive`, `raptor_unpack` |
| [crates/raptor-package/blood/installer.blood](../crates/raptor-package/blood/installer.blood) | [crates/raptor-package/src/lib.rs](../crates/raptor-package/src/lib.rs) | `raptor_footer`, `raptor_install`, `raptor_payload`, `raptor_setup_next`, `raptor_uninstall`, `raptor_upgrade` |
| [crates/raptor-package/blood/package_plan.blood](../crates/raptor-package/blood/package_plan.blood) | [crates/raptor-package/src/lib.rs](../crates/raptor-package/src/lib.rs) | `raptor_distribution`, `raptor_image` |

### Indirect callbacks

- [crates/raptor-engine/blood/commit.blood](../crates/raptor-engine/blood/commit.blood) calls `process`.
- [crates/raptor-engine/blood/generation.blood](../crates/raptor-engine/blood/generation.blood) calls `run_step`.
- [crates/raptor-engine/blood/history.blood](../crates/raptor-engine/blood/history.blood) calls `file_op`.
- [crates/raptor-engine/blood/merge.blood](../crates/raptor-engine/blood/merge.blood) calls `pair`.
- [crates/raptor-engine/blood/prefill.blood](../crates/raptor-engine/blood/prefill.blood) calls `submit`.
- [crates/raptor-engine/blood/slots.blood](../crates/raptor-engine/blood/slots.blood) calls `act`.
- [crates/raptor-package/blood/archive.blood](../crates/raptor-package/blood/archive.blood) calls `write`.
- [crates/raptor-package/blood/installer.blood](../crates/raptor-package/blood/installer.blood) calls `file`.

## Dependency index

The direct dependency table includes optional and platform-specific edges. Lockfile counts include all external package versions, including transitive and build dependencies. The CubeCL experiment has a separate lockfile. Use the JSON report for the exact lists.

- [Cargo.lock](../Cargo.lock) contains 546 external package entries.
- [experiments/cubecl/Cargo.lock](../experiments/cubecl/Cargo.lock) contains 490 external package entries.

<details>
<summary>Direct Cargo dependencies by crate</summary>

| Crate | Runtime | Build | Development |
| --- | --- | --- | --- |
| raptor-app | anyhow, arboard, axum, base64, clap, eframe, futures, hyper, hyper-util, if-addrs, image, libc, raptor-blood, raptor-engine, raptor-federation, raptor-gguf, raptor-server, raptor-sysfs, raptor-tok, raptor-vk, rfd, russh, serde, serde_json, sha2, tempfile, tokio, tower, tracing, tracing-subscriber, ureq, url, uuid | winresource | rand |
| raptor-blood | — | sha2 | — |
| raptor-cpu | half, raptor-blood, raptor-gguf, rayon | — | — |
| raptor-cubecl-lab | bytemuck, cubecl, raptor-vk | — | — |
| raptor-engine | bytemuck, half, libc, libloading, libm, opus-decoder, raptor-blood, raptor-cpu, raptor-gguf, raptor-hip, raptor-kv, raptor-sysfs, raptor-tok, raptor-vk, rayon, serde, serde_json, sha2, symphonia, thiserror, windows-sys | — | — |
| raptor-federation | libloading, raptor-blood, serde, serde_json, tokio, tracing | — | — |
| raptor-gguf | half, libc, memmap2, raptor-blood, serde, sha2, thiserror | — | — |
| raptor-hip | bytemuck, libloading, serde, sha2, thiserror | — | half, raptor-cpu, raptor-gguf |
| raptor-kv | rustc-hash, serde | — | — |
| raptor-package | anyhow, ar, flate2, libloading, mslnk, rfd, serde, serde_json, sha2, tar, tempfile, ureq, zip | — | — |
| raptor-server | axum, base64, cfb, encoding_rs, flate2, futures, image, libc, libloading, lopdf, pdf-extract, percent-encoding, quick-xml, raptor-blood, raptor-engine, raptor-federation, raptor-gguf, raptor-sysfs, raptor-tok, serde, serde_json, sha2, tempfile, tokio, tokio-stream, tower, tower-http, tracing, ureq, uuid, weezl, windows-sys, zip | — | http-body-util |
| raptor-sysfs | raptor-blood, serde, windows-sys | — | tempfile |
| raptor-tok | minijinja, minijinja-contrib, raptor-blood, raptor-gguf, rustc-hash, serde, serde_json, sha2, thiserror, unicode-general-category, unicode-normalization | — | — |
| raptor-vk | ash, bytemuck, half, raptor-gguf, thiserror | — | raptor-cpu |

</details>

## File index

Expand a group for the source, migration class and physical line count. The final column marks explicit Rust Blood feature checks. The fallback label means the source also contains a negated Blood feature check, for example a Rust reference branch. These lexical markers do not imply the whole file is duplicated or runs in Blood.

<details>
<summary>Portable inference (126 files)</summary>

| Source | Language | Class | Lines | Blood cfg |
| --- | --- | --- | ---: | --- |
| [crates/raptor-engine/blood/architecture.blood](../crates/raptor-engine/blood/architecture.blood) | Blood | A | 131 |  |
| [crates/raptor-engine/blood/asr.blood](../crates/raptor-engine/blood/asr.blood) | Blood | A | 126 |  |
| [crates/raptor-engine/blood/audio_features.blood](../crates/raptor-engine/blood/audio_features.blood) | Blood | A | 186 |  |
| [crates/raptor-engine/blood/candidates.blood](../crates/raptor-engine/blood/candidates.blood) | Blood | A | 241 |  |
| [crates/raptor-engine/blood/canvas_gpu.blood](../crates/raptor-engine/blood/canvas_gpu.blood) | Blood | A | 74 |  |
| [crates/raptor-engine/blood/checkpoints.blood](../crates/raptor-engine/blood/checkpoints.blood) | Blood | A | 58 |  |
| [crates/raptor-engine/blood/codebook.blood](../crates/raptor-engine/blood/codebook.blood) | Blood | A | 38 |  |
| [crates/raptor-engine/blood/commit.blood](../crates/raptor-engine/blood/commit.blood) | Blood | A | 87 |  |
| [crates/raptor-engine/blood/cpu_ops.blood](../crates/raptor-engine/blood/cpu_ops.blood) | Blood | A | 137 |  |
| [crates/raptor-engine/blood/depth.blood](../crates/raptor-engine/blood/depth.blood) | Blood | A | 137 |  |
| [crates/raptor-engine/blood/dflash.blood](../crates/raptor-engine/blood/dflash.blood) | Blood | A | 85 |  |
| [crates/raptor-engine/blood/diffusion.blood](../crates/raptor-engine/blood/diffusion.blood) | Blood | A | 130 |  |
| [crates/raptor-engine/blood/drive.blood](../crates/raptor-engine/blood/drive.blood) | Blood | A | 193 |  |
| [crates/raptor-engine/blood/encoder_math.blood](../crates/raptor-engine/blood/encoder_math.blood) | Blood | A | 52 |  |
| [crates/raptor-engine/blood/generation.blood](../crates/raptor-engine/blood/generation.blood) | Blood | A | 198 |  |
| [crates/raptor-engine/blood/gguf.blood](../crates/raptor-engine/blood/gguf.blood) | Blood | A | 327 |  |
| [crates/raptor-engine/blood/grammar.blood](../crates/raptor-engine/blood/grammar.blood) | Blood | A | 250 |  |
| [crates/raptor-engine/blood/lib.rs](../crates/raptor-engine/blood/lib.rs) | Rust | D | 20 |  |
| [crates/raptor-engine/blood/logprobs.blood](../crates/raptor-engine/blood/logprobs.blood) | Blood | A | 48 |  |
| [crates/raptor-engine/blood/lookup.blood](../crates/raptor-engine/blood/lookup.blood) | Blood | A | 209 |  |
| [crates/raptor-engine/blood/matrix.blood](../crates/raptor-engine/blood/matrix.blood) | Blood | A | 52 |  |
| [crates/raptor-engine/blood/media.blood](../crates/raptor-engine/blood/media.blood) | Blood | A | 72 |  |
| [crates/raptor-engine/blood/memory.blood](../crates/raptor-engine/blood/memory.blood) | Blood | A | 190 |  |
| [crates/raptor-engine/blood/merge.blood](../crates/raptor-engine/blood/merge.blood) | Blood | A | 235 |  |
| [crates/raptor-engine/blood/model_config.blood](../crates/raptor-engine/blood/model_config.blood) | Blood | A | 308 |  |
| [crates/raptor-engine/blood/pace.blood](../crates/raptor-engine/blood/pace.blood) | Blood | A | 79 |  |
| [crates/raptor-engine/blood/pager.blood](../crates/raptor-engine/blood/pager.blood) | Blood | A | 254 |  |
| [crates/raptor-engine/blood/placement.blood](../crates/raptor-engine/blood/placement.blood) | Blood | A | 193 |  |
| [crates/raptor-engine/blood/prefill.blood](../crates/raptor-engine/blood/prefill.blood) | Blood | A | 79 |  |
| [crates/raptor-engine/blood/presets.blood](../crates/raptor-engine/blood/presets.blood) | Blood | A | 53 |  |
| [crates/raptor-engine/blood/qwen_graph.blood](../crates/raptor-engine/blood/qwen_graph.blood) | Blood | A | 188 |  |
| [crates/raptor-engine/blood/sampling.blood](../crates/raptor-engine/blood/sampling.blood) | Blood | A | 263 |  |
| [crates/raptor-engine/blood/schedule.blood](../crates/raptor-engine/blood/schedule.blood) | Blood | A | 92 |  |
| [crates/raptor-engine/blood/shrink.blood](../crates/raptor-engine/blood/shrink.blood) | Blood | A | 50 |  |
| [crates/raptor-engine/blood/slots.blood](../crates/raptor-engine/blood/slots.blood) | Blood | A | 126 |  |
| [crates/raptor-engine/blood/stock_cache.blood](../crates/raptor-engine/blood/stock_cache.blood) | Blood | A | 56 |  |
| [crates/raptor-engine/blood/stop.blood](../crates/raptor-engine/blood/stop.blood) | Blood | A | 102 |  |
| [crates/raptor-engine/blood/tokenize.blood](../crates/raptor-engine/blood/tokenize.blood) | Blood | A | 325 |  |
| [crates/raptor-engine/blood/training.blood](../crates/raptor-engine/blood/training.blood) | Blood | A | 94 |  |
| [crates/raptor-engine/blood/vulkan.blood](../crates/raptor-engine/blood/vulkan.blood) | Blood | A | 119 |  |
| [crates/raptor-engine/src/arch.rs](../crates/raptor-engine/src/arch.rs) | Rust | B | 376 | fallback |
| [crates/raptor-engine/src/audio/asr.rs](../crates/raptor-engine/src/audio/asr.rs) | Rust | C | 411 | fallback |
| [crates/raptor-engine/src/audio/cohere.rs](../crates/raptor-engine/src/audio/cohere.rs) | Rust | C | 767 |  |
| [crates/raptor-engine/src/audio/conformer.rs](../crates/raptor-engine/src/audio/conformer.rs) | Rust | C | 846 |  |
| [crates/raptor-engine/src/audio/decode.rs](../crates/raptor-engine/src/audio/decode.rs) | Rust | C | 350 |  |
| [crates/raptor-engine/src/audio/encoder.rs](../crates/raptor-engine/src/audio/encoder.rs) | Rust | C | 504 |  |
| [crates/raptor-engine/src/audio/gemma.rs](../crates/raptor-engine/src/audio/gemma.rs) | Rust | C | 968 |  |
| [crates/raptor-engine/src/audio/mel.rs](../crates/raptor-engine/src/audio/mel.rs) | Rust | C | 565 | fallback |
| [crates/raptor-engine/src/audio/mod.rs](../crates/raptor-engine/src/audio/mod.rs) | Rust | C | 15 |  |
| [crates/raptor-engine/src/audio/parakeet.rs](../crates/raptor-engine/src/audio/parakeet.rs) | Rust | C | 304 |  |
| [crates/raptor-engine/src/audio/qwen3.rs](../crates/raptor-engine/src/audio/qwen3.rs) | Rust | C | 291 |  |
| [crates/raptor-engine/src/audio/resample.rs](../crates/raptor-engine/src/audio/resample.rs) | Rust | C | 402 |  |
| [crates/raptor-engine/src/audio/whisper.rs](../crates/raptor-engine/src/audio/whisper.rs) | Rust | C | 898 |  |
| [crates/raptor-engine/src/blood.rs](../crates/raptor-engine/src/blood.rs) | Rust | B/D | 189 |  |
| [crates/raptor-engine/src/blood/dflash.rs](../crates/raptor-engine/src/blood/dflash.rs) | Rust | B/D | 95 |  |
| [crates/raptor-engine/src/blood/gates.rs](../crates/raptor-engine/src/blood/gates.rs) | Rust | B/D | 140 |  |
| [crates/raptor-engine/src/blood/pager.rs](../crates/raptor-engine/src/blood/pager.rs) | Rust | B/D | 238 |  |
| [crates/raptor-engine/src/blood/sampler.rs](../crates/raptor-engine/src/blood/sampler.rs) | Rust | B/D | 255 |  |
| [crates/raptor-engine/src/canvas.rs](../crates/raptor-engine/src/canvas.rs) | Rust | C/D | 400 | fallback |
| [crates/raptor-engine/src/config.rs](../crates/raptor-engine/src/config.rs) | Rust | B | 987 |  |
| [crates/raptor-engine/src/config/geometry.rs](../crates/raptor-engine/src/config/geometry.rs) | Rust | B | 373 | fallback |
| [crates/raptor-engine/src/cpu_exec.rs](../crates/raptor-engine/src/cpu_exec.rs) | Rust | C | 1,957 |  |
| [crates/raptor-engine/src/delta_mla_exec.rs](../crates/raptor-engine/src/delta_mla_exec.rs) | Rust | C | 921 |  |
| [crates/raptor-engine/src/dflash.rs](../crates/raptor-engine/src/dflash.rs) | Rust | C/D | 1,214 | fallback |
| [crates/raptor-engine/src/dory2_exec.rs](../crates/raptor-engine/src/dory2_exec.rs) | Rust | C | 690 |  |
| [crates/raptor-engine/src/draft_gate.rs](../crates/raptor-engine/src/draft_gate.rs) | Rust | B | 550 | fallback |
| [crates/raptor-engine/src/engine.rs](../crates/raptor-engine/src/engine.rs) | Rust | B/D | 1,664 | fallback |
| [crates/raptor-engine/src/engine/batch_plan.rs](../crates/raptor-engine/src/engine/batch_plan.rs) | Rust | B/D | 325 | fallback |
| [crates/raptor-engine/src/engine/canvas.rs](../crates/raptor-engine/src/engine/canvas.rs) | Rust | C/D | 154 |  |
| [crates/raptor-engine/src/engine/drafts.rs](../crates/raptor-engine/src/engine/drafts.rs) | Rust | B | 152 |  |
| [crates/raptor-engine/src/engine/generate.rs](../crates/raptor-engine/src/engine/generate.rs) | Rust | B/D | 2,132 |  |
| [crates/raptor-engine/src/engine/images.rs](../crates/raptor-engine/src/engine/images.rs) | Rust | B | 500 | fallback |
| [crates/raptor-engine/src/engine/json.rs](../crates/raptor-engine/src/engine/json.rs) | Rust | B | 214 |  |
| [crates/raptor-engine/src/engine/kv_file.rs](../crates/raptor-engine/src/engine/kv_file.rs) | Rust | B/D | 136 |  |
| [crates/raptor-engine/src/engine/memory.rs](../crates/raptor-engine/src/engine/memory.rs) | Rust | B | 746 | fallback |
| [crates/raptor-engine/src/engine/prefix.rs](../crates/raptor-engine/src/engine/prefix.rs) | Rust | B/D | 783 | fallback |
| [crates/raptor-engine/src/engine/profile.rs](../crates/raptor-engine/src/engine/profile.rs) | Rust | B | 495 |  |
| [crates/raptor-engine/src/engine/round.rs](../crates/raptor-engine/src/engine/round.rs) | Rust | B/D | 830 | fallback |
| [crates/raptor-engine/src/engine/slots.rs](../crates/raptor-engine/src/engine/slots.rs) | Rust | B/D | 1,450 | fallback |
| [crates/raptor-engine/src/engine/speculation_mask.rs](../crates/raptor-engine/src/engine/speculation_mask.rs) | Rust | B | 162 | fallback |
| [crates/raptor-engine/src/exec.rs](../crates/raptor-engine/src/exec.rs) | Rust | B/D | 551 |  |
| [crates/raptor-engine/src/expert_cache.rs](../crates/raptor-engine/src/expert_cache.rs) | Rust | B | 511 | fallback |
| [crates/raptor-engine/src/fit.rs](../crates/raptor-engine/src/fit.rs) | Rust | B | 682 | fallback |
| [crates/raptor-engine/src/inkling_exec.rs](../crates/raptor-engine/src/inkling_exec.rs) | Rust | C | 3,316 |  |
| [crates/raptor-engine/src/lib.rs](../crates/raptor-engine/src/lib.rs) | Rust | B | 385 | fallback |
| [crates/raptor-engine/src/lookup.rs](../crates/raptor-engine/src/lookup.rs) | Rust | B | 540 | fallback |
| [crates/raptor-engine/src/lookup/recency.rs](../crates/raptor-engine/src/lookup/recency.rs) | Rust | B | 92 |  |
| [crates/raptor-engine/src/mtp.rs](../crates/raptor-engine/src/mtp.rs) | Rust | C/D | 1,668 |  |
| [crates/raptor-engine/src/nemochonk_exec.rs](../crates/raptor-engine/src/nemochonk_exec.rs) | Rust | C | 850 |  |
| [crates/raptor-engine/src/nemotron_h_exec.rs](../crates/raptor-engine/src/nemotron_h_exec.rs) | Rust | C | 676 |  |
| [crates/raptor-engine/src/nn.rs](../crates/raptor-engine/src/nn.rs) | Rust | C/D | 107 | fallback |
| [crates/raptor-engine/src/qwen4_exec.rs](../crates/raptor-engine/src/qwen4_exec.rs) | Rust | C | 1,781 |  |
| [crates/raptor-engine/src/raptor.rs](../crates/raptor-engine/src/raptor.rs) | Rust | B | 614 | fallback |
| [crates/raptor-engine/src/raptor/domains.rs](../crates/raptor-engine/src/raptor/domains.rs) | Rust | B | 929 | fallback |
| [crates/raptor-engine/src/raptor/drive.rs](../crates/raptor-engine/src/raptor/drive.rs) | Rust | B | 218 |  |
| [crates/raptor-engine/src/raptor/policy.rs](../crates/raptor-engine/src/raptor/policy.rs) | Rust | B | 592 |  |
| [crates/raptor-engine/src/safetensors.rs](../crates/raptor-engine/src/safetensors.rs) | Rust | C/D | 242 | fallback |
| [crates/raptor-engine/src/sampler.rs](../crates/raptor-engine/src/sampler.rs) | Rust | B | 1,158 | fallback |
| [crates/raptor-engine/src/seq_store.rs](../crates/raptor-engine/src/seq_store.rs) | Rust | B/D | 368 | fallback |
| [crates/raptor-engine/src/stop.rs](../crates/raptor-engine/src/stop.rs) | Rust | B | 359 | fallback |
| [crates/raptor-engine/src/submit_pace.rs](../crates/raptor-engine/src/submit_pace.rs) | Rust | B | 216 | fallback |
| [crates/raptor-engine/src/swa_pool.rs](../crates/raptor-engine/src/swa_pool.rs) | Rust | B | 417 | fallback |
| [crates/raptor-engine/src/vision.rs](../crates/raptor-engine/src/vision.rs) | Rust | C | 934 |  |
| [crates/raptor-engine/src/vision_gemma.rs](../crates/raptor-engine/src/vision_gemma.rs) | Rust | C | 1,252 |  |
| [crates/raptor-engine/src/vision_muse.rs](../crates/raptor-engine/src/vision_muse.rs) | Rust | C | 591 |  |
| [crates/raptor-engine/src/xing_exec.rs](../crates/raptor-engine/src/xing_exec.rs) | Rust | C | 2,998 |  |
| [crates/raptor-engine/src/zaya_exec.rs](../crates/raptor-engine/src/zaya_exec.rs) | Rust | C | 801 |  |
| [crates/raptor-engine/stock/probe.py](../crates/raptor-engine/stock/probe.py) | Python | B | 187 |  |
| [crates/raptor-gguf/src/blood.rs](../crates/raptor-gguf/src/blood.rs) | Rust | B/D | 349 |  |
| [crates/raptor-gguf/src/catalog.rs](../crates/raptor-gguf/src/catalog.rs) | Rust | B/D | 208 |  |
| [crates/raptor-gguf/src/digest.rs](../crates/raptor-gguf/src/digest.rs) | Rust | B | 121 |  |
| [crates/raptor-gguf/src/ggml_data.rs](../crates/raptor-gguf/src/ggml_data.rs) | Rust | U | 1,106 |  |
| [crates/raptor-gguf/src/gguf.rs](../crates/raptor-gguf/src/gguf.rs) | Rust | B/D | 1,340 | fallback |
| [crates/raptor-gguf/src/iq_tables.rs](../crates/raptor-gguf/src/iq_tables.rs) | Rust | B | 75 | fallback |
| [crates/raptor-gguf/src/lib.rs](../crates/raptor-gguf/src/lib.rs) | Rust | B | 11 |  |
| [crates/raptor-gguf/src/preset.rs](../crates/raptor-gguf/src/preset.rs) | Rust | B | 129 | fallback |
| [crates/raptor-gguf/src/quant.rs](../crates/raptor-gguf/src/quant.rs) | Rust | B | 1,159 |  |
| [crates/raptor-gguf/src/shrink.rs](../crates/raptor-gguf/src/shrink.rs) | Rust | B/D | 410 | fallback |
| [crates/raptor-kv/src/lib.rs](../crates/raptor-kv/src/lib.rs) | Rust | B/D | 1,029 |  |
| [crates/raptor-tok/src/blood.rs](../crates/raptor-tok/src/blood.rs) | Rust | B/D | 746 |  |
| [crates/raptor-tok/src/blood_grammar.rs](../crates/raptor-tok/src/blood_grammar.rs) | Rust | B/D | 136 |  |
| [crates/raptor-tok/src/grammar.rs](../crates/raptor-tok/src/grammar.rs) | Rust | B/D | 1,030 | fallback |
| [crates/raptor-tok/src/lib.rs](../crates/raptor-tok/src/lib.rs) | Rust | B/D | 480 |  |
| [crates/raptor-tok/src/schema.rs](../crates/raptor-tok/src/schema.rs) | Rust | C/D | 915 |  |
| [crates/raptor-tok/src/template.rs](../crates/raptor-tok/src/template.rs) | Rust | C/D | 1,336 |  |
| [crates/raptor-tok/src/tokenizer.rs](../crates/raptor-tok/src/tokenizer.rs) | Rust | C/D | 1,806 | fallback |

</details>

<details>
<summary>Executors and native interfaces (39 files)</summary>

| Source | Language | Class | Lines | Blood cfg |
| --- | --- | --- | ---: | --- |
| [crates/raptor-cpu/src/gemv.rs](../crates/raptor-cpu/src/gemv.rs) | Rust | B/E | 992 |  |
| [crates/raptor-cpu/src/lib.rs](../crates/raptor-cpu/src/lib.rs) | Rust | B/E | 11 |  |
| [crates/raptor-cpu/src/ops.rs](../crates/raptor-cpu/src/ops.rs) | Rust | B/E | 912 | fallback |
| [crates/raptor-cpu/src/q8.rs](../crates/raptor-cpu/src/q8.rs) | Rust | B/E | 1,826 |  |
| [crates/raptor-engine/src/audio/gemma_vk.rs](../crates/raptor-engine/src/audio/gemma_vk.rs) | Rust | C/E | 264 |  |
| [crates/raptor-engine/src/delta_mla_vk.rs](../crates/raptor-engine/src/delta_mla_vk.rs) | Rust | C/E | 1,214 |  |
| [crates/raptor-engine/src/dory2_vk.rs](../crates/raptor-engine/src/dory2_vk.rs) | Rust | C/E | 673 |  |
| [crates/raptor-engine/src/engine/stock.rs](../crates/raptor-engine/src/engine/stock.rs) | Rust | D | 864 | fallback |
| [crates/raptor-engine/src/gpu_mem.rs](../crates/raptor-engine/src/gpu_mem.rs) | Rust | B/D | 120 | fallback |
| [crates/raptor-engine/src/hip_exec.rs](../crates/raptor-engine/src/hip_exec.rs) | Rust | C/E | 1,799 |  |
| [crates/raptor-engine/src/hip_exec/decode.rs](../crates/raptor-engine/src/hip_exec/decode.rs) | Rust | C/E | 492 |  |
| [crates/raptor-engine/src/hip_exec/load.rs](../crates/raptor-engine/src/hip_exec/load.rs) | Rust | C/E | 1,201 |  |
| [crates/raptor-engine/src/hip_exec/moe.rs](../crates/raptor-engine/src/hip_exec/moe.rs) | Rust | C/E | 913 |  |
| [crates/raptor-engine/src/hip_exec/ops.rs](../crates/raptor-engine/src/hip_exec/ops.rs) | Rust | C/E | 188 |  |
| [crates/raptor-engine/src/hip_exec/prefill.rs](../crates/raptor-engine/src/hip_exec/prefill.rs) | Rust | C/E | 795 |  |
| [crates/raptor-engine/src/inkling_hip.rs](../crates/raptor-engine/src/inkling_hip.rs) | Rust | C/E | 1,700 |  |
| [crates/raptor-engine/src/nemochonk_vk.rs](../crates/raptor-engine/src/nemochonk_vk.rs) | Rust | C/E | 1,824 |  |
| [crates/raptor-engine/src/nemotron_h_vk.rs](../crates/raptor-engine/src/nemotron_h_vk.rs) | Rust | C/E | 1,447 |  |
| [crates/raptor-engine/src/qwen4_hip.rs](../crates/raptor-engine/src/qwen4_hip.rs) | Rust | C/E | 1,268 |  |
| [crates/raptor-engine/src/qwen4_vk.rs](../crates/raptor-engine/src/qwen4_vk.rs) | Rust | C/E | 5,634 | fallback |
| [crates/raptor-engine/src/qwen4_vk/graph.rs](../crates/raptor-engine/src/qwen4_vk/graph.rs) | Rust | C/E | 469 | fallback |
| [crates/raptor-engine/src/qwen4_vk/snapshot.rs](../crates/raptor-engine/src/qwen4_vk/snapshot.rs) | Rust | C/E | 226 |  |
| [crates/raptor-engine/src/vision_gemma_vk.rs](../crates/raptor-engine/src/vision_gemma_vk.rs) | Rust | C/E | 502 |  |
| [crates/raptor-engine/src/vision_muse_vk.rs](../crates/raptor-engine/src/vision_muse_vk.rs) | Rust | C/E | 355 |  |
| [crates/raptor-engine/src/vision_vk.rs](../crates/raptor-engine/src/vision_vk.rs) | Rust | C/E | 377 |  |
| [crates/raptor-engine/src/vk_exec.rs](../crates/raptor-engine/src/vk_exec.rs) | Rust | C/E | 2,081 |  |
| [crates/raptor-engine/src/vk_exec/canvas.rs](../crates/raptor-engine/src/vk_exec/canvas.rs) | Rust | C/E | 360 | fallback |
| [crates/raptor-engine/src/vk_exec/graph.rs](../crates/raptor-engine/src/vk_exec/graph.rs) | Rust | C/E | 208 | fallback |
| [crates/raptor-engine/src/vk_exec/kv.rs](../crates/raptor-engine/src/vk_exec/kv.rs) | Rust | C/E | 298 |  |
| [crates/raptor-engine/src/vk_exec/layers.rs](../crates/raptor-engine/src/vk_exec/layers.rs) | Rust | C/E | 1,502 |  |
| [crates/raptor-engine/src/vk_exec/load.rs](../crates/raptor-engine/src/vk_exec/load.rs) | Rust | C/E | 1,327 | fallback |
| [crates/raptor-engine/src/vk_exec/lora.rs](../crates/raptor-engine/src/vk_exec/lora.rs) | Rust | C/E | 70 |  |
| [crates/raptor-engine/src/vk_exec/moe.rs](../crates/raptor-engine/src/vk_exec/moe.rs) | Rust | C/E | 703 |  |
| [crates/raptor-engine/src/xing_hip.rs](../crates/raptor-engine/src/xing_hip.rs) | Rust | C/E | 1,303 |  |
| [crates/raptor-engine/src/zaya_vk.rs](../crates/raptor-engine/src/zaya_vk.rs) | Rust | C/E | 862 |  |
| [crates/raptor-engine/stock/adapter.c](../crates/raptor-engine/stock/adapter.c) | C | D | 275 |  |
| [crates/raptor-sysfs/src/amdgpu.rs](../crates/raptor-sysfs/src/amdgpu.rs) | Rust | D/E | 435 | fallback |
| [crates/raptor-sysfs/src/governor.rs](../crates/raptor-sysfs/src/governor.rs) | Rust | D/E | 367 | fallback |
| [crates/raptor-sysfs/src/lib.rs](../crates/raptor-sysfs/src/lib.rs) | Rust | D/E | 8 |  |

</details>

<details>
<summary>GPU backends and shader source (142 files)</summary>

| Source | Language | Class | Lines | Blood cfg |
| --- | --- | --- | ---: | --- |
| [crates/raptor-hip/src/dense_ops.rs](../crates/raptor-hip/src/dense_ops.rs) | Rust | B/E | 3,768 |  |
| [crates/raptor-hip/src/ffi.rs](../crates/raptor-hip/src/ffi.rs) | Rust | D/E | 301 |  |
| [crates/raptor-hip/src/hybrid_ops.rs](../crates/raptor-hip/src/hybrid_ops.rs) | Rust | B/E | 1,790 |  |
| [crates/raptor-hip/src/iq_kernels.rs](../crates/raptor-hip/src/iq_kernels.rs) | Rust | B/E | 1,408 |  |
| [crates/raptor-hip/src/kernels.rs](../crates/raptor-hip/src/kernels.rs) | Rust | B/E | 3,191 |  |
| [crates/raptor-hip/src/lib.rs](../crates/raptor-hip/src/lib.rs) | Rust | B/E | 2,061 |  |
| [crates/raptor-hip/src/libpath.rs](../crates/raptor-hip/src/libpath.rs) | Rust | D/E | 177 |  |
| [crates/raptor-hip/src/moe_ops.rs](../crates/raptor-hip/src/moe_ops.rs) | Rust | B/E | 5,340 |  |
| [crates/raptor-hip/src/prelude.rs](../crates/raptor-hip/src/prelude.rs) | Rust | B/E | 477 |  |
| [crates/raptor-hip/src/qwen4_ops.rs](../crates/raptor-hip/src/qwen4_ops.rs) | Rust | B/E | 851 |  |
| [crates/raptor-hip/src/rtc.rs](../crates/raptor-hip/src/rtc.rs) | Rust | D/E | 335 |  |
| [crates/raptor-hip/src/runtime.rs](../crates/raptor-hip/src/runtime.rs) | Rust | D/E | 1,018 |  |
| [crates/raptor-vk/shaders/add_rms_norm.comp](../crates/raptor-vk/shaders/add_rms_norm.comp) | GLSL | E | 40 |  |
| [crates/raptor-vk/shaders/add_rms_norm_quant.comp](../crates/raptor-vk/shaders/add_rms_norm_quant.comp) | GLSL | E | 68 |  |
| [crates/raptor-vk/shaders/argmax.comp](../crates/raptor-vk/shaders/argmax.comp) | GLSL | E | 54 |  |
| [crates/raptor-vk/shaders/attention.comp](../crates/raptor-vk/shaders/attention.comp) | GLSL | E | 187 |  |
| [crates/raptor-vk/shaders/attention_bidir.comp](../crates/raptor-vk/shaders/attention_bidir.comp) | GLSL | E | 93 |  |
| [crates/raptor-vk/shaders/attention_merge.comp](../crates/raptor-vk/shaders/attention_merge.comp) | GLSL | E | 79 |  |
| [crates/raptor-vk/shaders/attention_one.comp](../crates/raptor-vk/shaders/attention_one.comp) | GLSL | E | 83 |  |
| [crates/raptor-vk/shaders/attention_prefill.comp](../crates/raptor-vk/shaders/attention_prefill.comp) | GLSL | E | 554 |  |
| [crates/raptor-vk/shaders/attention_rel.comp](../crates/raptor-vk/shaders/attention_rel.comp) | GLSL | E | 108 |  |
| [crates/raptor-vk/shaders/attention_split.comp](../crates/raptor-vk/shaders/attention_split.comp) | GLSL | E | 169 |  |
| [crates/raptor-vk/shaders/attention_split_gqa.comp](../crates/raptor-vk/shaders/attention_split_gqa.comp) | GLSL | E | 221 |  |
| [crates/raptor-vk/shaders/attn_sparse.comp](../crates/raptor-vk/shaders/attn_sparse.comp) | GLSL | E | 236 |  |
| [crates/raptor-vk/shaders/audio_local_attn.comp](../crates/raptor-vk/shaders/audio_local_attn.comp) | GLSL | E | 40 |  |
| [crates/raptor-vk/shaders/bias_act.comp](../crates/raptor-vk/shaders/bias_act.comp) | GLSL | E | 24 |  |
| [crates/raptor-vk/shaders/canvas_sample.comp](../crates/raptor-vk/shaders/canvas_sample.comp) | GLSL | E | 103 |  |
| [crates/raptor-vk/shaders/cca_mix.comp](../crates/raptor-vk/shaders/cca_mix.comp) | GLSL | E | 141 |  |
| [crates/raptor-vk/shaders/cca_state.comp](../crates/raptor-vk/shaders/cca_state.comp) | GLSL | E | 42 |  |
| [crates/raptor-vk/shaders/conformer_conv.comp](../crates/raptor-vk/shaders/conformer_conv.comp) | GLSL | E | 25 |  |
| [crates/raptor-vk/shaders/conv2d_s2.comp](../crates/raptor-vk/shaders/conv2d_s2.comp) | GLSL | E | 46 |  |
| [crates/raptor-vk/shaders/deltanet_chunk.comp](../crates/raptor-vk/shaders/deltanet_chunk.comp) | GLSL | E | 190 |  |
| [crates/raptor-vk/shaders/deltanet_step.comp](../crates/raptor-vk/shaders/deltanet_step.comp) | GLSL | E | 145 |  |
| [crates/raptor-vk/shaders/deltanet_step_tok.comp](../crates/raptor-vk/shaders/deltanet_step_tok.comp) | GLSL | E | 108 |  |
| [crates/raptor-vk/shaders/dequant8.glsl](../crates/raptor-vk/shaders/dequant8.glsl) | GLSL | E | 319 |  |
| [crates/raptor-vk/shaders/dequant_i8.glsl](../crates/raptor-vk/shaders/dequant_i8.glsl) | GLSL | E | 851 |  |
| [crates/raptor-vk/shaders/dflash2_conv.comp](../crates/raptor-vk/shaders/dflash2_conv.comp) | GLSL | E | 35 |  |
| [crates/raptor-vk/shaders/dflash_attn.comp](../crates/raptor-vk/shaders/dflash_attn.comp) | GLSL | E | 95 |  |
| [crates/raptor-vk/shaders/dflash_topk16.comp](../crates/raptor-vk/shaders/dflash_topk16.comp) | GLSL | E | 228 |  |
| [crates/raptor-vk/shaders/embed.comp](../crates/raptor-vk/shaders/embed.comp) | GLSL | E | 274 |  |
| [crates/raptor-vk/shaders/fib.inc](../crates/raptor-vk/shaders/fib.inc) | GLSL | E | 16 |  |
| [crates/raptor-vk/shaders/floating.comp](../crates/raptor-vk/shaders/floating.comp) | GLSL | E | 102 |  |
| [crates/raptor-vk/shaders/gates.comp](../crates/raptor-vk/shaders/gates.comp) | GLSL | E | 110 |  |
| [crates/raptor-vk/shaders/gdp_step.comp](../crates/raptor-vk/shaders/gdp_step.comp) | GLSL | E | 213 |  |
| [crates/raptor-vk/shaders/glu_dwconv.comp](../crates/raptor-vk/shaders/glu_dwconv.comp) | GLSL | E | 24 |  |
| [crates/raptor-vk/shaders/hadamard.comp](../crates/raptor-vk/shaders/hadamard.comp) | GLSL | E | 94 |  |
| [crates/raptor-vk/shaders/hc3_read.comp](../crates/raptor-vk/shaders/hc3_read.comp) | GLSL | E | 23 |  |
| [crates/raptor-vk/shaders/hc3_write.comp](../crates/raptor-vk/shaders/hc3_write.comp) | GLSL | E | 27 |  |
| [crates/raptor-vk/shaders/hc_gate_mix.comp](../crates/raptor-vk/shaders/hc_gate_mix.comp) | GLSL | E | 19 |  |
| [crates/raptor-vk/shaders/hc_gate_mix_quant.comp](../crates/raptor-vk/shaders/hc_gate_mix_quant.comp) | GLSL | E | 45 |  |
| [crates/raptor-vk/shaders/hc_lo.comp](../crates/raptor-vk/shaders/hc_lo.comp) | GLSL | E | 19 |  |
| [crates/raptor-vk/shaders/hc_mix.comp](../crates/raptor-vk/shaders/hc_mix.comp) | GLSL | E | 39 |  |
| [crates/raptor-vk/shaders/hc_sinkhorn.comp](../crates/raptor-vk/shaders/hc_sinkhorn.comp) | GLSL | E | 48 |  |
| [crates/raptor-vk/shaders/helmert_streams.comp](../crates/raptor-vk/shaders/helmert_streams.comp) | GLSL | E | 107 |  |
| [crates/raptor-vk/shaders/idx_pool.comp](../crates/raptor-vk/shaders/idx_pool.comp) | GLSL | E | 54 |  |
| [crates/raptor-vk/shaders/idx_topk.comp](../crates/raptor-vk/shaders/idx_topk.comp) | GLSL | E | 181 |  |
| [crates/raptor-vk/shaders/inkling_attn.comp](../crates/raptor-vk/shaders/inkling_attn.comp) | GLSL | E | 174 |  |
| [crates/raptor-vk/shaders/inkling_attn_batch.comp](../crates/raptor-vk/shaders/inkling_attn_batch.comp) | GLSL | E | 140 |  |
| [crates/raptor-vk/shaders/inkling_attn_merge.comp](../crates/raptor-vk/shaders/inkling_attn_merge.comp) | GLSL | E | 30 |  |
| [crates/raptor-vk/shaders/inkling_attn_prefill.comp](../crates/raptor-vk/shaders/inkling_attn_prefill.comp) | GLSL | E | 273 |  |
| [crates/raptor-vk/shaders/inkling_attn_split.comp](../crates/raptor-vk/shaders/inkling_attn_split.comp) | GLSL | E | 190 |  |
| [crates/raptor-vk/shaders/inkling_conv.comp](../crates/raptor-vk/shaders/inkling_conv.comp) | GLSL | E | 67 |  |
| [crates/raptor-vk/shaders/inkling_ctrl.comp](../crates/raptor-vk/shaders/inkling_ctrl.comp) | GLSL | E | 15 |  |
| [crates/raptor-vk/shaders/inkling_kv_store.comp](../crates/raptor-vk/shaders/inkling_kv_store.comp) | GLSL | E | 51 |  |
| [crates/raptor-vk/shaders/inkling_mix.comp](../crates/raptor-vk/shaders/inkling_mix.comp) | GLSL | E | 73 |  |
| [crates/raptor-vk/shaders/kv_extra.glsl](../crates/raptor-vk/shaders/kv_extra.glsl) | GLSL | E | 138 |  |
| [crates/raptor-vk/shaders/kv_write.comp](../crates/raptor-vk/shaders/kv_write.comp) | GLSL | E | 168 |  |
| [crates/raptor-vk/shaders/layernorm_rows.comp](../crates/raptor-vk/shaders/layernorm_rows.comp) | GLSL | E | 35 |  |
| [crates/raptor-vk/shaders/loop_entry.comp](../crates/raptor-vk/shaders/loop_entry.comp) | GLSL | E | 33 |  |
| [crates/raptor-vk/shaders/loop_exit.comp](../crates/raptor-vk/shaders/loop_exit.comp) | GLSL | E | 22 |  |
| [crates/raptor-vk/shaders/loop_norm.comp](../crates/raptor-vk/shaders/loop_norm.comp) | GLSL | E | 37 |  |
| [crates/raptor-vk/shaders/mamba2_conv.comp](../crates/raptor-vk/shaders/mamba2_conv.comp) | GLSL | E | 38 |  |
| [crates/raptor-vk/shaders/mamba2_scan.comp](../crates/raptor-vk/shaders/mamba2_scan.comp) | GLSL | E | 105 |  |
| [crates/raptor-vk/shaders/mamba2_scan_tok.comp](../crates/raptor-vk/shaders/mamba2_scan_tok.comp) | GLSL | E | 85 |  |
| [crates/raptor-vk/shaders/mla_attn.comp](../crates/raptor-vk/shaders/mla_attn.comp) | GLSL | E | 115 |  |
| [crates/raptor-vk/shaders/mla_attn_prefill.comp](../crates/raptor-vk/shaders/mla_attn_prefill.comp) | GLSL | E | 120 |  |
| [crates/raptor-vk/shaders/mla_attn_prefill_f2.comp](../crates/raptor-vk/shaders/mla_attn_prefill_f2.comp) | GLSL | E | 163 |  |
| [crates/raptor-vk/shaders/mla_mha_prefill.comp](../crates/raptor-vk/shaders/mla_mha_prefill.comp) | GLSL | E | 230 |  |
| [crates/raptor-vk/shaders/mla_unpack_latent.comp](../crates/raptor-vk/shaders/mla_unpack_latent.comp) | GLSL | E | 16 |  |
| [crates/raptor-vk/shaders/moe_cache_fill.comp](../crates/raptor-vk/shaders/moe_cache_fill.comp) | GLSL | E | 41 |  |
| [crates/raptor-vk/shaders/moe_cache_resolve.comp](../crates/raptor-vk/shaders/moe_cache_resolve.comp) | GLSL | E | 171 |  |
| [crates/raptor-vk/shaders/moe_cache_seed.comp](../crates/raptor-vk/shaders/moe_cache_seed.comp) | GLSL | E | 40 |  |
| [crates/raptor-vk/shaders/moe_group.comp](../crates/raptor-vk/shaders/moe_group.comp) | GLSL | E | 25 |  |
| [crates/raptor-vk/shaders/moe_topk.comp](../crates/raptor-vk/shaders/moe_topk.comp) | GLSL | E | 83 |  |
| [crates/raptor-vk/shaders/moe_topk_softmax.comp](../crates/raptor-vk/shaders/moe_topk_softmax.comp) | GLSL | E | 81 |  |
| [crates/raptor-vk/shaders/normalize_gates.comp](../crates/raptor-vk/shaders/normalize_gates.comp) | GLSL | E | 132 |  |
| [crates/raptor-vk/shaders/ple_combine.comp](../crates/raptor-vk/shaders/ple_combine.comp) | GLSL | E | 41 |  |
| [crates/raptor-vk/shaders/ple_conv.comp](../crates/raptor-vk/shaders/ple_conv.comp) | GLSL | E | 26 |  |
| [crates/raptor-vk/shaders/ple_gate.comp](../crates/raptor-vk/shaders/ple_gate.comp) | GLSL | E | 30 |  |
| [crates/raptor-vk/shaders/q4_rows.comp](../crates/raptor-vk/shaders/q4_rows.comp) | GLSL | E | 88 |  |
| [crates/raptor-vk/shaders/qk_norm_rope.comp](../crates/raptor-vk/shaders/qk_norm_rope.comp) | GLSL | E | 33 |  |
| [crates/raptor-vk/shaders/qmm_coop.comp](../crates/raptor-vk/shaders/qmm_coop.comp) | GLSL | E | 170 |  |
| [crates/raptor-vk/shaders/qmm_q8.comp](../crates/raptor-vk/shaders/qmm_q8.comp) | GLSL | E | 396 |  |
| [crates/raptor-vk/shaders/qmm_tiled.comp](../crates/raptor-vk/shaders/qmm_tiled.comp) | GLSL | E | 168 |  |
| [crates/raptor-vk/shaders/qmv_id_multi.comp](../crates/raptor-vk/shaders/qmv_id_multi.comp) | GLSL | E | 37 |  |
| [crates/raptor-vk/shaders/qmv_multi.comp](../crates/raptor-vk/shaders/qmv_multi.comp) | GLSL | E | 85 |  |
| [crates/raptor-vk/shaders/qmv_nvfp4_id.comp](../crates/raptor-vk/shaders/qmv_nvfp4_id.comp) | GLSL | E | 47 |  |
| [crates/raptor-vk/shaders/qmv_q4_k_id.comp](../crates/raptor-vk/shaders/qmv_q4_k_id.comp) | GLSL | E | 49 |  |
| [crates/raptor-vk/shaders/qmv_q8.comp](../crates/raptor-vk/shaders/qmv_q8.comp) | GLSL | E | 299 |  |
| [crates/raptor-vk/shaders/qmv_q8r.comp](../crates/raptor-vk/shaders/qmv_q8r.comp) | GLSL | E | 72 |  |
| [crates/raptor-vk/shaders/quant_q8.comp](../crates/raptor-vk/shaders/quant_q8.comp) | GLSL | E | 51 |  |
| [crates/raptor-vk/shaders/quant_swiglu_q8.comp](../crates/raptor-vk/shaders/quant_swiglu_q8.comp) | GLSL | E | 32 |  |
| [crates/raptor-vk/shaders/rms_norm.comp](../crates/raptor-vk/shaders/rms_norm.comp) | GLSL | E | 39 |  |
| [crates/raptor-vk/shaders/rms_norm_heads.comp](../crates/raptor-vk/shaders/rms_norm_heads.comp) | GLSL | E | 46 |  |
| [crates/raptor-vk/shaders/rms_norm_quant.comp](../crates/raptor-vk/shaders/rms_norm_quant.comp) | GLSL | E | 66 |  |
| [crates/raptor-vk/shaders/rope.comp](../crates/raptor-vk/shaders/rope.comp) | GLSL | E | 42 |  |
| [crates/raptor-vk/shaders/rope_ext.comp](../crates/raptor-vk/shaders/rope_ext.comp) | GLSL | E | 52 |  |
| [crates/raptor-vk/shaders/rope_imrope.comp](../crates/raptor-vk/shaders/rope_imrope.comp) | GLSL | E | 60 |  |
| [crates/raptor-vk/shaders/rope_imrope_batch.comp](../crates/raptor-vk/shaders/rope_imrope_batch.comp) | GLSL | E | 62 |  |
| [crates/raptor-vk/shaders/rope_vision.comp](../crates/raptor-vk/shaders/rope_vision.comp) | GLSL | E | 25 |  |
| [crates/raptor-vk/shaders/rope_vision_g4.comp](../crates/raptor-vk/shaders/rope_vision_g4.comp) | GLSL | E | 30 |  |
| [crates/raptor-vk/shaders/rope_yarn_mla.comp](../crates/raptor-vk/shaders/rope_yarn_mla.comp) | GLSL | E | 66 |  |
| [crates/raptor-vk/shaders/routing.comp](../crates/raptor-vk/shaders/routing.comp) | GLSL | E | 91 |  |
| [crates/raptor-vk/shaders/sample_topk.comp](../crates/raptor-vk/shaders/sample_topk.comp) | GLSL | E | 86 |  |
| [crates/raptor-vk/shaders/scaled_residual_norm.comp](../crates/raptor-vk/shaders/scaled_residual_norm.comp) | GLSL | E | 38 |  |
| [crates/raptor-vk/shaders/shortconv_step.comp](../crates/raptor-vk/shaders/shortconv_step.comp) | GLSL | E | 40 |  |
| [crates/raptor-vk/shaders/situ.comp](../crates/raptor-vk/shaders/situ.comp) | GLSL | E | 21 |  |
| [crates/raptor-vk/shaders/situ_id.comp](../crates/raptor-vk/shaders/situ_id.comp) | GLSL | E | 24 |  |
| [crates/raptor-vk/shaders/split_qg.comp](../crates/raptor-vk/shaders/split_qg.comp) | GLSL | E | 16 |  |
| [crates/raptor-vk/shaders/ssm_conv_silu.comp](../crates/raptor-vk/shaders/ssm_conv_silu.comp) | GLSL | E | 52 |  |
| [crates/raptor-vk/shaders/sum_splits.comp](../crates/raptor-vk/shaders/sum_splits.comp) | GLSL | E | 13 |  |
| [crates/raptor-vk/shaders/tq4.inc](../crates/raptor-vk/shaders/tq4.inc) | GLSL | E | 1 |  |
| [crates/raptor-vk/shaders/turboquant.glsl](../crates/raptor-vk/shaders/turboquant.glsl) | GLSL | E | 58 |  |
| [crates/raptor-vk/shaders/two_streams.comp](../crates/raptor-vk/shaders/two_streams.comp) | GLSL | E | 102 |  |
| [crates/raptor-vk/shaders/vector.comp](../crates/raptor-vk/shaders/vector.comp) | GLSL | E | 85 |  |
| [crates/raptor-vk/shaders/zaya_route.comp](../crates/raptor-vk/shaders/zaya_route.comp) | GLSL | E | 32 |  |
| [crates/raptor-vk/src/buffer.rs](../crates/raptor-vk/src/buffer.rs) | Rust | D/E | 131 |  |
| [crates/raptor-vk/src/context.rs](../crates/raptor-vk/src/context.rs) | Rust | D/E | 1,776 |  |
| [crates/raptor-vk/src/copyq.rs](../crates/raptor-vk/src/copyq.rs) | Rust | D/E | 230 |  |
| [crates/raptor-vk/src/kv_extra.rs](../crates/raptor-vk/src/kv_extra.rs) | Rust | D/E | 195 |  |
| [crates/raptor-vk/src/lib.rs](../crates/raptor-vk/src/lib.rs) | Rust | D/E | 48 |  |
| [crates/raptor-vk/src/pipelines.rs](../crates/raptor-vk/src/pipelines.rs) | Rust | D/E | 1,705 |  |
| [crates/raptor-vk/src/profile.rs](../crates/raptor-vk/src/profile.rs) | Rust | D/E | 125 |  |
| [crates/raptor-vk/src/recorder/attention.rs](../crates/raptor-vk/src/recorder/attention.rs) | Rust | B/E | 1,324 |  |
| [crates/raptor-vk/src/recorder/matmul.rs](../crates/raptor-vk/src/recorder/matmul.rs) | Rust | B/E | 644 |  |
| [crates/raptor-vk/src/recorder/mod.rs](../crates/raptor-vk/src/recorder/mod.rs) | Rust | B/E | 480 |  |
| [crates/raptor-vk/src/recorder/moe.rs](../crates/raptor-vk/src/recorder/moe.rs) | Rust | B/E | 610 |  |
| [crates/raptor-vk/src/recorder/ops.rs](../crates/raptor-vk/src/recorder/ops.rs) | Rust | B/E | 2,796 |  |
| [crates/raptor-vk/src/select.rs](../crates/raptor-vk/src/select.rs) | Rust | B/E | 335 |  |
| [crates/raptor-vk/src/shader_limits.rs](../crates/raptor-vk/src/shader_limits.rs) | Rust | D/E | 108 |  |
| [crates/raptor-vk/src/turboquant.rs](../crates/raptor-vk/src/turboquant.rs) | Rust | B/E | 67 |  |
| [crates/raptor-vk/src/wtype.rs](../crates/raptor-vk/src/wtype.rs) | Rust | B/E | 80 |  |

</details>

<details>
<summary>CLI, API and application logic (64 files)</summary>

| Source | Language | Class | Lines | Blood cfg |
| --- | --- | --- | ---: | --- |
| [crates/raptor-app/src/assess.rs](../crates/raptor-app/src/assess.rs) | Rust | B/D | 169 |  |
| [crates/raptor-app/src/bin/raptor_cli.rs](../crates/raptor-app/src/bin/raptor_cli.rs) | Rust | B/D | 1,297 |  |
| [crates/raptor-app/src/bin/raptor_server.rs](../crates/raptor-app/src/bin/raptor_server.rs) | Rust | B/D | 230 |  |
| [crates/raptor-app/src/chat.rs](../crates/raptor-app/src/chat.rs) | Rust | B/D | 1,125 |  |
| [crates/raptor-app/src/connect.rs](../crates/raptor-app/src/connect.rs) | Rust | B/D | 768 |  |
| [crates/raptor-app/src/hf.rs](../crates/raptor-app/src/hf.rs) | Rust | B/D | 555 |  |
| [crates/raptor-app/src/run.rs](../crates/raptor-app/src/run.rs) | Rust | B/D | 133 |  |
| [crates/raptor-app/src/shrink.rs](../crates/raptor-app/src/shrink.rs) | Rust | B/D | 84 |  |
| [crates/raptor-app/src/top.rs](../crates/raptor-app/src/top.rs) | Rust | B/D | 793 |  |
| [crates/raptor-engine/blood/document_parts.blood](../crates/raptor-engine/blood/document_parts.blood) | Blood | A | 44 |  |
| [crates/raptor-engine/blood/hardware.blood](../crates/raptor-engine/blood/hardware.blood) | Blood | A | 71 |  |
| [crates/raptor-engine/blood/history.blood](../crates/raptor-engine/blood/history.blood) | Blood | A | 89 |  |
| [crates/raptor-engine/blood/markup.blood](../crates/raptor-engine/blood/markup.blood) | Blood | A | 56 |  |
| [crates/raptor-engine/blood/relay.blood](../crates/raptor-engine/blood/relay.blood) | Blood | A | 108 |  |
| [crates/raptor-engine/blood/requests.blood](../crates/raptor-engine/blood/requests.blood) | Blood | A | 179 |  |
| [crates/raptor-engine/blood/residency.blood](../crates/raptor-engine/blood/residency.blood) | Blood | A | 164 |  |
| [crates/raptor-engine/blood/rtf.blood](../crates/raptor-engine/blood/rtf.blood) | Blood | A | 143 |  |
| [crates/raptor-engine/blood/server_policy.blood](../crates/raptor-engine/blood/server_policy.blood) | Blood | A | 254 |  |
| [crates/raptor-engine/blood/starter.blood](../crates/raptor-engine/blood/starter.blood) | Blood | A | 66 |  |
| [crates/raptor-engine/blood/stream.blood](../crates/raptor-engine/blood/stream.blood) | Blood | A | 121 |  |
| [crates/raptor-engine/blood/switch.blood](../crates/raptor-engine/blood/switch.blood) | Blood | A | 48 |  |
| [crates/raptor-engine/blood/transport.blood](../crates/raptor-engine/blood/transport.blood) | Blood | A | 64 |  |
| [crates/raptor-engine/src/request.rs](../crates/raptor-engine/src/request.rs) | Rust | B/D | 295 | fallback |
| [crates/raptor-engine/src/stream.rs](../crates/raptor-engine/src/stream.rs) | Rust | B/D | 193 | fallback |
| [crates/raptor-federation/src/bridges.rs](../crates/raptor-federation/src/bridges.rs) | Rust | C/D | 514 | fallback |
| [crates/raptor-federation/src/lib.rs](../crates/raptor-federation/src/lib.rs) | Rust | C/D | 20 |  |
| [crates/raptor-server/src/batch.rs](../crates/raptor-server/src/batch.rs) | Rust | B/D | 1,046 |  |
| [crates/raptor-server/src/contexts.rs](../crates/raptor-server/src/contexts.rs) | Rust | B/D | 134 |  |
| [crates/raptor-server/src/documents/html.rs](../crates/raptor-server/src/documents/html.rs) | Rust | C/D | 151 | fallback |
| [crates/raptor-server/src/documents/legacy.rs](../crates/raptor-server/src/documents/legacy.rs) | Rust | C/D | 922 | fallback |
| [crates/raptor-server/src/documents/mod.rs](../crates/raptor-server/src/documents/mod.rs) | Rust | C/D | 663 |  |
| [crates/raptor-server/src/documents/office.rs](../crates/raptor-server/src/documents/office.rs) | Rust | C/D | 509 | fallback |
| [crates/raptor-server/src/documents/pdfimg.rs](../crates/raptor-server/src/documents/pdfimg.rs) | Rust | C/D | 1,051 | fallback |
| [crates/raptor-server/src/documents/rtf.rs](../crates/raptor-server/src/documents/rtf.rs) | Rust | C/D | 302 | fallback |
| [crates/raptor-server/src/documents/xml.rs](../crates/raptor-server/src/documents/xml.rs) | Rust | C/D | 134 |  |
| [crates/raptor-server/src/documents/zip.rs](../crates/raptor-server/src/documents/zip.rs) | Rust | C/D | 180 | fallback |
| [crates/raptor-server/src/drive.rs](../crates/raptor-server/src/drive.rs) | Rust | B/D | 731 |  |
| [crates/raptor-server/src/drive/catalog.rs](../crates/raptor-server/src/drive/catalog.rs) | Rust | B/D | 443 |  |
| [crates/raptor-server/src/folders.rs](../crates/raptor-server/src/folders.rs) | Rust | B/D | 236 |  |
| [crates/raptor-server/src/hf.rs](../crates/raptor-server/src/hf.rs) | Rust | B/D | 1,347 |  |
| [crates/raptor-server/src/hf/publication.rs](../crates/raptor-server/src/hf/publication.rs) | Rust | B/D | 221 |  |
| [crates/raptor-server/src/lib.rs](../crates/raptor-server/src/lib.rs) | Rust | B/D | 169 |  |
| [crates/raptor-server/src/oneshot.rs](../crates/raptor-server/src/oneshot.rs) | Rust | B/D | 134 | fallback |
| [crates/raptor-server/src/radeon.rs](../crates/raptor-server/src/radeon.rs) | Rust | C/D | 110 |  |
| [crates/raptor-server/src/reasoning.rs](../crates/raptor-server/src/reasoning.rs) | Rust | B/D | 733 |  |
| [crates/raptor-server/src/routes/admin.rs](../crates/raptor-server/src/routes/admin.rs) | Rust | C/D | 277 |  |
| [crates/raptor-server/src/routes/anthropic.rs](../crates/raptor-server/src/routes/anthropic.rs) | Rust | C/D | 728 |  |
| [crates/raptor-server/src/routes/attachments.rs](../crates/raptor-server/src/routes/attachments.rs) | Rust | C/D | 134 |  |
| [crates/raptor-server/src/routes/audio.rs](../crates/raptor-server/src/routes/audio.rs) | Rust | C/D | 356 |  |
| [crates/raptor-server/src/routes/chats.rs](../crates/raptor-server/src/routes/chats.rs) | Rust | C/D | 411 | fallback |
| [crates/raptor-server/src/routes/hf.rs](../crates/raptor-server/src/routes/hf.rs) | Rust | C/D | 128 |  |
| [crates/raptor-server/src/routes/mod.rs](../crates/raptor-server/src/routes/mod.rs) | Rust | C/D | 19 |  |
| [crates/raptor-server/src/routes/numbered_tool.rs](../crates/raptor-server/src/routes/numbered_tool.rs) | Rust | C/D | 102 |  |
| [crates/raptor-server/src/routes/openai.rs](../crates/raptor-server/src/routes/openai.rs) | Rust | C/D | 1,363 |  |
| [crates/raptor-server/src/routes/relay.rs](../crates/raptor-server/src/routes/relay.rs) | Rust | C/D | 153 | fallback |
| [crates/raptor-server/src/security.rs](../crates/raptor-server/src/security.rs) | Rust | C/D | 112 |  |
| [crates/raptor-server/src/sharing.rs](../crates/raptor-server/src/sharing.rs) | Rust | C/D | 262 |  |
| [crates/raptor-server/src/starter.rs](../crates/raptor-server/src/starter.rs) | Rust | B/D | 422 | fallback |
| [crates/raptor-server/src/state.rs](../crates/raptor-server/src/state.rs) | Rust | B/D | 1,927 |  |
| [crates/raptor-server/src/state/admission.rs](../crates/raptor-server/src/state/admission.rs) | Rust | B/D | 378 | fallback |
| [crates/raptor-server/src/telemetry.rs](../crates/raptor-server/src/telemetry.rs) | Rust | B/D | 1,059 |  |
| [crates/raptor-server/src/telemetry/journal.rs](../crates/raptor-server/src/telemetry/journal.rs) | Rust | B/D | 185 |  |
| [crates/raptor-server/src/tools.rs](../crates/raptor-server/src/tools.rs) | Rust | B/D | 2,729 |  |
| [crates/raptor-server/src/vision.rs](../crates/raptor-server/src/vision.rs) | Rust | B/D | 486 |  |

</details>

<details>
<summary>Desktop and distribution (29 files)</summary>

| Source | Language | Class | Lines | Blood cfg |
| --- | --- | --- | ---: | --- |
| [crates/raptor-app/src/desktop/about.rs](../crates/raptor-app/src/desktop/about.rs) | Rust | B/D | 186 | fallback |
| [crates/raptor-app/src/desktop/benchmark.rs](../crates/raptor-app/src/desktop/benchmark.rs) | Rust | B/D | 357 |  |
| [crates/raptor-app/src/desktop/chat.rs](../crates/raptor-app/src/desktop/chat.rs) | Rust | B/D | 1,939 | fallback |
| [crates/raptor-app/src/desktop/client.rs](../crates/raptor-app/src/desktop/client.rs) | Rust | B/D | 245 |  |
| [crates/raptor-app/src/desktop/drafts.rs](../crates/raptor-app/src/desktop/drafts.rs) | Rust | B/D | 96 |  |
| [crates/raptor-app/src/desktop/interface.rs](../crates/raptor-app/src/desktop/interface.rs) | Rust | B/D | 182 | fallback |
| [crates/raptor-app/src/desktop/library.rs](../crates/raptor-app/src/desktop/library.rs) | Rust | B/D | 1,178 |  |
| [crates/raptor-app/src/desktop/library/drive_import.rs](../crates/raptor-app/src/desktop/library/drive_import.rs) | Rust | B/D | 363 |  |
| [crates/raptor-app/src/desktop/main.rs](../crates/raptor-app/src/desktop/main.rs) | Rust | B/D | 889 |  |
| [crates/raptor-app/src/desktop/markdown.rs](../crates/raptor-app/src/desktop/markdown.rs) | Rust | B/D | 458 | fallback |
| [crates/raptor-app/src/desktop/onboarding.rs](../crates/raptor-app/src/desktop/onboarding.rs) | Rust | B/D | 126 | fallback |
| [crates/raptor-app/src/desktop/preferences.rs](../crates/raptor-app/src/desktop/preferences.rs) | Rust | B/D | 151 |  |
| [crates/raptor-app/src/desktop/runs.rs](../crates/raptor-app/src/desktop/runs.rs) | Rust | B/D | 1,538 |  |
| [crates/raptor-app/src/desktop/sharing.rs](../crates/raptor-app/src/desktop/sharing.rs) | Rust | B/D | 274 |  |
| [crates/raptor-app/src/desktop/sharing/keys.rs](../crates/raptor-app/src/desktop/sharing/keys.rs) | Rust | B/D | 157 |  |
| [crates/raptor-app/src/desktop/sharing/tunnel.rs](../crates/raptor-app/src/desktop/sharing/tunnel.rs) | Rust | B/D | 153 |  |
| [crates/raptor-app/src/desktop/switch.rs](../crates/raptor-app/src/desktop/switch.rs) | Rust | B/D | 214 | fallback |
| [crates/raptor-app/src/desktop/toast.rs](../crates/raptor-app/src/desktop/toast.rs) | Rust | B/D | 96 |  |
| [crates/raptor-app/src/desktop/ui.rs](../crates/raptor-app/src/desktop/ui.rs) | Rust | B/D | 693 | fallback |
| [crates/raptor-app/src/desktop/workflows.rs](../crates/raptor-app/src/desktop/workflows.rs) | Rust | B/D | 501 |  |
| [crates/raptor-engine/blood/desktop.blood](../crates/raptor-engine/blood/desktop.blood) | Blood | A | 238 |  |
| [crates/raptor-engine/blood/rich_text.blood](../crates/raptor-engine/blood/rich_text.blood) | Blood | A | 123 |  |
| [crates/raptor-package/blood/archive.blood](../crates/raptor-package/blood/archive.blood) | Blood | A | 152 |  |
| [crates/raptor-package/blood/installer.blood](../crates/raptor-package/blood/installer.blood) | Blood | A | 154 |  |
| [crates/raptor-package/blood/package_plan.blood](../crates/raptor-package/blood/package_plan.blood) | Blood | A | 167 |  |
| [crates/raptor-package/src/bin/raptor-notices.rs](../crates/raptor-package/src/bin/raptor-notices.rs) | Rust | B/D | 310 |  |
| [crates/raptor-package/src/bin/raptor-setup.rs](../crates/raptor-package/src/bin/raptor-setup.rs) | Rust | B/D | 498 | fallback |
| [crates/raptor-package/src/lib.rs](../crates/raptor-package/src/lib.rs) | Rust | B/D | 357 | yes |
| [crates/raptor-package/src/main.rs](../crates/raptor-package/src/main.rs) | Rust | B/D | 362 | fallback |

</details>

<details>
<summary>Development, tests and build (131 files)</summary>

| Source | Language | Class | Lines | Blood cfg |
| --- | --- | --- | ---: | --- |
| [.cargo/config.toml](../.cargo/config.toml) | TOML | D | 3 |  |
| [.config/nextest.toml](../.config/nextest.toml) | TOML | D | 6 |  |
| [.githooks/pre-push](../.githooks/pre-push) | Shell | B/D | 21 |  |
| [.github/ISSUE_TEMPLATE/bug_report.yml](../.github/ISSUE_TEMPLATE/bug_report.yml) | YAML | D | 55 |  |
| [.github/ISSUE_TEMPLATE/config.yml](../.github/ISSUE_TEMPLATE/config.yml) | YAML | D | 5 |  |
| [.github/ISSUE_TEMPLATE/performance.yml](../.github/ISSUE_TEMPLATE/performance.yml) | YAML | D | 52 |  |
| [.github/workflows/audit.yml](../.github/workflows/audit.yml) | YAML | D | 33 |  |
| [.github/workflows/ci.yml](../.github/workflows/ci.yml) | YAML | D | 116 |  |
| [.github/workflows/drafters.yml](../.github/workflows/drafters.yml) | YAML | D | 31 |  |
| [.github/workflows/packages.yml](../.github/workflows/packages.yml) | YAML | D | 146 |  |
| [.github/workflows/release.yml](../.github/workflows/release.yml) | YAML | D | 44 |  |
| [Cargo.toml](../Cargo.toml) | TOML | D | 62 |  |
| [ci/bench_check.py](../ci/bench_check.py) | Python | B/D | 85 |  |
| [ci/compare_llamacpp.sh](../ci/compare_llamacpp.sh) | Shell | B/D | 25 |  |
| [ci/gpu_check.py](../ci/gpu_check.py) | Python | B/D | 155 |  |
| [ci/gpu_check.sh](../ci/gpu_check.sh) | Shell | B/D | 5 |  |
| [ci/model_fixtures.rs](../ci/model_fixtures.rs) | Rust | B/D | 22 |  |
| [ci/model_scope.py](../ci/model_scope.py) | Python | B/D | 109 |  |
| [ci/mtp_lossless.sh](../ci/mtp_lossless.sh) | Shell | B/D | 28 |  |
| [ci/naming_gate.sh](../ci/naming_gate.sh) | Shell | B/D | 31 |  |
| [ci/nightly_gpu_check.sh](../ci/nightly_gpu_check.sh) | Shell | B/D | 33 |  |
| [ci/render_build.py](../ci/render_build.py) | Python | B/D | 120 |  |
| [ci/render_sandbox.sh](../ci/render_sandbox.sh) | Shell | B/D | 48 |  |
| [ci/run_nextest.py](../ci/run_nextest.py) | Python | B/D | 32 |  |
| [ci/setup_blood.py](../ci/setup_blood.py) | Python | B/D | 121 |  |
| [ci/setup_glslang.ps1](../ci/setup_glslang.ps1) | PowerShell | B/D | 14 |  |
| [ci/smoke_windows.py](../ci/smoke_windows.py) | Python | B/D | 253 |  |
| [ci/soak.py](../ci/soak.py) | Python | B/D | 486 |  |
| [ci/soak.sh](../ci/soak.sh) | Shell | B/D | 32 |  |
| [ci/test_gpu_check.py](../ci/test_gpu_check.py) | Python | B/D | 225 |  |
| [ci/test_nextest_policy.py](../ci/test_nextest_policy.py) | Python | B/D | 76 |  |
| [ci/test_setup_blood.py](../ci/test_setup_blood.py) | Python | B/D | 50 |  |
| [ci/test_windows_pe.py](../ci/test_windows_pe.py) | Python | B/D | 47 |  |
| [ci/windows_pe.py](../ci/windows_pe.py) | Python | B/D | 93 |  |
| [crates/raptor-app/Cargo.toml](../crates/raptor-app/Cargo.toml) | TOML | D | 62 |  |
| [crates/raptor-app/build.rs](../crates/raptor-app/build.rs) | Rust | D | 43 |  |
| [crates/raptor-app/examples/decode_study.rs](../crates/raptor-app/examples/decode_study.rs) | Rust | B | 141 |  |
| [crates/raptor-app/examples/drive_train.rs](../crates/raptor-app/examples/drive_train.rs) | Rust | B | 185 |  |
| [crates/raptor-app/src/desktop/sharing/tunnel/tests.rs](../crates/raptor-app/src/desktop/sharing/tunnel/tests.rs) | Rust | B | 137 |  |
| [crates/raptor-cpu/Cargo.toml](../crates/raptor-cpu/Cargo.toml) | TOML | D | 14 |  |
| [crates/raptor-cpu/examples/bench_gemm.rs](../crates/raptor-cpu/examples/bench_gemm.rs) | Rust | B | 50 |  |
| [crates/raptor-cpu/examples/bench_gemv.rs](../crates/raptor-cpu/examples/bench_gemv.rs) | Rust | B | 53 |  |
| [crates/raptor-cpu/examples/real_tensor.rs](../crates/raptor-cpu/examples/real_tensor.rs) | Rust | B | 126 |  |
| [crates/raptor-cpu/examples/support/matrix.rs](../crates/raptor-cpu/examples/support/matrix.rs) | Rust | B | 53 |  |
| [crates/raptor-engine/Cargo.toml](../crates/raptor-engine/Cargo.toml) | TOML | D | 39 |  |
| [crates/raptor-engine/blood/Cargo.toml](../crates/raptor-engine/blood/Cargo.toml) | TOML | D | 14 |  |
| [crates/raptor-engine/blood/build.rs](../crates/raptor-engine/blood/build.rs) | Rust | D | 58 |  |
| [crates/raptor-engine/blood/package.blood](../crates/raptor-engine/blood/package.blood) | Blood | D | 5 |  |
| [crates/raptor-engine/examples/raptor_pack.rs](../crates/raptor-engine/examples/raptor_pack.rs) | Rust | B | 31 |  |
| [crates/raptor-engine/examples/vision_chat.rs](../crates/raptor-engine/examples/vision_chat.rs) | Rust | B | 101 |  |
| [crates/raptor-engine/examples/vision_debug.rs](../crates/raptor-engine/examples/vision_debug.rs) | Rust | B | 106 |  |
| [crates/raptor-engine/src/engine/constrained_drive_tests.rs](../crates/raptor-engine/src/engine/constrained_drive_tests.rs) | Rust | B | 220 |  |
| [crates/raptor-engine/src/engine/control_tests.rs](../crates/raptor-engine/src/engine/control_tests.rs) | Rust | B | 939 |  |
| [crates/raptor-engine/src/engine/tests.rs](../crates/raptor-engine/src/engine/tests.rs) | Rust | B | 1,650 |  |
| [crates/raptor-engine/src/hip_exec/tests.rs](../crates/raptor-engine/src/hip_exec/tests.rs) | Rust | B | 171 |  |
| [crates/raptor-engine/src/vk_exec/tests.rs](../crates/raptor-engine/src/vk_exec/tests.rs) | Rust | B | 67 |  |
| [crates/raptor-engine/tests/cpu_bonsai.rs](../crates/raptor-engine/tests/cpu_bonsai.rs) | Rust | B | 55 |  |
| [crates/raptor-engine/tests/cpu_synth.rs](../crates/raptor-engine/tests/cpu_synth.rs) | Rust | B | 2,854 |  |
| [crates/raptor-engine/tests/hostile_audio.rs](../crates/raptor-engine/tests/hostile_audio.rs) | Rust | B | 69 |  |
| [crates/raptor-engine/tests/hostile_models.rs](../crates/raptor-engine/tests/hostile_models.rs) | Rust | B | 678 |  |
| [crates/raptor-federation/Cargo.toml](../crates/raptor-federation/Cargo.toml) | TOML | D | 16 |  |
| [crates/raptor-gguf/Cargo.toml](../crates/raptor-gguf/Cargo.toml) | TOML | D | 17 |  |
| [crates/raptor-hip/Cargo.toml](../crates/raptor-hip/Cargo.toml) | TOML | D | 17 |  |
| [crates/raptor-kv/Cargo.toml](../crates/raptor-kv/Cargo.toml) | TOML | D | 9 |  |
| [crates/raptor-package/Cargo.toml](../crates/raptor-package/Cargo.toml) | TOML | D | 26 |  |
| [crates/raptor-package/blood/package.blood](../crates/raptor-package/blood/package.blood) | Blood | D | 6 |  |
| [crates/raptor-package/build.rs](../crates/raptor-package/build.rs) | Rust | D | 52 |  |
| [crates/raptor-server/Cargo.toml](../crates/raptor-server/Cargo.toml) | TOML | D | 57 |  |
| [crates/raptor-server/src/documents/hostile.rs](../crates/raptor-server/src/documents/hostile.rs) | Rust | B | 329 |  |
| [crates/raptor-server/src/tests.rs](../crates/raptor-server/src/tests.rs) | Rust | B | 1,491 |  |
| [crates/raptor-server/tests/fixtures/pdf/make_fixtures.py](../crates/raptor-server/tests/fixtures/pdf/make_fixtures.py) | Python | B | 130 |  |
| [crates/raptor-server/tests/model_folders.rs](../crates/raptor-server/tests/model_folders.rs) | Rust | B | 138 |  |
| [crates/raptor-server/tests/sharing.rs](../crates/raptor-server/tests/sharing.rs) | Rust | B | 124 |  |
| [crates/raptor-sysfs/Cargo.toml](../crates/raptor-sysfs/Cargo.toml) | TOML | D | 18 |  |
| [crates/raptor-tok/Cargo.toml](../crates/raptor-tok/Cargo.toml) | TOML | D | 21 |  |
| [crates/raptor-tok/examples/model_parity.rs](../crates/raptor-tok/examples/model_parity.rs) | Rust | B | 181 | yes |
| [crates/raptor-tok/examples/tok_dump.rs](../crates/raptor-tok/examples/tok_dump.rs) | Rust | B | 86 |  |
| [crates/raptor-tok/examples/verify_prompt.rs](../crates/raptor-tok/examples/verify_prompt.rs) | Rust | B | 24 |  |
| [crates/raptor-tok/tests/hostile_templates.rs](../crates/raptor-tok/tests/hostile_templates.rs) | Rust | B | 82 |  |
| [crates/raptor-tok/tests/jinja_templates.rs](../crates/raptor-tok/tests/jinja_templates.rs) | Rust | B | 175 |  |
| [crates/raptor-vk/Cargo.toml](../crates/raptor-vk/Cargo.toml) | TOML | D | 15 |  |
| [crates/raptor-vk/build.rs](../crates/raptor-vk/build.rs) | Rust | D | 757 |  |
| [crates/raptor-vk/src/normalize_gates_tests.rs](../crates/raptor-vk/src/normalize_gates_tests.rs) | Rust | B | 137 |  |
| [crates/raptor-vk/src/tests.rs](../crates/raptor-vk/src/tests.rs) | Rust | B | 5,014 |  |
| [experiments/cubecl/Cargo.toml](../experiments/cubecl/Cargo.toml) | TOML | D | 12 |  |
| [experiments/cubecl/build.rs](../experiments/cubecl/build.rs) | Rust | B/D | 7 |  |
| [experiments/cubecl/src/main.rs](../experiments/cubecl/src/main.rs) | Rust | B/D | 132 |  |
| [rustfmt.toml](../rustfmt.toml) | TOML | D | 1 |  |
| [scripts/New-Drafter.ps1](../scripts/New-Drafter.ps1) | PowerShell | B/D | 63 |  |
| [scripts/bench_control.py](../scripts/bench_control.py) | Python | B/D | 216 |  |
| [scripts/blood_inventory.py](../scripts/blood_inventory.py) | Python | B/D | 260 |  |
| [scripts/build_blood.ps1](../scripts/build_blood.ps1) | PowerShell | B/D | 25 |  |
| [scripts/decode_study.py](../scripts/decode_study.py) | Python | B/D | 99 |  |
| [scripts/depth_compare.py](../scripts/depth_compare.py) | Python | B/D | 85 |  |
| [scripts/drafters.py](../scripts/drafters.py) | Python | B/D | 264 |  |
| [scripts/drive_curriculum.py](../scripts/drive_curriculum.py) | Python | B/D | 174 |  |
| [scripts/drive_training.py](../scripts/drive_training.py) | Python | B/D | 352 |  |
| [scripts/expert_blood/__init__.py](../scripts/expert_blood/__init__.py) | Python | B/D | 15 |  |
| [scripts/expert_blood/main.blood](../scripts/expert_blood/main.blood) | Blood | A | 229 |  |
| [scripts/expert_blood/package.blood](../scripts/expert_blood/package.blood) | Blood | D | 5 |  |
| [scripts/expert_profile.py](../scripts/expert_profile.py) | Python | B/D | 56 |  |
| [scripts/expert_replay.py](../scripts/expert_replay.py) | Python | B/D | 152 |  |
| [scripts/ggml_data.py](../scripts/ggml_data.py) | Python | B/D | 52 |  |
| [scripts/gpu_bench.py](../scripts/gpu_bench.py) | Python | B/D | 868 |  |
| [scripts/kv_blood/__init__.py](../scripts/kv_blood/__init__.py) | Python | B/D | 12 |  |
| [scripts/kv_blood/codebooks.blood](../scripts/kv_blood/codebooks.blood) | Blood | A | 173 |  |
| [scripts/kv_blood/main.blood](../scripts/kv_blood/main.blood) | Blood | A | 206 |  |
| [scripts/kv_blood/package.blood](../scripts/kv_blood/package.blood) | Blood | D | 5 |  |
| [scripts/kv_codebooks.py](../scripts/kv_codebooks.py) | Python | B/D | 94 |  |
| [scripts/kv_compare.py](../scripts/kv_compare.py) | Python | B/D | 78 |  |
| [scripts/numbered_lookup.py](../scripts/numbered_lookup.py) | Python | B/D | 138 |  |
| [scripts/official_runtime.py](../scripts/official_runtime.py) | Python | B/D | 191 |  |
| [scripts/release_guard.py](../scripts/release_guard.py) | Python | B/D | 134 |  |
| [scripts/slot_mtp.py](../scripts/slot_mtp.py) | Python | B/D | 186 |  |
| [scripts/starter_headers.py](../scripts/starter_headers.py) | Python | B/D | 66 |  |
| [scripts/test_decode_study.py](../scripts/test_decode_study.py) | Python | B/D | 33 |  |
| [scripts/test_drafters.py](../scripts/test_drafters.py) | Python | B/D | 111 |  |
| [scripts/test_drive_training.py](../scripts/test_drive_training.py) | Python | B/D | 132 |  |
| [scripts/test_expert_replay.py](../scripts/test_expert_replay.py) | Python | B/D | 108 |  |
| [scripts/test_gpu_bench.py](../scripts/test_gpu_bench.py) | Python | B/D | 802 |  |
| [scripts/test_kv_blood.py](../scripts/test_kv_blood.py) | Python | B/D | 65 |  |
| [scripts/test_official_runtime.py](../scripts/test_official_runtime.py) | Python | B/D | 120 |  |
| [scripts/test_release_guard.py](../scripts/test_release_guard.py) | Python | B/D | 93 |  |
| [scripts/test_runtime.py](../scripts/test_runtime.py) | Python | B/D | 409 |  |
| [scripts/test_tune_placement.py](../scripts/test_tune_placement.py) | Python | B/D | 83 |  |
| [scripts/test_win_resources.py](../scripts/test_win_resources.py) | Python | B/D | 94 |  |
| [scripts/tune_placement.py](../scripts/tune_placement.py) | Python | B/D | 154 |  |
| [scripts/tune_runtime.py](../scripts/tune_runtime.py) | Python | B/D | 301 |  |
| [scripts/validate_windows.py](../scripts/validate_windows.py) | Python | B/D | 1,163 |  |
| [scripts/verify_chat_limits.py](../scripts/verify_chat_limits.py) | Python | B/D | 64 |  |
| [scripts/win_resources.py](../scripts/win_resources.py) | Python | B/D | 219 |  |

</details>
