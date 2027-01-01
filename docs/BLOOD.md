# In-process Blood decoding

Use `raptor-app/blood,raptor-package/blood` for the desktop, CLI, API and distribution tools. The narrower `raptor-engine/blood` feature enables inference alone. The standard build remains available on machines without Blood. Both builds use the same model formats and tokenizers. Vulkan is the default backend. Eligible models can use native DFlash2 verification on Vulkan. Inference runs in process.

The [migration inventory](BLOOD-MIGRATION.md) tracks source counts, ownership and outstanding work. See the [hardware interface](BLOOD-HARDWARE.md) for ABI layout, lifetime and device requirements.

The port covers these decisions.

| Work | Source |
| --- | --- |
| Expand media positions and cache identities | [media.blood](../crates/raptor-engine/blood/media.blood) |
| Prepare spectrograms, normalize encoder rows and segment transcripts | [audio_features.blood](../crates/raptor-engine/blood/audio_features.blood), [encoder_math.blood](../crates/raptor-engine/blood/encoder_math.blood) and [asr.blood](../crates/raptor-engine/blood/asr.blood) |
| Check layer geometry, adapter ranges and conversion rules | [model_config.blood](../crates/raptor-engine/blood/model_config.blood), [matrix.blood](../crates/raptor-engine/blood/matrix.blood) and [shrink.blood](../crates/raptor-engine/blood/shrink.blood) |
| Apply host RMS normalization and signed Walsh transforms | [cpu_ops.blood](../crates/raptor-engine/blood/cpu_ops.blood) |
| Check diffusion GPU geometry before upload | [canvas_gpu.blood](../crates/raptor-engine/blood/canvas_gpu.blood) |
| Sample diffusion rows and decide convergence | [diffusion.blood](../crates/raptor-engine/blood/diffusion.blood) |
| Select reasoning behavior and document extraction limits | [server_policy.blood](../crates/raptor-engine/blood/server_policy.blood) |
| Compose the desktop, navigate, edit messages and split code fences | [desktop.blood](../crates/raptor-engine/blood/desktop.blood) |
| Plan Windows, Debian and Arch packages, choose updates and drive installation | [package plan](../crates/raptor-package/blood/package_plan.blood) and [installer](../crates/raptor-package/blood/installer.blood) |
| Choose verification widths, reserve the anchor row, time probes and limit speculative depth | [depth.blood](../crates/raptor-engine/blood/depth.blood) |
| Pause and retry costly drafts based on measured time per emitted token | [pace.blood](../crates/raptor-engine/blood/pace.blood) |
| Match recent prompt spans, learn successors and rank suffix continuations | [lookup.blood](../crates/raptor-engine/blood/lookup.blood) |
| Apply repeat penalties and grammar masks, choose greedy tokens on the CPU, scan small top-k sets, draw from sorted and unordered candidates, normalize the target for rejection, select DFlash2 proposals, verify draft probabilities and find matching prefixes | [sampling.blood](../crates/raptor-engine/blood/sampling.blood) |
| Budget VRAM per matrix, rewind the ring window and score complete DFlash2 blocks with the mapped BF16 predecessor and successor tables | [dflash.blood](../crates/raptor-engine/blood/dflash.blood) |
| Drive the anchor, context shift, proposal, paired MTP and plain forward phases, enforce context limits and adjust retries | [generation.blood](../crates/raptor-engine/blood/generation.blood) |
| Prepare candidate sets, select large top-k heaps and nucleus prefixes, and sample verified rows through the first mismatch | [candidates.blood](../crates/raptor-engine/blood/candidates.blood) |
| Compute unpenalized log probabilities and retain the most likely alternatives in stable order | [logprobs.blood](../crates/raptor-engine/blood/logprobs.blood) |
| Build the stop-pattern automaton and handle matches split across token boundaries | [stop.blood](../crates/raptor-engine/blood/stop.blood) |
| Allocate KV pages, compare complete token keys, pin shared pages, evict cold leaves before reused leaves, and export prefixes | [pager.blood](../crates/raptor-engine/blood/pager.blood) |
| Classify Drive prompts, combine votes from independent families and rank rules | [training.blood](../crates/raptor-engine/blood/training.blood) |
| Index Drive packs, choose prompt bindings, local continuations or stored rules and filter proposals before target verification | [drive.blood](../crates/raptor-engine/blood/drive.blood) |
| Place dense weights and experts, split FFN work across CPU and GPU, size KV pages and reuse sliding-window rings | [memory.blood](../crates/raptor-engine/blood/memory.blood) |
| Place Qwen4 experts, distribute equal-cost cache slots, and size verification and prefill reservations | [placement.blood](../crates/raptor-engine/blood/placement.blood) |
| Size GPU submissions, enforce KV limits, choose prefix checkpoints, and admit queued prompts | [schedule.blood](../crates/raptor-engine/blood/schedule.blood) |
| Parse the GGUF header, check metadata spans and validate tensor dimensions, byte sizes and file bounds | [gguf.blood](../crates/raptor-engine/blood/gguf.blood) |
| Parse JSON tokens, build vocabulary masks, track reasoning tokens and force transitions at the configured limit | [grammar.blood](../crates/raptor-engine/blood/grammar.blood) |
| Rank and merge token pairs for byte-level BPE, Gemma 4 and SentencePiece | [merge.blood](../crates/raptor-engine/blood/merge.blood) |
| Merge snapshot boundaries, bound prefill on devices without internal cancellation checks and request hidden rows | [prefill.blood](../crates/raptor-engine/blood/prefill.blood) |
| Commit the verified prefix, choose a correction or bonus and decide how many rows to restore | [commit.blood](../crates/raptor-engine/blood/commit.blood) |
| Plan active slots together, bound pending prompt segments and choose MTP probes | [slots.blood](../crates/raptor-engine/blood/slots.blood) |
| Choose retained turns, CLI input and context, JSON mode, reply limits, reasoning settings and request routing | [requests.blood](../crates/raptor-engine/blood/requests.blood) |
| Scan fragmented message delimiters and transition between reasoning, header, tool and content states | [stream.blood](../crates/raptor-engine/blood/stream.blood) |
| Compile per-layer Qwen4 schedules, plan attention, rollback and Vulkan scratch | [qwen_graph.blood](../crates/raptor-engine/blood/qwen_graph.blood), [vulkan.blood](../crates/raptor-engine/blood/vulkan.blood) |
| Split common tokenizer inputs, process literal and special tokens, emit fallback bytes and retain incomplete UTF-8 | [tokenize.blood](../crates/raptor-engine/blood/tokenize.blood) |

## Execution boundaries

The [shared library](../crates/raptor-engine/blood/Cargo.toml) is enabled by the engine's Blood feature for the model reader and tokenizer as well. The feature is optional. The standard build uses Rust implementations, which also provide reference results for tests.

* The [generation driver](../crates/raptor-engine/src/engine/round.rs) lends the executor to Blood synchronously. [Native operations](../crates/raptor-engine/src/engine/generate.rs) observe cancellation, obtain logits, update device state and stream tokens. Preselected target IDs need at most one emission callback per accepted prefix. Sampled rows need the updated history after each token. Rust captures panics and resumes unwinding on return.
* The [tokenizer bindings](../crates/raptor-tok/src/blood.rs) provide vocabulary storage, character properties, normalization and SentencePiece dictionary lookups. Blood builds BPE ranks and merges complete fragments without calling Rust on every pair. [Grammar bindings](../crates/raptor-tok/src/blood_grammar.rs) lend Blood the token byte table and parser stack. Rust retains model-specific splitters, end markers, cached masks, JSON Schema and chat templates.
* The [model reader](../crates/raptor-gguf/src/blood.rs) supplies memory maps. Blood decodes typed metadata, selects quantization layouts, validates spans and recognizes shard suffixes. Rust materializes owned values and joins the mapped files.
* [Batch plans](../crates/raptor-engine/src/engine/batch_plan.rs) use a stack table for up to eight slots. [Request policy](../crates/raptor-engine/src/request.rs) and [stream state](../crates/raptor-engine/src/stream.rs) are shared with the API and CLI. Queue locks, string storage, model-specific message header classification and HTTP transport stay with the caller.
* The [pager](../crates/raptor-engine/src/blood/pager.rs) stores page metadata and exact keys in caller-owned arrays. Blood owns indexing and eviction. Rust owns device allocations, checkpoint I/O, disk compression, recurrent state and memory telemetry.
* Rust records device commands, owns model tensors, performs model-specific work and manages sessions and operating system calls. See [desktop and distribution](#desktop-and-distribution) for the product boundary.

[Recurrent checkpoints](../crates/raptor-engine/blood/checkpoints.blood) compute
a pair of rolling values for every complete token page. Blood chooses periodic
snapshots after the cached prefix and a page near the chat header. The
[snapshot cache](../crates/raptor-engine/src/engine/prefix.rs) skips existing
keys and owns the byte budget and executor state.

### Drive and memory checks

The [Drive adapter](../crates/raptor-engine/src/raptor/drive.rs) flattens each pack into one token array and a table of offsets. Blood sorts the rules once, preserving the original ordinal for attribution. A duplicate keeps the last entry. Request bindings stay in prompt order. Blood checks bindings before local history and then looks for the longest matching rule, trying the specific profile, parent and shared table in that order. A rejected rule cannot fall through to a less specific rule. The target still verifies every proposal. Pack files, fingerprints and user settings keep their existing format.

The [memory planner](../crates/raptor-engine/src/engine/memory.rs) reads device budgets and tensor sizes. Blood calculates the number of whole expert layers to move in executor order. It also sizes per-head KV blocks and applies the same page and context limits to host RAM, device memory and Vulkan buffer sizes. A [sliding-window lease](../crates/raptor-engine/src/swa_pool.rs) can resume only on a complete matched page whose preceding window survived all writes, including rejected drafts. Rust retains the lease queue and owns its token buffers.

See the [paired Vulkan measurements](DECODE-EXPERIMENTS.md#31-december-2026---blood-drive-and-memory-planning-on-vulkan) for the comparison with the previous Blood build. The optional [KV tool](KV-COMPARISON.md#verify-the-kv-codebooks) and [expert trace tool](EXPERT-REPLAY.md#offline-blood-replay) run independently of the installed desktop application.

Run the following model-free checks from the checkout root in a disposable test profile. Repeat without the feature to exercise the Rust implementation.

```powershell
cargo test --locked --release -p raptor-engine --features blood --lib -- --test-threads=1
cargo test --locked -p raptor-engine --no-default-features --features blood --test cpu_synth -- --test-threads=1
python scripts/blood_inventory.py --check
```

## Build on Windows x64

Use Blood 0.0.27, Clang 16 or newer, LLD, the MSVC C++ tools and Windows SDK, plus the [ordinary desktop build prerequisites](DESKTOP.md). Put the Blood and LLVM binary directories on PATH. Set `BLOOD_CC` to the Clang executable when multiple compilers are installed. The [package manifest](../crates/raptor-engine/blood/package.blood) pins the language version. The Cargo build runs the compiler with `--frozen`.

The application and packages target x86-64. Fetch the pinned Blood packages `binfmt`, `tar` and `zip` into the development cache before the first frozen build. The [distribution lockfile](../crates/raptor-package/blood/package.lock) records the exact source hashes. Installed applications do not need the package cache.

From the checkout root, run the following commands in PowerShell.

```powershell
Push-Location crates/raptor-package/blood
blood pkg fetch
Pop-Location
Push-Location crates/raptor-engine/blood
blood check
blood lint
blood test --engine native
Pop-Location
./scripts/build_blood.ps1
./target/release/raptor-cli.exe hw
cargo test --locked --release -p raptor-gguf -p raptor-tok --features raptor-gguf/blood,raptor-tok/blood --lib -- --test-threads=1
cargo test --locked --release -p raptor-engine --features blood --lib -- --test-threads=1
cargo test --locked --release -p raptor-vk --lib -- --test-threads=1
cargo test --locked --release -p raptor-server -p raptor-federation -p raptor-app -p raptor-package --features raptor-app/blood,raptor-package/blood --lib --bins -- --test-threads=1
```

Use a disposable test home and model library as described in the [project guide](../AGENTS.md). The [build helper](../scripts/build_blood.ps1) uses the Cargo output for this invocation to stage the matching `raptor_blood.dll` beside the three programs. Cargo supplies the library search path for tests. A Windows build copied elsewhere needs the matching DLL.

To create local packages, set `RAPTOR_BLOOD_HOME` to the directory containing the Blood distribution's LICENSE, THIRD-PARTY-NOTICES.md and UNICODE-LICENSE.txt. Use a fresh output directory for each build.

```powershell
./target/release/raptor-notices.exe target/notices.txt
./target/release/raptor-package.exe x64 target/release target/notices.txt target/windows-release
python ci/smoke_windows.py
```

The [packager](../crates/raptor-package/src/main.rs) checks the DLL digest embedded in each program, rejects mixed builds, and includes the Blood notices. The smoke check examines runtime imports and checks the portable and installed files against the build. The Linux x86-64 GNU build path uses Blood's static library mode and needs separate native verification. Cross-compilation uses the standard build.

## Interface and checks

The [Cargo build script](../crates/raptor-engine/blood/build.rs) emits a C header in the Cargo output directory. Review its signatures when changing the [bindings](../crates/raptor-engine/src/blood.rs) or [gate state](../crates/raptor-engine/src/blood/gates.rs). Each call borrows disjoint mutable slices or flat C-layout records for its duration. Rust owns the storage and checks the thread-local trap status before using the result. Each request retains its own random stream and lookup tables.

## Desktop and distribution

[Starter recommendations](../crates/raptor-engine/blood/starter.blood) apply
memory, context and disk thresholds to the local fit report. Blood picks the
quick and intermediate alternatives from the eligible catalogue. It also
checks which backend and version labels the About dialog may display.

The [Blood product build](../scripts/build_blood.ps1) enables the engine, UI and package features together. The desktop reads [window dimensions, theme colors, menu order and timers](../crates/raptor-engine/blood/desktop.blood) once. Each frame the [renderer](../crates/raptor-app/src/desktop/interface.rs) requests the next action after the preceding action returns. This keeps workflow state, shortcuts, switches and dialogs synchronized with clicks. Blood supplies the sidebar vector paths, file dialog defaults, setup task ranking and keyboard action targets. It also selects enabled controls, plans message edits and splits fenced code. [Text layout](../crates/raptor-engine/blood/rich_text.blood) produces runs of styled text in bounded batches for lists, links, inline formatting and code highlighting. Rust still draws the egui widgets and runs device, networking, session and storage services.

The [distribution package](../crates/raptor-package/blood/package_plan.blood) lists the precise input files, executable architectures, permissions, launcher contents, archive names and Linux metadata. The [installer](../crates/raptor-package/blood/installer.blood) constructs and validates the archive footer, compares stable versions and runs a backup and replacement transaction. A failed replacement rolls back completed backups in reverse order. If any restoration fails, the original files remain in the reported backup folder. The [archive writer and reader](../crates/raptor-package/blood/archive.blood) use Blood ZIP, tar and gzip. Setup checks the entry count, order, names, attributes, size limits and decompressed data before replacement. Only an index into the manifest reaches the staging callback. Blood controls quiet mode, consent, shortcut creation and optional launch. The [host](../crates/raptor-package/src/lib.rs) supplies the filesystem calls and native bindings. Blood frames the Debian ar container. Rust also handles HTTPS, release digest verification, dialog display and Windows shell calls.

[Chat history](../crates/raptor-engine/blood/history.blood) validates IDs and sorts the directory index by the full nanosecond timestamp and ID. Deletion markers remain visible across page boundaries. Blood checks the expected revision and orders temporary writes, replacement and failure cleanup. The [store](../crates/raptor-server/src/routes/chats.rs) holds the lock, serializes JSON and performs each file operation. Existing file formats and profile locations are unchanged.

[Network framing](../crates/raptor-engine/blood/transport.blood) decodes partial and buffered chunked responses for the fleet relay. The native runtime provides sockets, timeouts, HTTP serving and TLS. [Concurrent generation](../crates/raptor-engine/blood/slots.blood) drives the sampling, page reservation, early termination and final text operations through a synchronous [callback](../crates/raptor-engine/src/engine/batch_plan.rs). Device dispatch and synchronization remain native.

To remove a staged Windows installation, run its matching setup executable with `/uninstall /dir=<absolute-path>`. Use a dedicated installation directory. Keep the setup executable outside it. Removal is limited to managed assets and preserves unrelated files. Test updates, rollback and removal with an isolated profile.

The [official runtime](OFFICIAL-RUNTIME.md) uses a separate in-process adapter. To verify the [GGML constants](../crates/raptor-gguf/src/ggml_data.rs), run `python scripts/ggml_data.py PATH_TO_GGML_COMMON_H` with the exact [upstream header](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/ggml/src/ggml-common.h). Use `--write` to regenerate them. The script rejects other digests. Keep the [license](../crates/raptor-gguf/LICENSE-ggml) with the tables. The Blood codebook test and `shader_codebook_abi` check the Vulkan buffer layout.

The Windows GNU build also works with x86-64 MinGW-w64 and the Windows GNU Rust toolchain. Generate notices for the target triple of the packaged executables. For Linux cross-builds from Windows, use the [cross-build instructions](OFFICIAL-RUNTIME.md#ubuntu-and-arch-linux), restore the host Cargo target directory, then run the following from the repository root.

```powershell
./target/release/raptor-notices.exe target/linux-notices.txt x86_64-unknown-linux-gnu
./target/release/raptor-package.exe linux target/linux-build/x86_64-unknown-linux-gnu/release target/linux-notices.txt target/linux-packages
```

The Linux packages contain the regular in-process build. The optional upstream libraries are separately provisioned. An ELF or archive check on Windows does not establish native installation or Vulkan execution on Linux.

Blood 0.0.27 has no Windows static library target. Setup and the package builder carry their own distribution library and require no preinstalled Blood runtime. They load a verified temporary copy by absolute path. A worker thread calls the exports and exits before the host unloads the library. The separate engine DLL belongs beside the desktop, CLI and server. The Rust-only build remains available for other x86-64 toolchains.

The native backend choices are `vk` (default), `hip` and `cpu`. Native HIP support depends on the architecture and build. The default build is self-contained. An [explicit Windows x64 option](OFFICIAL-RUNTIME.md) loads upstream Vulkan DLLs in process. The old llama-backed CUDA path is retired. Use Vulkan on compatible NVIDIA devices. Unsupported models remain visible in the catalog and cannot trigger a fallback server. The CLI parity test compares native Vulkan and CPU logits.

```powershell
Push-Location crates/raptor-package/blood
blood check
blood lint
blood test --engine native
Pop-Location
cargo test --locked --release -p raptor-package --features blood -- --test-threads=1
cargo test --locked --release -p raptor-app --features blood --bin RaptorLLM -- --test-threads=1
```

### Compare model reading and tokenization

The [CPU fixture](../crates/raptor-tok/examples/model_parity.rs) compares metadata, tensor descriptions, vocabulary bytes, token IDs, incremental pieces including empty pushes, and full text. It reads headers only. Run the synthetic case first. For each approved target set `$fixture` to the verified first filename in a dedicated library and repeat the block. Use an absolute path. The four calls use A/B/B/A order. Cargo selects the matching DLL automatically. Compare internal timings separately from process startup.

```powershell
$fixture = '--synthetic'
$reference = $null
foreach ($arm in 'A','B','B','A') {
    $flags = @()
    if ($arm -eq 'B') { $flags = @('--features','raptor-tok/blood,raptor-gguf/blood') }
    $json = cargo run --locked --release -p raptor-tok --example model_parity @flags -- $fixture
    if ($LASTEXITCODE) { throw 'Model comparison failed' }
    $report = $json | ConvertFrom-Json
    if ($report.blood -ne ($arm -eq 'B')) { throw 'Wrong tokenizer build' }
    $checks = $report.checks | ConvertTo-Json -Depth 10 -Compress
    if ($null -eq $reference) { $reference = $checks }
    if ($checks -cne $reference) { throw "Mismatch on arm $arm" }
    $report.times | ConvertTo-Json -Depth 10 -Compress
}
```

### Compare two packaged Blood builds

Use separate isolated model directories and a fresh report path per model. The script records Blood DLL and executable hashes. Require native MTP for Qwen.

```powershell
python scripts/gpu_bench.py --cli $baseline --candidate-cli $candidate --model $target --gpu $gpu --driver $driver --ctx 16384 --tokens 96 --workloads audit code --measure --require-double --idle-timeout 600 --history $history --out $museReport
python scripts/gpu_bench.py --cli $baseline --candidate-cli $candidate --model $qwenFirst --require-mtp --gpu $gpu --driver $driver --ctx 16384 --tokens 96 --workloads audit code --measure --require-double --idle-timeout 600 --history $history --out $qwenReport
```

For an intentional replication add `--repeat-reason` and describe the changed variable. The doubling gate is deliberately strict. Review output hashes, uncached rates and both run orders even when it fails.

## Run DFlash2 on Vulkan

Use `--backend vk` to select the in-process Vulkan executor explicitly. The package contains no weights. For development, use only a target and draft pair explicitly approved for testing. Check the [model restrictions](../AGENTS.md) before staging files. Set `$target` and `$draft` to the isolated absolute filenames.

```powershell
./target/release/raptor-cli.exe run --backend vk --model $target --dflash-model $draft --dflash-sampling greedy --no-think --temp 0.6 --top-k 40 --top-p 0.95 --min-p 0 --seed 42 --max-ctx 2048 --max-tokens 96 --prompt "Write Python code to merge overlapping intervals."
```

An explicit file must attach or the CLI fails. The loader reports the matrix budget and the attached layers. For a desktop or API session, use one matching draft sibling in the model directory or point `RAPTOR_DFLASH_MODEL` at the file for that process. Avoid a global override when serving unrelated models. Set `RAPTOR_DFLASH=0` to disable discovery. Keep Qwen in its own library with both shards and use its native MTP head.

BloodInference uses greedy proposals with a sampled target. In this mode the target sampler draws each token and keeps a matching proposal. The default `probabilistic` mode samples DFlash2 proposals and verifies them against the target using rejection sampling. At temperature zero both use greedy verification. A timing gate can pause drafting when it costs more than it saves.

The [Windows validator](../scripts/validate_windows.py) accepts `--models Muse --muse-dir $targetFolder --muse-dflash $draft`. It checks the staged draft hash before loading the model, tests the native window and checks that the API advertises one chat model. Supply the usual `--folder`, `--gpu` and fresh `--out` directory. When another worktree or comparison is using the GPU, pass `--reservation-timeout 1800` to wait up to 30 minutes before creating the report directory. When running both models, only the Muse library gets the draft.

For a paired test, add `--candidate-dflash $draft` to the [GPU benchmark](../scripts/gpu_bench.py) with a candidate CLI that supports `--dflash-model`. This disables sibling discovery for A, measures proposals on B and records the draft filename, size and hash. Omit it and use `--require-mtp` on Qwen. For a placement control on a single CLI run, `RAPTOR_DFLASH_GTT=1` forces the GPU to read the draft matrices from host RAM. See the [experiment log](DECODE-EXPERIMENTS.md) for the Vulkan results and the separate BloodInference llama.cpp HIP reference.

### Muse verification controls

Vulkan DFlash2 supports two optional per-process settings. The default keeps the checkpoint's normal block and has no confidence cutoff. These overrides apply only to dense Vulkan sessions with a DFlash2 selector. Keep the target and draft in an isolated library for these tests.

- `RAPTOR_DFLASH_MAX_PROPOSALS` bounds the number of masked positions the draft generates per round. The anchor occupies one additional row. The checkpoint block size and remaining token budget still apply. A limit of 3 uses up to four verification rows.
- `RAPTOR_DFLASH_MIN_LIKELY` stops a proposed sequence before its cumulative probability falls below a value in (0, 1]. It always permits the first proposal. The selector uses its own top-k probabilities. The target still verifies every proposed token. Omit this setting to remove the cutoff.

For paired measurements add `--dflash-max-proposals 3` or `--dflash-max-proposals 7 --dflash-min-likely 0.1` alongside `--candidate-dflash $draft`. The harness applies these settings to B only. It checks the reported limit, the cutoff and the total verified proposals against the round count. For four-row target verification on supported Radeon devices, combine `--dflash-max-proposals 3` with `--trial vk-verify`. Set `RAPTOR_VK_VERIFY=1` in the individual application process to use these kernels outside the benchmark. With `--paired-dflash`, A also loads the same checkpoint with its usual width. Keep the plain control in a separate comparison. Check output digests and measure prompt processing separately from generation. See [results](DECODE-EXPERIMENTS.md#muse-generation-on-vulkan).
