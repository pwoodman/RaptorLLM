# In-process Blood decoding

Enable the Cargo feature `raptor-engine/blood` to run the Blood implementations in the CLI, desktop and API. The standard build remains available on machines without Blood. Both builds use the same model formats and tokenizers. When a dense transformer has a matching DFlash2 file, the Blood build automatically tries a packaged HIP or CUDA backend. Other models keep their ordinary backend. Neither starts a second inference process.

The [migration inventory](BLOOD-MIGRATION.md) tracks source counts, ownership and outstanding work. See the [hardware interface](BLOOD-HARDWARE.md) for ABI layout, lifetime and device requirements.

The port covers these decisions.

| Work | Source |
| --- | --- |
| Select the AMD or NVIDIA runtime from the GPU vendor and limit DFlash2 proposals to a complete mask block | [backend.blood](../crates/raptor-engine/blood/backend.blood) |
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
| Compile per-layer Qwen4 schedules, plan attention, rollback and Vulkan scratch and submit vendor decode, verify and proposal calls | [qwen_graph.blood](../crates/raptor-engine/blood/qwen_graph.blood), [vulkan.blood](../crates/raptor-engine/blood/vulkan.blood), [vendor.blood](../crates/raptor-engine/blood/vendor.blood) |
| Split common tokenizer inputs, process literal and special tokens, emit fallback bytes and retain incomplete UTF-8 | [tokenize.blood](../crates/raptor-engine/blood/tokenize.blood) |

## Execution boundaries

The [shared library](../crates/raptor-engine/blood/Cargo.toml) is enabled by the engine's Blood feature for the model reader and tokenizer as well. The feature is optional. The standard build uses Rust implementations, which also provide reference results for tests.

* The [generation driver](../crates/raptor-engine/src/engine/round.rs) lends the executor to Blood synchronously. [Native operations](../crates/raptor-engine/src/engine/generate.rs) observe cancellation, obtain logits, update device state and stream tokens. Preselected target IDs need at most one emission callback per accepted prefix. Sampled rows need the updated history after each token. Rust captures panics and resumes unwinding on return.
* The [tokenizer bindings](../crates/raptor-tok/src/blood.rs) provide vocabulary storage, character properties, normalization and SentencePiece dictionary lookups. Blood builds BPE ranks and merges complete fragments without calling Rust on every pair. [Grammar bindings](../crates/raptor-tok/src/blood_grammar.rs) lend Blood the token byte table and parser stack. Rust retains model-specific splitters, end markers, cached masks, JSON Schema and chat templates.
* The [model reader](../crates/raptor-gguf/src/blood.rs) supplies memory maps. Blood decodes typed metadata, selects quantization layouts, validates spans and recognizes shard suffixes. Rust materializes owned values and joins the mapped files.
* [Batch plans](../crates/raptor-engine/src/engine/batch_plan.rs) use a stack table for up to eight slots. [Request policy](../crates/raptor-engine/src/request.rs) and [stream state](../crates/raptor-engine/src/stream.rs) are shared with the API and CLI. Queue locks, string storage, model-specific message header classification and HTTP transport stay with the caller.
* The [pager](../crates/raptor-engine/src/blood/pager.rs) stores page metadata and exact keys in caller-owned arrays. Blood owns indexing and eviction. Rust owns device allocations, checkpoint I/O, disk compression, recurrent state and memory telemetry. A contiguous llama.cpp context uses its own KV allocator.
* Rust still records Vulkan commands, performs model-specific work, manages sessions, handles CLI and HTTP I/O, and owns the native UI and distribution tools. The vendor path retains llama.cpp and ggml graph construction, speculative features and GPU execution. Blood currently selects and issues the calls through a borrowed function table.

## Build on Windows x64

Use Blood 0.0.27, Clang 16 or newer, LLD, the MSVC C++ tools and Windows SDK, plus the [ordinary desktop build prerequisites](DESKTOP.md). Put the Blood and LLVM binary directories on PATH. Set `BLOOD_CC` to the Clang executable when multiple compilers are installed. The [package manifest](../crates/raptor-engine/blood/package.blood) pins the language version. The Cargo build runs the compiler with `--frozen`.

From the checkout root, run the following commands in PowerShell.

```powershell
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
cargo test --locked --release -p raptor-server --features raptor-engine/blood --lib -- --test-threads=1
```

Use a disposable test home and model library as described in the [project guide](../AGENTS.md). The [build helper](../scripts/build_blood.ps1) uses the Cargo output for this invocation to stage the matching `raptor_blood.dll` beside the three programs. Cargo supplies the library search path for tests. A Windows build copied elsewhere needs the matching DLL.

To create local packages, set `RAPTOR_BLOOD_HOME` to the directory containing the Blood distribution's LICENSE, THIRD-PARTY-NOTICES.md and UNICODE-LICENSE.txt. Use a fresh output directory for each build.

```powershell
./target/release/raptor-notices.exe target/notices.txt
./target/release/raptor-package.exe x64 target/release target/notices.txt target/windows-release
python ci/smoke_windows.py
```

The [packager](../crates/raptor-package/src/main.rs) checks the DLL digest embedded in each program, rejects mixed builds, and includes the Blood notices. The smoke check examines runtime imports and checks the portable and installed files against the build. The Linux x86-64 GNU build path uses Blood's static library mode and needs separate native verification. Windows ARM64 and cross-compilation use the standard build.

## Interface and checks

The [Cargo build script](../crates/raptor-engine/blood/build.rs) emits a C header in the Cargo output directory. Review its signatures when changing the [bindings](../crates/raptor-engine/src/blood.rs) or [gate state](../crates/raptor-engine/src/blood/gates.rs). Each call borrows disjoint mutable slices or flat C-layout records for its duration. Rust owns the storage and checks the thread-local trap status before using the result. Each request retains its own random stream and lookup tables.

## Use HIP on AMD or CUDA on NVIDIA

The optional [llama.cpp executor](../crates/raptor-engine/src/llama.rs) runs in the desktop, CLI and API process. It uses the [native bridge](../crates/raptor-engine/llama/bridge.cpp) to call the C++ speculative API from llama.cpp revision `2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5`. The bridge owns one target context and an optional paired DFlash2 context. It loads local files only. Blood selects the runtime and handles target sampling. The pinned upstream GPU kernels and DFlash2 selector run through ggml.

For Windows x64, build Blood as above and install the MSVC x64 build tools, CMake, Ninja and the GPU toolkit. Set `$source` to a clean checkout of the pinned revision. Run the appropriate command for the GPU. Set `HIP_PATH` for AMD or make `nvcc` available for NVIDIA. Specify `-GpuTargets` to limit the build to supported GPU architectures, for example `gfx1200` on the tested Radeon.

```powershell
./scripts/build_llama.ps1 -Source $source -Vendor hip -GpuTargets gfx1200
./scripts/build_llama.ps1 -Source $source -Vendor cuda
```

Use `-ConfigureOnly` to check the toolchain. On Windows, `-ExistingBuild` can point to a matching shared-library build of the same revision, ABI and GPU family with import libraries under `lib` and DLLs under `bin`. The script stages each backend separately in `target/release/backends/llama-hip` or `target/release/backends/llama-cuda`. The loader checks the selected SDK under `HIP_PATH` or `CUDA_PATH`, including `bin/x64` and `bin`. It also supports runtimes installed on PATH. Install the matching vendor runtime, BLAS libraries and MSVC runtime. Use `RAPTOR_PACKAGE_LLAMA=hip`, `cuda` or `hip,cuda` to include the corresponding staged add-ons in a Windows Blood package. The package excludes GPU SDKs, runtime installers and weights.

Use `raptor-cli hw` to identify the GPU. The application still uses Vulkan device enumeration and memory planning. Set `--gpu` when multiple devices are present. The driver and vendor runtime must expose the same GPU. Restart before switching vendors.

```powershell
./target/release/raptor-cli.exe run --backend llama-auto --model $target --dflash-model $draft --dflash-sampling greedy --max-ctx 2048 --max-tokens 96 --prompt "Merge overlapping intervals in Python."
./target/release/raptor-cli.exe run --backend llama-hip --model $target --plain --prompt "Explain how yeast works."
./target/release/raptor-server.exe --backend llama-cuda --models-dir $models
$env:RAPTOR_LLAMA_BACKEND = 'auto'
./target/release/RaptorLLM.exe
Remove-Item Env:RAPTOR_LLAMA_BACKEND
```

The desktop and API use the configured model catalog. A matching file beside the target takes priority. If there is no local match, a single `dflash-<model>-INT4-*.gguf` companion in a different configured model folder can match the full model name and embedding width. Multiple matches are ambiguous and are skipped. The CLI can use `--dflash-model` to name a draft in another directory. No files are copied and saved settings stay unchanged.

For short interactive requests with separate model and draft folders, run from the extracted package. Choose the target in the desktop. A 2,048-token context must fit both the prompt and reply. Increase it when needed and check the [longer-context measurements](DECODE-EXPERIMENTS.md#fresh-16k-hip-comparison).

```powershell
./RaptorLLM.exe --models-dir (Split-Path -Parent $target) --extra-models-dir (Split-Path -Parent $draft) --max-ctx 2048
```

The explicit modes `llama-hip` and `llama-cuda` require the selected runtime. The default `llama-auto` tries the matching runtime for dense targets with a DFlash2 checkpoint and falls back to Vulkan if unavailable. Qwen4 MoE keeps native MTP on Vulkan in auto mode. Use the ordinary backend for multi-slot batching, images, hidden states, prompt persistence, alternative draft models, custom KV formats and Drive packs. The vendor executor uses F16 KV, starts each request at position zero by default and requests all layers on one GPU. The device allocation report covers ggml model, context and compute buffers. Host mappings and driver overhead are separate. Leave headroom for both contexts. DFlash2 requires a compatible 16-token block and greedy proposals. The target can still sample. Set `RAPTOR_LLAMA_VERBOSE=1` for upstream diagnostics.

### Diagnose low draft acceptance

For HIP and CUDA, Blood starts with a draft immediately. Two consecutive rounds with at most one accepted proposal each trigger a short comparison using three tokens without the external drafter. Ordinary prompt lookup remains available. The gate then compares elapsed time per emitted token and pauses costly drafts with bounded retries. A new request starts with a fresh comparison. Set `RAPTOR_SELF_DRAFT=always` to reproduce the previous behavior for a control run and remove the override afterwards.

Use `RAPTOR_MEASURE=1` to inspect the DFlash proposal and acceptance counts, setup time, verification time and non-draft steps. With repeat, presence or frequency penalties, the verifier reads the same borrowed target rows and uses a scratch window of token IDs. A full 16-row block with 202,048 scores per row previously copied 24.7 MiB across two host buffers. Sampled and penalized verification still transfers target scores to the host.

### Vendor verification controls

The [source build](../crates/raptor-engine/llama/vendor.cmake) exports the pinned Git revision into the build directory before applying the HIP and CUDA patches. A stock `-ExistingBuild` retains the ordinary sampler and kernels. The executable discovers optional bridge functions at load time. Rebuild and package the backend DLLs together.

| Control | Behavior |
| --- | --- |
| `RAPTOR_VERIFY_WIDTHS=1` | Opt into adaptive width probes. Start with 15 proposals plus one anchor. Compare 8 and 16 positions by measured time per emitted token, ignore the initial cost of each shape, and require a 5% advantage to switch. Short verification still computes the entire draft block. `RAPTOR_ADAPTIVE=0` or forced drafting disables the probes. |
| `RAPTOR_LLAMA_DEVICE_GREEDY=0` | Force the host control. With a patched backend, eligible greedy verification returns one token ID per row. Ties use the first index. Sampling, penalties and constraints retain the ordinary path. |
| `RAPTOR_HIP_DRAFT_CHUNK_MIB` | Windows HIP only. Group DFlash2 draft weights into allocations of up to 64 MiB by default, keeping larger tensors intact. A late, large allocation can fall back to shared GPU memory even when the loader reports full offload. Use `0` for the unmodified layout or an integer from 32 through 4096 to tune. The target, CUDA and Vulkan keep their original layout. |
| `RAPTOR_VERIFY_MLP=1` | Opt into fused gate and up projections with SwiGLU when the backend already chooses 8-position MMVQ for matching IQ2_S, IQ3_S, IQ3_XXS or Q4_K weights. The specialization retains the device's reduction order and reuses Q8_1 activations. Wider MMQ and few-row MMQ retain their native kernels. Check numerical agreement before adopting it on a new device. |
| `RAPTOR_VERIFY_GRAPHS=1` | Give 8/16-position graph captures distinct keys. Reuse still requires valid pointers, stable properties and a graph-enabled runtime. Set `RAPTOR_LLAMA_VERBOSE=1` and `RAPTOR_VERIFY_TRACE=1` to inspect dispatch and replay. |
| `RAPTOR_LLAMA_PREFIX=1` | Reuse the exact common token prefix of the last live sequence within one executor. Validate target and draft coverage, discard unresolved predictions and evaluate the final prompt token again. A clear, interrupted request, evicted window or mismatch falls back to fresh processing. Disable for uncached measurements. No disk snapshot is written. |
| `RAPTOR_DFLASH_SHORTLIST=1` | Opt into a 128,000-row draft head view on nonempty ASCII text with a larger vocabulary and a direct token map. Non-ASCII prompts, incompatible heads and out-of-range anchors use full projection. The target always checks the complete vocabulary. Token ordering varies by checkpoint, so measure acceptance as well as draft latency. |

Set controls before loading a model. Check one change at a time. The dense verifier controls leave the Vulkan Qwen4 native MTP path unchanged.

### Check each vendor independently

Run the synthetic acceptance and rejection test with NumPy and the pinned checkout's Python GGUF dependencies. It creates small deterministic fixtures in a temporary directory and needs no trained weights. Run the command matching the local hardware.

```powershell
$env:PYTHONPATH = "$source/gguf-py"
$vendor = "hip" # or cuda
$library = "target/release/backends/llama-$vendor/raptor_llama.dll"
python scripts/test_llama_backend.py target/release/raptor-cli.exe "llama-$vendor" --large-vocab --require-device-greedy
python scripts/test_llama_pair.py $library $vendor --server target/release/raptor-server.exe --gpu 0
python scripts/test_verify_mlp.py $library $vendor
```

On Windows HIP add `--check-hip-placement` to the first test to verify the default limit, a 128 MiB override and the disabled control. This checks dispatch. For residency, compare dedicated and shared GPU memory during decoding and measure draft time per round. Use `RAPTOR_LLAMA_VERBOSE=1` to see the limit in the load log.

Use `--large-vocab` with the synthetic test to cover 202,048 logits per row, the forced-draft control, automatic backoff and partial rejection with repetition penalties. This fixture tests correctness and host costs. It cannot predict trained-model throughput. The paired test's optional `--server` check uses an isolated model catalog and loopback port. Select the matching GPU to check automatic pairing, two warm turns and unload. Omit that option for a bridge-only check.

### Compare plain decoding and DFlash2 on the same GPU backend

For an authorized target and draft pair, use `--isolate-dflash` to lock both arms to the same release executable and vendor runtime. Set `$gpu`, `$driver`, `$history` and `$report` for the test machine. Use `llama-cuda` on NVIDIA. The benchmark records uncached measurements, verifies proposals, and checks output agreement. It uses a fresh process per request. Warm server timings from the PowerShell prototype are separate.

```powershell
python scripts/gpu_bench.py --cli target/release/raptor-cli.exe --model $target --gpu $gpu --driver $driver --candidate-backend llama-hip --candidate-dflash $draft --isolate-dflash --ctx 16384 --tokens 96 --workloads audit code --idle-timeout 300 --history $history --out $report
```

For paired runs, select `--candidate-backend llama-hip` or `--candidate-backend llama-cuda` with `--candidate-cli`. Use `--plain` on both arms to compare target execution or `--candidate-dflash` for candidate-only drafting where authorized. The benchmark records the loaded backend and library hashes, and rejects an unexpected runtime. Check the [experiment log](DECODE-EXPERIMENTS.md) for the validation scope.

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

Use matching backend DLLs, the same validated target and companion, and a new report location for each comparison. Both arms must attach the draft and verify proposals. The script records the two Blood DLL hashes alongside the executable and vendor library hashes. Use ordinary Vulkan with native MTP for Qwen. Run the two commands in separate isolated model libraries.

```powershell
python scripts/gpu_bench.py --cli $baseline --candidate-cli $candidate --model $target --candidate-backend llama-hip --paired-dflash --candidate-dflash $draft --gpu $gpu --driver $driver --ctx 16384 --tokens 96 --workloads audit code --measure --require-double --idle-timeout 600 --history $history --out $museReport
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
