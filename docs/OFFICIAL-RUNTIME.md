# Official llama.cpp on Windows and GNU/Linux x86-64

The desktop, CLI and API can run local text generation in process through the official CPU and Vulkan libraries from [ggml-org build b13865](https://github.com/ggml-org/llama.cpp/releases/tag/b13865). This is the [binary build](https://github.com/ggml-org/llama.cpp/releases/download/v1.3.0/nightly-tag.txt) selected by [stable release v1.3.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0) on 31 December 2026. The [C adapter](../crates/raptor-engine/stock/adapter.c) uses the [public headers at that build's revision](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/include/llama.h).

The CPU module requires AVX2, FMA and F16C. On Windows use the x64 Visual C++ runtime. The pinned Linux binaries require glibc 2.34 or newer, libgcc, libgomp and libstdc++ with GLIBCXX_3.4.30 or newer. Vulkan execution also requires a Vulkan loader, a working driver and a unique matching device name. Keep the libraries together in a trusted directory. Changing them can crash the application or execute arbitrary code.

## Using the portable preview

Extract the entire preview ZIP before running **Start with llama.cpp.cmd**. It sets `RAPTOR_STOCK_DIR` for the launched desktop process. Close any running desktop instance before switching. Opening `RaptorLLM.exe` directly uses the regular engine when the variable is unset.

From PowerShell in the extracted folder, these commands select the same runtime for the current session.

```powershell
$env:RAPTOR_STOCK_DIR = (Resolve-Path .\runtime).Path
.\raptor-cli.exe hw
.\raptor-cli.exe run --backend vk --model $model --max-ctx 16384 --prompt "Hello"
```

Set `$model` to a local GGUF path first. For a split model, use its first shard and keep the other shards beside it. The same environment setting applies to `raptor-server.exe`. Check the loaded backend for `vulkan (llama.cpp b13865,` and the intended GPU name. Hardware discovery alone cannot confirm the executor. Remove the variable with `Remove-Item Env:RAPTOR_STOCK_DIR` and restart to restore the native defaults. No settings, weights or conversations need to move.

For CPU execution use `--backend cpu` with the same runtime directory and check for `cpu (llama.cpp b13865, AVX2)`. The current adapter registers the CPU module independently of Vulkan. The original preview adapter initializes Vulkan even if the caller requests CPU execution, then rejects that request. It lacks the abort and multi-row verification extensions. Rebuild the whole runtime before switching to CPU.

## Preparing the runtime from source

Build Raptor with the [Blood instructions](BLOOD.md). Use Python 3 and MinGW-w64 x64 GCC to prepare a new runtime directory.

```powershell
python scripts/official_runtime.py
$env:RAPTOR_STOCK_DIR = (Resolve-Path target/llama-b13865).Path
.\target\release\RaptorLLM.exe
```

[Setup](../scripts/official_runtime.py) checks the SHA-256 of the official archive, headers and license on download and on reuse. It extracts the required libraries and bundled notices, adds the llama.cpp license and compiles the adapter. No models are downloaded. Use `--offline` to require an existing verified cache under `target/stock-b13865` or `--cache` to name a separate location. Use `--output` to choose an unused directory. Update the headers and libraries together. The adapter version check alone cannot verify library identity at launch.

### Ubuntu and Arch Linux

Run these commands on an x86-64 GNU/Linux host with Python 3, GCC and the [Blood build prerequisites](BLOOD.md). The installer selects regular files from the verified upstream Ubuntu archive and stores their contents under the exact shared library names used by the loader. The adapter looks for dependencies using `$ORIGIN`. The host provides system libraries.

```sh
python3 scripts/official_runtime.py
export RAPTOR_STOCK_DIR="$(realpath target/llama-b13865)"
python3 scripts/official_runtime.py --verify "$RAPTOR_STOCK_DIR"
cargo build --locked --release -p raptor-app --features blood
target/release/raptor-cli run --backend cpu --model "$model" --max-ctx 16384 --prompt Hello
```

To cross-build the Linux application and separate runtime from Windows, install the Rust `x86_64-unknown-linux-gnu` target. Put Blood 0.0.27, Clang 22, llvm-ar, Zig 0.15.2 and cargo-zigbuild 0.25.0 on PATH. Set `BLOOD_LLVM_BIN` to the directory containing llvm-ar and `BLOOD_CC` to Clang. Use the [pinned shader compiler](../ci/setup_glslang.ps1). Build the packager on the host separately.

```powershell
$env:CARGO_TARGET_DIR = Join-Path $PWD 'target/linux-build'
cargo zigbuild --locked --release -p raptor-app --features blood --target x86_64-unknown-linux-gnu.2.34
python scripts/official_runtime.py --linux-zig (Get-Command zig).Source --output target/linux-runtime
python scripts/official_runtime.py --verify target/linux-runtime
```

The target output directory is `target/linux-build/x86_64-unknown-linux-gnu/release`. Blood emits an ELF static library with a generic CPU target. Installation, native window, driver and model checks still need Linux hosts.

## Building the portable preview

After the Blood build and runtime preparation, use the same Rust dependency notices and Blood distribution as for the [standard Windows package](DESKTOP.md). Set `RAPTOR_BLOOD_HOME` to the Blood installation containing its license files. Check both the input folder and the extracted runtime with GNU binutils on PATH. Stop if either check fails.

```powershell
$env:RAPTOR_STOCK_DIR = (Resolve-Path target/llama-b13865).Path
python scripts/official_runtime.py --verify $env:RAPTOR_STOCK_DIR
if ($LASTEXITCODE) { throw 'Runtime check failed' }
.\target\release\raptor-notices.exe target/preview-notices.txt
.\target\release\raptor-package.exe x64-official target/release target/preview-notices.txt target/preview
Expand-Archive target/preview/*-official-vulkan-x64.zip target/official-portable
python scripts/official_runtime.py --verify target/official-portable/runtime
if ($LASTEXITCODE) { throw 'Extracted runtime check failed' }
```

The [Blood package plan](../crates/raptor-package/blood/package_plan.blood) lists the runtime files, notices and launcher explicitly. The preview produces a portable ZIP and checksum. The standard `x64` target continues to produce the installer and a portable ZIP without external runtime libraries.

The offline verifier compares the upstream libraries and license files to pinned SHA-256 digests. It rejects unexpected files, checks the adapter machine type, expected library names and all 15 exports, and excludes the original preview adapter. It uses `objdump` for Windows and `readelf` for Linux. The adapter is locally compiled. Its export names alone cannot establish source identity or validate function signatures. Build from trusted source and run the native checks below. The app performs no package integrity check at startup. Use a fresh process and avoid library path overrides that could select another build.

## Execution and limits

- Raptor still reads GGUF metadata, tokenizes the prompt, applies chat templates, schedules requests and samples target logits. Its architecture checks still apply. llama.cpp owns the model graph, execution, KV storage and the optional Qwen4 prediction context. The app surfaces a load error if the requested runtime is unavailable.
- In a Blood build [placement](../crates/raptor-engine/blood/memory.blood) accounts for the mapped Qwen4 embedding table separately. Only routed expert weights can move to CPU execution. For split models, reserve up to one quarter of the remaining weight budget, capped at 3 GiB, for desktop contention. Keep fully fitting models on the GPU. Placement counters are estimates.
- The [F16 budget](../crates/raptor-engine/blood/stock_cache.blood) uses the public per-layer head counts and key/value widths for attention writers. The pinned [context implementation](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/src/llama-context.cpp) rounds capacity to 256 cells. The single-sequence configuration keeps full-size sliding-window caches. The [Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/src/models/qwen4exp.cpp) also keeps raw and pooled index keys. One loaded MTP context adds one attention layer with its index. The separate 1,536 MiB reserve covers compute and recurrent state. Other custom graph layouts retain their existing estimates.
- Each context holds one sequence. Overlapping requests queue. The executor can reuse an exact live prefix on extension and starts over for edits. CPU kernels, including host expert work, poll request cancellation and deadlines through `llama_set_abort_callback`. Vulkan kernels run to completion. The Blood prefill planner bounds fully GPU-resident submissions to 64 tokens and mixed submissions use at most 256. Paged disk KV, external drafters, HIP, media and parallel slots still require the regular executors.
- Set `RAPTOR_PROMPT_LOOKUP=1` to opt in to target verification on full-context decoder graphs. The adapter excludes recurrent, hybrid, sliding-window and MTP graphs. Compatible Windows Vulkan targets may also use Drive. The engine requests every target logit row, samples with its usual policy and removes rejected positions from the same upstream KV sequence. A failed rollback clears the sequence and fails the request.
- Qwen4 uses its own prediction head for one proposal at a time. The target verifies both rows and can restore its recurrent state after a rejection. Set `RAPTOR_DISABLE_MTP=1` for a diagnostic run without the head. Model files and their quantization stay unchanged.

### Native boundary

The shipped adapter isolates llama.cpp's by-value parameter structures, opaque pointers and library ownership. Its session owns the model, target context, batch and optional prediction context. CPU-only opens use device `UINT32_MAX` and an empty offload list. Token arrays, state arrays and logits are borrowed for one synchronous call. A request's cancellation pointer stays valid until `stock_control` drains both contexts and replaces it. `stock_close` releases the sampler, batches, contexts, model and placement storage. The process retains the registered backends.

The [Rust executor](../crates/raptor-engine/src/engine/stock.rs) bridges the existing executor trait, request lifetime and platform library loaders to these functions. Replacing it requires moving those host interfaces into Blood. Blood 0.0.27 supports C calls and exports but has no first-party llama.cpp package. Replacing the C adapter would also require versioned bindings to the upstream by-value layouts. The Python setup and [ABI probe](../crates/raptor-engine/stock/probe.py) run only during development.

The [public API](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/include/llama.h) also exposes tokenization, chat formatting, pooled embeddings, sequence IDs, device-resident NextN rows and experimental MoE caches. The current integration retains Raptor prompt formatting and sampling. It has no embedding-only context, continuous batching or [multimodal bridge](https://github.com/ggml-org/llama.cpp/blob/f1abd29bce8675f9c57a8d970e8a520b37f87b2a/tools/mtmd/mtmd.h). The upstream CPU and Vulkan backends supply tensor execution, quantization kernels and routed expert computation.

## Verification

Run `python -m unittest scripts.test_official_runtime` without network access. With a populated cache, use a disposable shell and a new output folder for the native CPU checks. They create a one-layer synthetic GGUF and exercise cancellation, retry and verification rollback.

```powershell
python scripts/official_runtime.py --offline --output target/verified-runtime
$env:RAPTOR_TEST_OFFICIAL_DIR = (Resolve-Path target/verified-runtime).Path
python -m unittest scripts.test_official_runtime
$env:RAPTOR_STOCK_DIR = $env:RAPTOR_TEST_OFFICIAL_DIR
$env:RAPTOR_PROMPT_LOOKUP = '1'
cargo test --locked -p raptor-engine --features blood --lib engine::stock:: -- --include-ignored --test-threads=1
```

In a fresh shell, verify the desktop, CLI and API with the [approved models](../AGENTS.md) in isolated libraries.

```powershell
python scripts/validate_windows.py --folder target/official-portable --official-runtime target/official-portable/runtime --gpu "AMD Radeon RX 9060 XT" --models Muse Qwen --max-ctx 16384 --contexts 4096 --single-retrieval --clients 1 2 --out target/official-check
```

Use an unused output path and the actual device name. Supply `--muse-dir` and `--qwen-dir` for approved model directories outside the reference cache. The desktop check requires a visible Windows session. Review the runtime identity, generated text, Stop and retry results, tool calls and unload status for each model. These are functional checks. Use the separate [GPU benchmark protocol](GPU-TESTING.md) for performance claims.
