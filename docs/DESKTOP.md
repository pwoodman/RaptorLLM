# Native desktop standard

The default application is **RaptorLLM**. The [Blood desktop](BLOOD.md#desktop-and-distribution) controls frame transitions and layout through the [native renderer](../crates/raptor-app/src/desktop/interface.rs). eframe draws native windows using OpenGL on Windows 11 and on Linux through Wayland or X11. The UI uses a Tokio runtime and in-process Axum services. It streams replies directly from the engine. The native application has no dependency on JavaScript, a WebView, or an HTTP listener. A separate `raptor-server` provides the optional [API](SERVER.md). Terminal chat starts a private copy when necessary.

**Stop** requests cooperative cancellation and keeps the response consumer open until the request ends,
so received partial text can be saved. Work already submitted to a device must finish before its resources
are reused. Some preparation and backend operations remain uninterruptible. For bridged or fleet chat,
Stop closes the local forwarding path; it cannot guarantee the upstream provider stops computing.
Stop latency and interrupted chat persistence have not yet been verified on the desktop.

## Install and update

Check the SHA-256 digest in the matching platform checksums file. These builds are unsigned. The Windows setup program installs into the current user's LocalAppData Programs folder and adds Start menu shortcuts. Close all three programs before using **Update RaptorLLM**. The updater requests the latest stable release for the same CPU architecture and checks its published digest before launching the installer. For the first upgrade from the browser edition, run the native setup program directly. The older PowerShell updater expects the retired web bundle. A portable installation can also be updated by extracting a matching ZIP into a fresh folder. Keep your old copy until you have verified the new one.

On Linux, install the Debian package with apt or the Arch package with pacman as described in the [README](../README.md). Both packages install the three executables under `/usr/bin`, a launcher under `/usr/share/applications`, and an icon in the hicolor theme. Install a Vulkan driver for your graphics device, an OpenGL driver and the desktop portal backend for your environment. Use the same package manager for upgrades.

Chat uses native, selectable Markdown text. Fenced blocks have a language label, copy button and basic coloring for Rust, Python, JavaScript and JSON. The Blood build also highlights Blood source. Links show their destination and can be copied, but are never opened automatically. This is a lightweight subset, not a full Markdown or HTML renderer. Its rendering and controls still need runtime verification.

The guided setup ranks local fit-checked starter picks for the selected task, then opens file review before download. Message actions ask whether to create a branch or change the current chat. Editing an attachment-bearing message or retrying one is unavailable rather than silently dropping its files. While a reply runs, **Queue text** holds later text prompts for the same chat and model in memory; attachments and the queue itself are not persisted. Ctrl+P opens the command and shortcut list, including model selection and explicit local Markdown export. Export refuses to replace existing files, includes system instructions and reasoning, and omits attachment data; treat the resulting file as private. Timed notifications distinguish success, warning and error, while persistent errors remain visible. These interactions still need runtime verification.

## Files and compatibility

- The default model directory is `~/models`. Override it with `--models-dir` or `RAPTOR_MODELS_DIR`. The base directory holds the preset, saved settings, additional library folders and per-model overrides. Windows uses the user profile when HOME is unset.
- The desktop saves conversations in `.raptor-chats` under the base folder after a completed turn. Saved chats are not automatically deleted; the history view loads up to 200 at a time, with **Load older chats** for further pages. Revisions prevent stale writes. Files attached to messages use `.raptor-attachments` with a 4 GiB limit. When the store is full, new attachments are rejected rather than evicting existing files. Deleting a conversation leaves a deletion marker; its attachments can remain stored. Treat both directories as private.
- Workflows stores definitions and separately attributed prompts and results in `workflows.json` under the per-user state directory. Treat it as private conversation content. Export is explicit and refuses to replace an existing file. Runs use isolated conversations and the normal model-switch and chat flow. Integration and runtime behavior have not yet been verified.
- Desktop window size, page, sidebar, zoom, high-contrast theme choice, comparison pins, per-model sampling and named presets are stored in `preferences.json` under the state directory. Window position is not restored because the saved monitor may no longer be available. Presets include system instructions; treat this file as private. A damaged or unsupported preferences file is left unchanged and disables saving for the session.
- Unsent text and system instructions are stored separately under `.raptor-desktop-drafts` in the model profile folder. Changes are saved after a short pause and on normal exit. A sudden exit can lose edits since the last save. Reopen a draft from Recent chats. Attachments are not saved with drafts and must be selected again after restart. The draft file contains plaintext, so keep it private and do not enter secrets in drafts.
- RaptorLLM reads only the current profile names. To recover an older library, close the desktop and server, back up the entire model folder, and copy the old chats directory, attachments directory and download journal to `.raptor-chats`, `.raptor-attachments` and `.raptor-downloads.json` in the base model folder. Copy only to missing destinations. Keep both copies separate if a destination exists. Reopen the same library and check your chats and attachments before retiring any backup.
- Regenerable HIP kernel and Vulkan pipeline caches are not imported. Their old files remain on disk, and the engine can recreate caches under the current names. No chat, attachment, model, setting or download data is treated as a regenerable cache.
- Local browser storage is separate. Keep older browser profiles if they contain bookmarks, prompts or conversations you still need. The native interface has no browser guest page, microphone capture, or automatic import of browser data. Attach files with the picker, by dropping local files, or with **Paste image**. Pasted images use private temporary files until the app closes; an abrupt exit can leave a file in the OS temporary directory. A project folder lists its top-level files for explicit selection; subfolders are not included. Up to eight files totaling 32 MiB can be selected. Recent non-temporary paths are saved in desktop preferences; temporary files are excluded. Binary preflight rejects unrecognized files, but document extraction and model compatibility are checked later.
- Windows and Linux packages require an x86-64 processor. The release workflow builds on Ubuntu 22.04.
- The optional launcher scripts for Windows set `RAPTOR_KV_QUANT` before starting the same desktop executable. They are shortcuts for alternative cache configurations. See [KV comparison](KV-COMPARISON.md).

## Performance and local diagnostics

Performance displays available device readings, allocation and load measurements, and paged request history. Charts sample status rather than reconstructing historical device measurements. While generation holds the engine, cache and placement can be the last idle snapshot. Missing counters are not zero. Process-wide server counters include failed attempts and do not cover every CLI or bridge request.

Device identity and sensor availability depend on the selected backend and platform. AMD Linux
telemetry is matched to a Vulkan device by its full PCI address when available; missing identity
or sensors do not establish zero usage. A Vulkan heap-based placement estimate is not live free
VRAM. The current matching and desktop reporting changes await runtime verification.

About uses the executor's backend name for its summary, without exposing the device descriptor.
CPU-only Xing reports CPU; a Xing Vulkan context is described as “Hybrid (GPU use unverified).”
This label describes the configured execution path, not proof that GPU work was dispatched or
that CPU fallback did not occur.

The engine pager occupancy excludes executor-owned contiguous KV buffers. The queue count covers only the native batch queue. Throughput charts repeat the last completed request rather than showing live decode. Load-profile bars compare per-layer durations, not a reconstructed timeline; process-wide page faults include soft faults. The retained-history cache ratio and latency histogram exclude records without the needed measurements.

The load profile shows per-layer expert-cache counters when the executor supplies them. These counters come from the idle snapshot at profile fetch and can become stale. Layer rows also show whether the loader flagged CPU fallback; “not flagged” does not prove CPU work was absent. Per-layer load measurements are available only for instrumented executors. Vulkan upload copy and wait totals describe loader-thread work, not GPU DMA durations. The current data has no event offsets, so it cannot show an upload waterfall.

The displayed or exported load profile must match the active load ID in the latest status. When there is no active load or the IDs differ, Performance hides the saved profile and its export fields until a matching status or profile arrives. Status itself can lag a model change until the next poll.

**Export private diagnostics** writes a new local JSON file with selected numeric GPU, allocation, load and recent request measurements and the engine version. It does not include model names, paths, prompts, replies or error text, and it never uploads the file. The export refuses to overwrite an existing file. The feature and its tests are awaiting runtime verification.

History filters and JSON/CSV exports apply to loaded records only. History exports include model names and request metadata, but not prompts or replies; choose a new filename because exports do not overwrite files. Date bounds use Unix milliseconds. Saved comparison pins use desktop preferences.

The fixed-prompt benchmark is explicitly started in Performance and uses the ordinary model-switch flow, fixed greedy sampling and a 96-token limit. It requires the exact request trace ID; a missing ID fails the result rather than guessing. Named baselines are stored locally in `benchmark-baselines.json` in the state directory. Existing names and damaged files are not overwritten. Request-time placement and cached SHA-256 digests for all model shards are shown when available; missing, estimated or different metadata hides changes. Matching metadata does not establish output parity or controlled hardware conditions. This feature and its tests await runtime verification.

## Managing model memory

**My models** lists DFlash drafters, MTP heads and projectors under the model they accompany. Keep matching files beside the model. Built-in MTP needs no additional download. A file listed on disk is not necessarily active: the engine checks compatibility when loading. Unmatched files are still available for inspection and deletion. In Model Hub, tick optional components to include them in the same download.

Filter the local library by name or path, quantization and architecture, and sort by name, size or last retained request. Last-request ordering uses only the request history loaded in the desktop and includes failed requests. The displayed indexed size includes components. Matching starter files show a setup fit estimate, not a guarantee; other files show fit unknown. The download view shows free space when available; the server checks queued transfers and a reserve before starting or resuming a job. Opt in on a download to load and open chat after verification; the choice lasts only for that session and requires one unambiguous indexed text model.

When switching to a model that is not loaded, choose **Keep current** to cancel without sending your draft, or **Unload & switch** to replace the loaded model. **Run side by side** is offered only when the selected discrete Vulkan GPU reports enough free VRAM for the estimated weights, components, context caches and working space. The desktop rechecks before loading. Both models stay in memory, but the engine processes replies one model at a time.

When GPU capacity is unknown, the server requires an explicit unload before admitting a distinct
top-level GPU candidate alongside another loading or resident GPU candidate. CPU-only models are
excluded; HIP capacity is unknown when the server cannot identify its device. The guard permits
one GPU candidate but does not establish that its projector or other auxiliary components fit in
memory, and does not prohibit ordinary same-model multimodal use. The desktop's existing
side-by-side policy above remains separate and can be more restrictive. The admission changes
await runtime verification.

Under **Settings → Runtime**, choose an idle timeout and select **Apply settings**. Each model unloads independently after 15 minutes by default. Choose **Never** to disable the timer, or enter a custom time up to 24 hours. Unloading releases memory without deleting models or conversations.

## Share the inference API

Sharing starts **off** each time. Open **Settings → Inference API** and choose:

- **This PC** for local apps. The default base URL is `http://127.0.0.1:8091/v1`.
- **Local network** for trusted networks only. This listens on all IPv4 interfaces. Choose the URL for your network adapter, not loopback. Your firewall may need to allow that port on private networks. HTTP does not protect keys or prompts.
- **Public HTTPS** to use the embedded SSH client and [localhost.run](https://localhost.run/docs/faq) without installing software or signing up. Select **Start public tunnel**. No local port is opened. The provider terminates HTTPS and can read requests, credentials and responses. Use only the HTTPS URL, never HTTP, and avoid private data. Use a separate key for each guest and revoke it afterwards.

For local access select **Start API**. Copy the base URL into an OpenAI-compatible client. Use **Copy key** for the generated default or enter a user name and select **Create key**. Leave the custom key blank for a random one. Send the key separately from the URL. Treat the clipboard and clipboard history as sensitive. All keys can use the same [inference routes](SERVER.md#guest-access) and compute resources, not administration or chat history. **Rotate** replaces one key and **Revoke** removes a named key for subsequent requests. Neither interrupts work already accepted.

**Stop sharing** or close the app to end access. The free tunnel needs outbound TCP port 22. It shares bandwidth, has no uptime guarantee and may disconnect or change domains. Check the displayed URL before reuse. Start again after a disconnect. This is not a production gateway with quotas. The first connection trusts and saves the SSH host key in `localhost.run.hostkey`. A mismatch blocks reconnection. Verify a legitimate change with the provider before removing that file.

Keys persist in `api-keys.json` in the per-user state directory (`%LOCALAPPDATA%\RaptorLLM` or `$XDG_STATE_HOME/RaptorLLM`, normally `~/.local/state/RaptorLLM` on Linux; absolute `RAPTORLLM_STATE_DIR` overrides it). This file contains plaintext secrets for copying. Keep the directory private. Only one desktop instance can manage the file at once. Desktop keys are independent of the headless server.

## Build and package

On native Windows x64 use the [Blood build and packaging instructions](BLOOD.md#build-on-windows-x64) for the Blood desktop, CLI, API, setup and updater. The following commands describe the Rust fallback and cross-builds.

Use a current Rust toolchain, a native linker and a Vulkan shader compiler on PATH. On Windows, install Visual Studio C++ Build Tools with the matching architecture. On Ubuntu install build-essential and libvulkan-dev. For Ubuntu 22.04 use the pinned glslangValidator setup in the [package workflow](../.github/workflows/packages.yml). On Arch install base-devel, shaderc and vulkan-headers. Only the development and smoke test scripts need Python 3.

### Fast desktop iteration

From the repository root, use `cargo ui-build` to build only the native desktop executable and `cargo ui-test` to run its unit tests. Append a test filter, for example `cargo ui-test chat::tests`, to run just the chat tests. Both commands use the same incremental `ui` profile, so the first build compiles dependencies and shaders but later UI edits reuse them. The executable is `target/ui/RaptorLLM.exe` on Windows or `target/ui/RaptorLLM` on Linux.

This profile skips optimization and debug symbols. Use the release build for model checks, performance measurements and packaging.

### CI builds

CI runs the native test suite and release packaging in separate matrix jobs for Windows x64 and Linux x86-64. The release workflow waits for all of them before publishing. Each job restores a platform- and task-specific Rust dependency cache; successful runs on `main` save it for later main, pull request and tag runs. GitHub's cache eviction and branch-scope rules can still produce cold builds.

CI disables dev and test debug information, and uses lld for Linux test and check jobs. Windows release builds explicitly target the native MSVC architecture and request static C runtime linkage. The AMD telemetry allocator uses the runtime selected by the build rather than requesting the dynamic runtime separately. Package checks reject direct or delayed Visual C++ runtime DLL imports; clean package verification on both Windows architectures remains required. Release builds keep the workspace's release optimization, thin LTO, codegen units and native linker. The CI test wrapper uses a temporary model-free home and clears model overrides. Nextest groups the tests that use the in-process GPU mutex, while retaining parallel CPU tests and serialized integration tests. Workspace doctests run separately with `cargo test --doc`.

### Release build

Run at the repository root with the host toolchain matching the intended package.

```text
cargo fmt --all -- --check
cargo test --locked -p raptor-app --bin RaptorLLM
cargo test --locked -p raptor-server --test model_folders --test sharing -- --test-threads=1
```

On Linux, build and package with:

```text
cargo build --locked --release -p raptor-app -p raptor-package
cargo run --locked --release -p raptor-package --bin raptor-notices -- target/THIRD-PARTY-LICENSES.txt
target/release/raptor-package linux target/release target/THIRD-PARTY-LICENSES.txt target/packages
```

On Windows, use a native x64 PowerShell session. Explicitly setting the target keeps the static C runtime flag off host build scripts and procedural macros. Run the notices generator and packager built for the same host and checkout:

```powershell
$architecture = "x64"
$triple = "x86_64-pc-windows-msvc"
$oldFlags = $env:RUSTFLAGS
$oldEncodedFlags = $env:CARGO_ENCODED_RUSTFLAGS
try {
    Remove-Item Env:CARGO_ENCODED_RUSTFLAGS -ErrorAction SilentlyContinue
    $env:RUSTFLAGS = "-C target-feature=+crt-static"
    cargo build --locked --release --target $triple -p raptor-app -p raptor-package
    if ($LASTEXITCODE) { throw "Release build failed" }
} finally {
    $env:RUSTFLAGS = $oldFlags
    $env:CARGO_ENCODED_RUSTFLAGS = $oldEncodedFlags
}
$env:RAPTOR_WINDOWS_BUILD_DIR = "target/$triple/release"
$env:RAPTOR_WINDOWS_ARCH = $architecture
& "$env:RAPTOR_WINDOWS_BUILD_DIR/raptor-notices.exe" target/THIRD-PARTY-LICENSES.txt $triple
if ($LASTEXITCODE) { throw "Notice generation failed" }
& "$env:RAPTOR_WINDOWS_BUILD_DIR/raptor-package.exe" $architecture $env:RAPTOR_WINDOWS_BUILD_DIR target/THIRD-PARTY-LICENSES.txt target/windows-release
if ($LASTEXITCODE) { throw "Packaging failed" }
```

The packager checks executable architecture and writes a versioned setup and ZIP on Windows or both distribution packages on Linux. For cross-builds, run host-built packaging tools with the target triple for notices and the target-specific release directory. Windows release executables include the static MSVC runtime; rebuild and redistribute them when that runtime needs a security update.

## Verification

Run `python ci/smoke_windows.py` in an interactive Windows session after packaging, retaining the two `RAPTOR_WINDOWS_*` settings above. It checks the architecture and direct and delayed Visual C++ runtime DLL imports of the standalone installer and packaged executables, then checks the ZIP, the installed copy, CLI hardware output, native startup, API health, chat retention, rollback and the absence of HTML routes. Hosted Windows CI skips only window creation when OpenGL is unavailable. Also check both architectures on clean Windows installations without the Visual C++ Redistributable; a PE import check does not prove all runtime dependencies are present. Linux CI opens each extracted application in Xvfb. Also verify actual desktop launch, the file picker, generation, cancellation and unload on target hardware. A cross-build cannot establish hardware support.

### Windows Radeon package acceptance

Run the packaged inference checks in an interactive Windows session on the intended GPU. Use the exact model files and isolation rules in [AGENTS.md](../AGENTS.md). Point at the extracted portable package containing `version.txt` and the three executables. Supply the exact Vulkan GPU name from `raptor-cli hw`. The optional model directory overrides point at existing files. Temporary hard links require the staging directory to share the model volume.

```powershell
python -B scripts/validate_windows.py --folder $portable --gpu "AMD Radeon RX 9060 XT" `
  --out $evidence --muse-dir $museDirectory --qwen-dir $qwenDirectory --staging-dir $scratch `
  --opencode $installedOpenCode --max-ctx 16384 --contexts 4096 16384 --clients 1 2 4 --switch
```

The runner checks the Muse and Qwen baseline models serially through CLI, the native window, the headless API and the actual OpenCode client. OpenCode has a disposable profile and fixture directory with permission to read `fixture.txt`. The test verifies a completed Read call and the subsequent answer. Direct API tests separately check strict JSON schema, streamed tool arguments and a tool-result round trip. Run against an idle GPU.

To check the approved Muse Ora variant by itself, pass `--models Ora --ora-dir $oraDirectory` and omit `--switch`. The runner expects the exact approved file in that directory and stages it in a disposable library. The baseline comparison and switch workloads use the original Muse and Qwen models.

Add `--coding-edits` to time a real OpenCode Read and file edit in a disposable project. The fixture permits writes only to the one test file. The runner requires byte-exact changes before executing the fixture with known arguments and records client wall time and reported output tokens per millisecond.

The native window report times the first frame that acknowledges Stop, the return of the interrupted prefill call after submitted GPU work drains, and the point when the same chat can resubmit its restored prompt. The prefill boundary includes any executor cleanup before returning. The report also verifies no cached prompt tokens on retry, partial text retention on Stop during decode, and unload.

Add `--soak-hours 4` to extend the short Muse → Qwen → Muse switch test into a Windows soak. The same server process cycles through protected long retrieval, streaming disconnect and a follow-up, then unloads. The runner records private bytes and per-process dedicated and shared GPU memory against the short switch baseline. Set `--post-unload-budget-mib` to change the allowed growth per counter from its default 512 MiB. Keep the JSONL, command output and reports outside Git.
