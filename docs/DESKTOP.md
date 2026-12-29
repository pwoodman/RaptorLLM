# Native desktop standard

The default application is **RaptorLLM**. Its Rust UI lives in `crates/ocak-cli/src/desktop`. eframe draws native windows using OpenGL on Windows 11 and on Linux through Wayland or X11. The UI uses a Tokio runtime and in-process Axum services. It streams replies directly from the engine. The native application has no dependency on JavaScript, a WebView, or an HTTP listener. A separate `raptor-server` provides the optional [API](SERVER.md). Terminal chat starts a private copy when necessary.

## Install and update

Check the SHA-256 digest in the matching platform checksums file. These builds are unsigned. The Windows setup program installs into the current user's LocalAppData Programs folder and adds Start menu shortcuts. Close all three programs before using **Update RaptorLLM**. The updater requests the latest stable release for the same CPU architecture and checks its published digest before launching the installer. For the first upgrade from the browser edition, run the native setup program directly. The older PowerShell updater expects the retired web bundle. A portable installation can also be updated by extracting a matching ZIP into a fresh folder. Keep your old copy until you have verified the new one.

On Linux, install the Debian package with apt or the Arch package with pacman as described in the [README](../README.md). Both packages install the three executables under `/usr/bin`, a launcher under `/usr/share/applications`, and an icon in the hicolor theme. Install a Vulkan driver for your graphics device, an OpenGL driver and the desktop portal backend for your environment. Use the same package manager for upgrades.

## Files and compatibility

- The default model directory is `~/models`. Override it with `--models-dir` or `OCAK_MODELS_DIR`. The base directory holds the preset, saved settings, additional library folders and per-model overrides. Windows uses the user profile when HOME is unset.
- The desktop saves conversations in `.ocak-chats` under the base folder after a completed turn. The engine retains 200 live conversations and uses revisions to prevent stale writes. Files attached to messages use `.ocak-attachments` with a 4 GiB cache. Deleting a conversation leaves a deletion marker. Cached files can remain until eviction. Treat both directories as private.
- Local browser storage is separate. Keep older browser profiles if they contain bookmarks, prompts or conversations you still need. The native interface has no browser guest page, microphone capture, or automatic import of browser data. It accepts files through a native file picker. File support depends on the model and any required projector.
- Windows on Snapdragon uses ARM64 binaries. Vulkan driver capabilities determine which models run. No NPU backend is included. The Linux packages target x86-64. The release workflow builds on Ubuntu 22.04.
- The optional launcher scripts for Windows set `OCAK_KV_QUANT` before starting the same desktop executable. They are shortcuts for alternative cache configurations. See [KV comparison](KV-COMPARISON.md).

## Managing model memory

**My models** lists DFlash drafters, MTP heads and projectors under the model they accompany. Keep matching files beside the model. Built-in MTP needs no additional download. A file listed on disk is not necessarily active: the engine checks compatibility when loading. Unmatched files are still available for inspection and deletion. In Model Hub, tick optional components to include them in the same download.

When switching to a model that is not loaded, choose **Keep current** to cancel without sending your draft, or **Unload & switch** to replace the loaded model. **Run side by side** is offered only when the selected discrete Vulkan GPU reports enough free VRAM for the estimated weights, components, context caches and working space. The desktop rechecks before loading. Both models stay in memory, but the engine processes replies one model at a time.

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

Use a current Rust toolchain, a native linker and a Vulkan shader compiler on PATH. On Windows, install Visual Studio C++ Build Tools with the matching architecture. On Ubuntu install build-essential and libvulkan-dev. For Ubuntu 22.04 use the pinned glslangValidator setup in the [package workflow](../.github/workflows/packages.yml). On Arch install base-devel, shaderc and vulkan-headers. Only the development and smoke test scripts need Python 3.

### Fast desktop iteration

From the repository root, use `cargo ui-build` to build only the native desktop executable and `cargo ui-test` to run its unit tests. Append a test filter, for example `cargo ui-test chat::tests`, to run just the chat tests. Both commands use the same incremental `ui` profile, so the first build compiles dependencies and shaders but later UI edits reuse them. The executable is `target/ui/RaptorLLM.exe` on Windows or `target/ui/RaptorLLM` on Linux.

This profile skips optimization and debug symbols. Use the release build for model checks, performance measurements and packaging.

### Release build

Run at the repository root with the host toolchain matching the intended package.

```text
cargo fmt --all -- --check
cargo test --locked -p ocak-cli --bin RaptorLLM
cargo test --locked -p ocak-server --test model_folders --test sharing -- --test-threads=1
cargo build --locked --release -p ocak-cli -p raptor-package
cargo run --locked --release -p raptor-package --bin raptor-notices -- target/THIRD-PARTY-LICENSES.txt
```

Choose the matching command below. The packaging tool verifies the CPU type of each input executable. It writes a versioned setup and ZIP on Windows or both distribution packages on Linux. For cross-builds supply the target triple as the last argument to the notice tool and pass the target-specific release directory to the host packager.

```text
target/release/raptor-package.exe x64 target/release target/THIRD-PARTY-LICENSES.txt target/windows-release
target/release/raptor-package.exe arm64 target/release target/THIRD-PARTY-LICENSES.txt target/windows-release
target/release/raptor-package linux target/release target/THIRD-PARTY-LICENSES.txt target/packages
```

## Verification

Run `python ci/smoke_windows.py` in an interactive Windows session after packaging. It checks the ZIP, the installed copy, CLI hardware output, native startup, API health, chat retention, rollback and the absence of HTML routes. Hosted Windows CI skips only window creation when OpenGL is unavailable. Linux CI opens each extracted application in Xvfb. Also verify actual desktop launch, the file picker, generation, cancellation and unload on target hardware. A cross-build cannot establish hardware support.

For real inference checks use only the weights, file sizes and isolation rules in [AGENTS.md](../AGENTS.md). In a disposable folder with a single approved model, run `RaptorLLM --models-dir PATH --smoke-model EXACT_CATALOG_ID --smoke-report REPORT_PATH`. The window requests a short answer, records the backend and response, unloads and exits. Check the report for an empty error, a nonempty answer and successful unload. Test the same file through the packaged CLI. Do not benchmark while another GPU workload is active.
