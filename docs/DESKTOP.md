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
