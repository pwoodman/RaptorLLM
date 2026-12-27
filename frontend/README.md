# RaptorLLM frontend

The Rust server embeds `dist/index.html` at `/`. RaptorLLM Studio is served at `/ui`. Both use the same server and its existing Host, Origin and API-key checks. The frontend uses same-origin requests. If the server requires a key, enter it in Settings. It stays in session storage for the tab.

Opening the HTML file directly or using the development server gives an offline preview. The catalog, bookmarks and layout work there. Downloads, runtime settings and inference require the connected server. The preview never tries to start a local process.

## Working with the connected app

Use My models > Add folder to include an existing model directory in the recursive scan. Rescan refreshes the list when files change. The folder browser and detailed scan results are available only through the local server.

The hub starts with a curated catalog. Each card identifies the quantization used for its size, including split files. Open a card to retrieve current files and sizes through the local server. For image input, select the matching projector as well. Searching the local catalog filters as you type. Pressing Enter searches Hugging Face through the local server. External repositories can contain models or formats that your backend cannot load.

Downloading files does not start inference. Use My models to load or unload a model. Sending a message can load the selected model automatically. Chat keeps drafts in memory. The history button saves local copies or exports Markdown. Generation preferences persist per model in the browser. Use RaptorLLM Studio for server-side history, vision input, documents, audio and model deletion.

The Hub stays open when you start a download. Follow the progress bar above the status bar or select it to open Downloads, where you can cancel or resume a transfer. You can close the browser after the transfer enters the queue. Keep the local server running. If you restart it, choose Resume in Downloads to continue from the saved partial file.

Loading shows completed layers when the engine reports them. An animated bar covers preparation, finalization, unloading and backends without layer counts. Switching models can show the previous model unloading first.

## Inspect model processing

Select **Deep Dive** in the status bar or under **Metrics & Observability**. You can bookmark `#deep-dive` and `#architectures` or return to `#metrics` with **Overview**. The server enforces the same authentication as trace history and excludes the profile from the guest listener.

Overview defaults to the last 30 days across server sessions, up to 25,000 requests. The browser remembers the time range. Open a request to inspect its saved timeline, prefill and decode timings even after the model unloads.

Native requests are matched by server session, model and load ID. The startup panel measures the engine load even if it happened before the selected request. Time to model readiness starts at request receipt, so it can include a cold load or waiting for another request. Input and decode timings come from the engine. The request timeline uses elapsed time to avoid double counting. The bridge uses session history and only shows timings supplied by the upstream server.

The standard CPU, HIP and Vulkan loaders and Qwen4 Vulkan record layer setup times. Instrumented Vulkan paths count bytes copied into device or host-visible buffers, host copy time and existing upload waits. Asynchronous copies can complete during a later layer. Process page faults include soft faults and other threads. They cannot isolate disk reads. Per-layer expert counters, when available, cover the current caches and can reset on reallocation. The architecture comparison uses illustrative examples.

## Build and test

The checked-in HTML includes scripts, styles, fonts and icons. A Rust-only build uses that file directly. After changing frontend source, rebuild it before compiling Rust. From the repository root with Node 24 or newer, npm, Rust and a current Vulkan shader compiler on PATH, run

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
npm.cmd --prefix frontend test
cargo build --release --locked -p ocak-cli
```

The RaptorLLM and raptor-cli executables are in `target/release`. On Windows the shader build accepts a recent `glslc.exe` or `glslangValidator.exe`. New versions of glslang may ship the compiler as `glslang.exe`. The local build used [glslang 16.7.0](https://github.com/KhronosGroup/glslang/releases/tag/16.7.0) with a copy named `glslangValidator.exe` in `target/glslang/bin`. Add that directory to the current session's PATH with `$env:Path = "$(Resolve-Path target/glslang/bin);$env:Path"` if needed.

Use `npm.cmd --prefix frontend run dev` for offline development. For browser QA, build the frontend and run `npm.cmd --prefix frontend run fixture`. The fixture serves the compiled page with in-memory responses on [port 4273](http://127.0.0.1:4273/) and simulates a rejected API key on [port 4274](http://127.0.0.1:4274/). It has no outbound network calls or inference code. Stop it with Ctrl+C.

Enter the fixture key `test-key` on port 4274 to test reconnecting. Send `pause` in fixture chat to test stopping a response.

Run `cargo test --locked -p ocak-server --lib folders::tests` and `cargo test --locked -p ocak-server --test model_folders` for the folder-selection tests. They operate on temporary directories and use no model weights.

The shortlist in `src/catalog.ts` records the source repository, first GGUF filename, summed shard size, repository creation date and download count. Update its picks and snapshot date together when revising the shortlist. The live Hugging Face tab works independently of the snapshot.

The [telemetry fixture](http://127.0.0.1:4275/#metrics) serves synthetic performance samples on port 4275 with the same fixture command. Use port 4273 for an empty log. Live data comes from the local Rust server. The frontend fetches traces on a change to the session or revision in the status response.

## Package on Windows

From the project root, run `python ci/third_party_licenses.py target/THIRD-PARTY-LICENSES.txt` and then `python ci/package_windows.py`. The packager checks that both HTML pages are embedded in the server and verifies the resulting ZIP before replacing the previous build. The optional local installer copies a built or extracted release without opening it.

## Attribution

Ocak is distributed under the [MIT license](../LICENSE). The UI uses Inter from Fontsource, Lucide icons and provider marks from [Lobe Icons](https://github.com/lobehub/lobe-icons). See [bundled dependency notices](dist/THIRD-PARTY.md) and [additional asset notices](ASSET-LICENSES.txt). Model weights are not included. Review the license for each model on its linked repository before downloading.
