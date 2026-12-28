# RaptorLLM Engine for Windows x64

RaptorLLM is a local app for discovering, downloading, and running GGUF models. It uses the [Ocak inference engine](https://github.com/Mechres/ocak/tree/176fa0f7a40ecdead6f1e33d6331fc3718ef5edc) under the [MIT license](LICENSE).

## Install and update

Download the **Windows setup EXE** from [GitHub Releases](https://github.com/pwoodman/RaptorLLM/releases/latest). It installs RaptorLLM Engine and Raptor Drive for the current user. The installer is unsigned. To check a download, compare its SHA-256 with the release checksums. Close the engine and CLI before running **Update RaptorLLM** from Start. The updater checks the latest stable Windows release and verifies the download against GitHub's release digest.

This release starts a new Windows engine line. Users of the older Tauri desktop app should install it separately. Old releases remain available on GitHub. Linux packaging is deferred.

## Raptor Drive

**[Browse drafters, version history and benchmarks](https://github.com/pwoodman/RaptorLLM/tree/main/drive)** · [Publish a drafter](https://github.com/pwoodman/RaptorLLM/blob/main/docs/DRAFTER-RELEASES.md)

Open **My models** and expand **Raptor Drive** on the downloaded native text model. The model card and terminal show the Drive runtime version and identify matching pack releases separately. Choose **Check GitHub**, compare the test results and select a compatible pack version. You can switch versions without updating the engine. **Build locally** fits a statistical coding drafter to your model’s tokenizer with optional examples. Automatic mode selects a dense or mixture-of-experts policy and works offline. See [Raptor Drive](docs/RAPTOR-DRIVE.md) for limitations and storage.

## Open the portable app

Extract the Windows ZIP and double-click **RaptorLLM.exe**. It starts the local server and opens [Model Hub](http://127.0.0.1:8090/). Keep the server window open while you work. Press Ctrl+C in that window to stop it.

To preview the catalog without starting the server, open **RaptorLLM.html** in the extracted folder or open [the compiled HTML](frontend/dist/index.html) in the source checkout. The preview supports searching, sorting and bookmarks. It cannot download or run models.

## Pick a model

- **Top 10**, **General**, **Coding**, **Reasoning**, and **Vision** each have ten editorial picks. The December 26, 2026 snapshot favors recent models, supported architectures, task fit and a range of hardware requirements. A model can appear in several categories.
- **Hugging Face** loads live GGUF listings. Sort by Trending, Newest, or Most downloaded. Type to filter the catalog. Press Enter to search online or paste a repository ID such as `unsloth/Qwen4-35B-A3B-GGUF`, a repository URL, or a GGUF file link on the main branch.
- Choose **Download** to review the files. The displayed size includes all shards of the indicated quantization and excludes optional projectors. Selecting a shard downloads the complete set. For gated repositories, accept the terms on Hugging Face and set `HF_TOKEN` before starting the server.
- Downloading weights does not start inference. Use **My models** to load or unload them. Sending a message in **Chat** can load the selected model. Use the history button to save a local copy before reloading the tab or starting another chat.
- [RaptorLLM Studio](http://127.0.0.1:8090/ui) provides conversation history, attachments, audio, advanced sampling and model deletion. For image input, install the matching projector alongside the model.

Third-party GGUFs may require different hardware or an unsupported architecture. Check the requirements and license on the linked model page. Download target GGUFs separately.

## Keep chat within limits

Chat keeps a model loaded for **15 minutes** after the last reply. To change this for everyone on the server, open **Settings → Runtime settings → Unload idle models after** and choose a duration, **Custom** for seconds, or **Never**. Click **Apply settings** to save it across restarts. You can still unload a model manually or switch models sooner.

In **Chat**, start with **Thinking · Low** for short answers or choose **Off** for direct responses on models that support it. **Auto** uses the model’s thinking preference. Open the sliders next to Thinking to set a reply cap, reasoning allowance, time limit, system prompt, recent-turn count, stop sequences, sampling and JSON output. Use a preset name to reuse a configuration across models. Chat remembers these settings, including the system prompt, in this browser. Guests use temporary settings.

The default reply cap is 2,048 tokens including reasoning. Auto budgets 512 reasoning tokens on supported models. Low, Medium, High and Extra high request 256, 768, 2,048 and 4,096 respectively. A numeric override replaces the automatic allowance. The server reserves space for an answer and caps output to the loaded window. Raise the total cap to use larger reasoning allowances. An unfamiliar template may ignore effort or lack a separate reasoning limit. Select Retry after adjusting a limit.

Choose **Context** in **My models** or **Chat** to see the model’s training limit, requested window, loaded window and estimated cache cost. Saving a changed size unloads the active model. The next load applies the new size for all clients. Default clears the override. Native settings live in `.raptorllm-contexts.json` under the base models folder. The engine may reduce the window to fit available memory.

Chat counts the draft with the native tokenizer after a short pause. If it won’t fit, shorten the prompt, restrict previous turns, or increase context. Restricting turns keeps the full chat visible. Native Chat and Studio check the final input again before generation. The guest view has no access to the host’s estimator or context controls.

Saved copies in Chat are browser-local and omit reasoning and system instructions. Export Markdown from the same panel. Studio’s server-side history is separate.

### Reduce KV cache memory on Vulkan

Native Vulkan paged attention defaults to **Q4**. It uses 44.4% less cache memory than Q8. AMD APUs with at most 16 GiB of RAM keep **HK8V4**, which preserves 8-bit keys for small models sensitive to key quantization. CPU, HIP, MLA caches and external model servers keep their existing defaults.

| Layout | Key / value bits | Bytes per 32 keys and 32 values, including scales | Savings vs Q8 |
| --- | --- | --- | --- |
| Q8 | 8 / 8 | 72 | 0% |
| HK8V4 | 8 / 4 | 56 | 22.2% |
| Q4 | 4 / 4 | 40 | 44.4% |
| TQ3 | 3 / 3 | 32 | 55.6% |
| TQ3V2 | 3 / 2 | 28 | 61.1% |

These savings apply to the packed attention cache. Weights, recurrent state and indexer buffers still take memory. Check **Context** for the model-specific estimate. See the [quality and speed comparison](docs/KV-COMPARISON.md) before choosing a smaller cache.

Close the server before switching layouts. Open **RaptorLLM.exe** for the default. If quality drops, try **RaptorLLM-hk8v4.cmd** or **RaptorLLM-q8.cmd** in the Windows ZIP. **RaptorLLM-tq3.cmd** and **RaptorLLM-tq3v2.cmd** offer more aggressive experimental compression.

For the CLI or server, set `$env:OCAK_KV_QUANT = 'q8'` in PowerShell before launch. `Remove-Item Env:OCAK_KV_QUANT` clears the override for future launches.

## Inspect a run

In **Request history**, select **+** beside two saved runs to compare them. Your selections stay pinned as you sort or change pages. **Compare A/B** reopens the comparison. Check the model, settings and cache use before interpreting timing differences.

Select **Metrics & Observability** or click the status bar at the bottom of any workspace tab. Each server session starts on **All saved runs**. Filter by time, source or model to compare generation speed, time to first token (TTFT), the chart and request history. The browser remembers the time range during that server session. Hardware readings always describe the current machine.

Select **Deep Dive** in the status bar or next to **Overview** to inspect the loaded model, layer placement and request timing. Select a row in **Request history** for saved timings, including older loads and previous server sessions. Live layer profiles are available only while the model is loaded.

Hover over a run or focus the chart and use the arrow keys. Context fill includes the prompt and generated tokens. Native TTFT starts when the server receives the inference request and includes model loading and queue time. A warm run reused at least one cached token. A cold run reused none. Select a trace to inspect parameters or export its benchmark as JSON or Markdown.

The desktop server and CLI share the latest 25,000 records for your OS account across builds and model folders. Direct CLI generation, benchmark and transcription runs appear under **CLI** even if the desktop was closed. Terminal chat is recorded once on the server handling the request. Records include model identifiers, request parameters, timing and token counts. Prompts, replies, uploaded files and API keys are excluded. The guest port cannot read the log.

History lives in `%LOCALAPPDATA%\RaptorLLM\traces.jsonl` on Windows and `$XDG_STATE_HOME/RaptorLLM/traces.jsonl` (default `~/.local/state/RaptorLLM/traces.jsonl`) elsewhere. Set `RAPTORLLM_STATE_DIR` to the same absolute directory for both programs to isolate a different history. On startup the server imports older `.raptorllm-traces.jsonl` files in configured model folders, skipping duplicate records and leaving the originals intact. To clear history, stop both programs and remove the journal and any legacy copies you would otherwise import.

Sensor support depends on the driver. AMD Linux systems use sysfs. On Windows the app reads the AMD driver when a single discrete Radeon adapter is available. Memory bandwidth shows memory controller activity. Vulkan buffer counts cover the main executor's device allocations, and other device usage appears separately. The dashboard labels estimates and uses a dash for missing measurements.

## Choose where downloads go

The default is the `models` folder under your home directory, normally `%USERPROFILE%\models` on Windows. You can change it in **Settings**, **Downloads**, or directly in a download confirmation.

1. Select **Change folder**.
2. Choose **Browse** or enter a full local path such as `D:\AI Models`.
3. Select **Save folder**. The **Use default** button switches back.

RaptorLLM creates a missing folder, checks write access, and remembers the selection in `.raptorllm-folders.json` under the default directory. Saved folders remain in the library. The scanner walks nested folders. It skips directory links and junctions to avoid cycles. To include a linked directory, add its target directly.

In **My models**, **Add folder** includes an existing library without changing your download destination. **Unlink** removes a library-only folder from the scan and keeps its files on disk. Choose **Rescan** after copying files into any registered folder. Open **Skipped files or folders** to inspect unreadable GGUFs, missing shards or access errors. Companion GGUFs appear separately. Open the app through RaptorLLM.exe for disk access. Existing files stay in place. Resuming a transfer uses its original destination. Folder changes are available on local-only servers.

## Share chat and the API online

Open **Settings → API server → Online sharing**. Sharing is off by default. Guests can use all installed models and consume your computer’s resources. They cannot open Studio, view your saved conversations or manage your files through the guest port.

1. Choose **HTTPS tunnel or proxy** and leave the guest port at `8091` if it is free. Keep the main app on `127.0.0.1:8090`.
2. **We strongly recommend using an API key online.** Give the key a name, choose **Generate** or paste a key, and copy it before starting. Select **Start sharing**. Add more guest keys on the same page and revoke them individually. Choosing **No key** lets anyone who can reach the link use your models.
3. Select **Test locally** to try the guest page. For a temporary internet link, install [cloudflared](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) and run the displayed command in another terminal. With the default guest port, run `cloudflared tunnel --url http://127.0.0.1:8091`. This routes guest traffic through Cloudflare. For a permanent deployment, use your own [HTTPS reverse proxy](https://caddyserver.com/docs/quick-starts/reverse-proxy) pointing to the guest port. Never publish the main app port.
4. Send guests the public HTTPS link and give them their keys separately. They can open the link in a browser or append `/v1` for an OpenAI-compatible client. Use `Authorization: Bearer KEY` or `x-api-key: KEY`. Cloudflare Quick Tunnels require `stream: false` in API clients. The guest web page handles this automatically.
5. Select **Stop sharing** and close the tunnel with Ctrl+C. Stopping the share or exiting RaptorLLM clears the guest keys. Requests already accepted may finish.

On a trusted network, **Direct network access** listens on all IPv4 interfaces. Guests can open `http://YOUR-LAN-IP:8091/` if the firewall permits it. This connection uses unencrypted HTTP.

## Command line and development

Single-token recycling is on by default for eligible greedy requests. When prompt lookup misses, the engine can try a previously observed successor and verify it with the target model. Wrong guesses can slow decoding. Set `RAPTOR_RECYCLE_MISS=0` before starting the CLI or desktop to disable it. The source repository records measurements and limitations in `docs/DECODE-EXPERIMENTS.md`.

The bottom-right corner shows the loaded model and RaptorLLM release. Select the model name to open **My models**. In the terminal, `raptor-cli run` prints the model ID and release on stderr, leaving stdout for the reply. `raptor-cli chat` and `raptor-cli top` show the connected server’s release when available. Use `raptor-cli --version` to check the local CLI.

The package includes **raptor-cli.exe**. The server accepts `--models-dir` to override the base directory. With that option the saved location is read from the specified directory. The CLI's `pull` command follows the saved destination unless you pass it an explicit `--models-dir`. Environment variables and API routes retain the engine's existing names for compatibility.

Use `RaptorLLM.exe --share-port 8091` with `OCAK_SHARE_KEYS` set to one key or a comma-separated list of guest keys. Alternatively, repeat `--share-key KEY` for each guest or use `--share-open` for keyless access. Add `--share-lan` for direct network access. The separate `--api-key KEY` option can also be repeated and grants full access to the main server. Keep those keys private.

The source build puts the executables in `target/release`. See the [build and test guide](frontend/README.md) and [supported architectures](docs/MODELS.md). The [upstream engine reference](ENGINE.md) describes the original project, including its own distribution and command names.
