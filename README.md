# RaptorLLM Engine

RaptorLLM is a native Rust desktop app for finding GGUF models and running them locally. The app opens its own window, with no browser, WebView, JavaScript runtime or local HTTP port required. The engine still includes implementation by Mechres under the [MIT license](LICENSE).

On Windows x64, the desktop, CLI and API can also run text generation with [official llama.cpp Vulkan libraries](docs/OFFICIAL-RUNTIME.md). The default package uses Raptor kernels and needs no additional downloads.

## Choose a package

Use the matching architecture when building or downloading a native desktop release. Older [releases](https://github.com/pwoodman/RaptorLLM/releases) may still open a browser.

| System | Package | Launch |
| --- | --- | --- |
| Windows 11 on AMD or Intel | `x86_64-windows-setup.exe` or portable ZIP | Start menu or `RaptorLLM.exe` |
| Ubuntu x86-64 | `sudo apt install ./raptorllm_*_amd64.deb` | Applications → RaptorLLM |
| Arch Linux x86-64 | `sudo pacman -U ./raptorllm-*-x86_64.pkg.tar.gz` | Applications → RaptorLLM |

Use graphics drivers with OpenGL support for the window and Vulkan support for native GPU inference. GPU compatibility and available memory depend on the device. See [desktop installation, build and testing](docs/DESKTOP.md).

## Optional Vulkan settings in 2.1.0

Start a new process with the settings for your model. The default settings remain unchanged. Model files and draft checkpoints are separate downloads.

- **Muse Glimmer 1.5** with a compatible DFlash2 draft and greedy decoding can use `RAPTOR_DFLASH_MAX_PROPOSALS=3`, `RAPTOR_VK_VERIFY=1` and `RAPTOR_DFLASH_SAMPLING=greedy`. Select the draft when loading the model. In the measured runs this improved generation but increased prompt processing time and memory use.
- **Qwen4 35B A3B** with native MTP and host-backed experts can use `RAPTOR_QWEN4_KEEP_STAGED=1`, `RAPTOR_QWEN4_DOWN_BATCH=1` and `RAPTOR_QWEN4_SPLIT=5`.

See the [Windows Radeon measurements and limitations](docs/DECODE-EXPERIMENTS.md) before applying these settings to other devices.

## First conversation

1. Open **My models → Add folder** and select a folder of GGUFs. Keep all shards together. To download a model, open **Model Hub**, review the files, select a GGUF and choose **Download model**. Track file verification and resume interrupted transfers in **Downloads**. Set `HF_TOKEN` before starting the app for gated repositories.
2. Select **Chat with this model** in **My models** or on a completed download. Enter a message and press **Ctrl+Enter**. The first message loads the model. **Model settings** controls context, system instructions, sampling, thinking and the optional reply limit. **Count tokens** estimates a native text prompt.
3. Press **Ctrl+N** for a new chat or **Ctrl+K** to search **Recent chats** by title or model. Press **Enter** to open the first match. Switching chats keeps unsent drafts in memory until you close the app. Saved chats are local, unencrypted and include system instructions. Browser-local conversations and bookmarks are not imported. See [storage and limitations](docs/DESKTOP.md).
4. **Performance** shows model placement, cache and inference history. Pin two saved requests to compare their rates and draft costs. Use **My models** to unload or change context. **Settings** controls GPU selection and the idle timeout. The default is 15 minutes.

## Raptor Drive

Eligible greedy requests use single-token recycling by default. If prompt lookup misses, the target can verify a previously observed successor. A wrong guess can slow decoding. Set `RAPTOR_RECYCLE_MISS=0` before launch to disable it. The [experiment log](docs/DECODE-EXPERIMENTS.md) records measurements and limitations.

Open **My models → Raptor Drive** on a native text model to inspect its drafter, build one locally, check compatible GitHub releases or restore automatic behavior. The engine and pack have independent versions. See the [Drive guide](docs/RAPTOR-DRIVE.md), [catalog](https://github.com/pwoodman/RaptorLLM/tree/main/drive) and [publication process](docs/DRAFTER-RELEASES.md).

## Command line and API

The [feature map](docs/FEATURE-MAP.md) connects common tasks with their implementation and tests.

The desktop, `raptor-cli` and `raptor-server` ship together. Run `raptor-cli hw` to inspect hardware, or `raptor-cli run --model PATH --prompt "Hello"` for standalone generation. Terminal chat can start a private server.

To share the desktop model, open **Settings → Inference API**. Choose **This PC**, **Local network** (plain HTTP), or **Public HTTPS** (free temporary localhost.run tunnel). Start sharing and copy the base URL and a key into your API client. A unique default key is generated for you. [Create and revoke individual user keys](docs/DESKTOP.md#share-the-inference-api) before sharing with others. The tunnel provider can see requests and credentials.

For a separate headless process, run `raptor-server --host 127.0.0.1 --port 8090` and use the [API](docs/SERVER.md) at `http://127.0.0.1:8090/v1`. A separate process has its own model residency. The API serves no HTML pages. Keep administration on loopback.

## Reduce KV cache memory on Vulkan

Native Vulkan paged attention defaults to **Q4**. It uses 44.4% less cache memory than Q8. AMD APUs with at most 16 GiB of RAM keep **HK8V4**, which preserves 8-bit keys for small models sensitive to key quantization. CPU, HIP, MLA caches and external model servers keep their existing defaults.

| Layout | Key / value bits | Bytes per 32 keys and 32 values, including scales | Savings vs Q8 |
| --- | --- | --- | --- |
| Q8 | 8 / 8 | 72 | 0% |
| HK8V4 | 8 / 4 | 56 | 22.2% |
| Q4 | 4 / 4 | 40 | 44.4% |
| TQ3 | 3 / 3 | 32 | 55.6% |
| TQ3V2 | 3 / 2 | 28 | 61.1% |

See the [KV comparison](docs/KV-COMPARISON.md) for details.
