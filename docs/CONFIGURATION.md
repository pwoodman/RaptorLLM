# Configuration

The development-only `RAPTOR_EXPERIMENTAL_DEVICE_SAMPLER=1` creates an experimental
Vulkan sampling pipeline or selects the HIP sampling kernel at startup. Eligible single-request plain steps compare its
result with the normal CPU sampler and return the CPU result even on disagreement.
It does not reduce logits readback. Seeded parity and performance have not been
verified; leave it unset for normal use. HIP batched-decode executors and multi-slot
requests skip validation because their resident logits layout is not established here.

## Desktop

Open `RaptorLLM` for the native window. It accepts `--models-dir`, `--extra-models-dir`, `--gpu` and `--max-ctx`. Use [desktop settings](DESKTOP.md) to start an optional guest API.

The desktop requests **250,000 tokens** by default. **Chat → Model settings** and **My models → Context window** share the same saved per-model override. Choose **Default** and save to return to the desktop default or your `--max-ctx` value. The model's training window and available memory can reduce the loaded context. Changing the effective window unloads that model if active.

There is no default reply cap. Native chats use the space remaining after the prompt until the model finishes or you press **Stop**. Enable **Limit reply length** only for a shorter maximum. Sampling, thinking and reply limits apply to the selected model for this app session. System instructions belong to the conversation.

Set **Thinking → On** to reveal the effort slider (Low, Medium or High). Effort is a request to the model, not a token budget. Native Qwen4 (`qwen4exp`) maps these positions to its supported `low`, `high` and `xhigh` values. Models without a reasoning-effort setting may ignore it. **Default** leaves the choice to the model.

## `raptor-server` options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--host ADDR` | `127.0.0.1` | Listen address. A non-loopback address also accepts non-loopback `Host` headers. |
| `--port N` | `8090` | Listen port. |
| `--compat-port N` | â€” | Serve the same routes on a second port. |
| `--models-dir DIR` | `$RAPTOR_MODELS_DIR` or `~/models` | Where GGUF models are found (`.gguf` files, `mmproj-*` files for audio). |
| `--extra-models-dir DIR` | â€” | A second directory to scan. |
| `--presets FILE` | `<models-dir>/models-preset.ini` | Per-model presets (below). |
| `--sleep-idle-seconds N` | `900` | A positive value overrides the idle timeout at startup. Omit the flag or pass `0` to use the saved Settings value, then `sleep-idle-seconds` in the preset file's `[*]` section, then 15 minutes. A saved or preset value of `0` disables idle unloading. |
| `--max-ctx N` | `16384` | Context window per request. Clamped per model to its training context and, when a memory budget is available, by the load-time memory plan. Some paths use an estimate rather than measured free VRAM. |
| `--native-vision BOOL` | true | Serve vision models (Qwen3-VL, Qwen4, Gemma 3, Gemma 4, Muse Glimmer: decoder + `mmproj` in the same directory) with the native engine, with image input (and audio input on Gemma 4 E2B / E4B / 12B); `false` keeps them on the llama-server bridge. See SERVER.md. Also `RAPTOR_NATIVE_VISION`. |
| `--vision-max-tokens N` | 512 | Most decoder tokens one image may take (Gemma 4: at least 70; Gemma 3 and Gemma 4 12B+ at most 256). Also `RAPTOR_VISION_MAX_TOKENS`. |
| `--kv-pages N` | twice the context (`1Ã— + 16` on `<= 16 GiB` APUs) | Number of 16-token KV pages (shared by the prefix cache and concurrent requests). On AMD APUs with `<= 16 GiB` of RAM, `raptor-server` defaults to one context window plus 16 pages instead of two. Also `RAPTOR_KV_PAGES`. |
| `--backend vk\|hip\|cpu` | `vk` | Vulkan is the shared GPU path for eligible AMD and NVIDIA devices; HIP is a separate AMD-specific path needing the ROCm runtime. CPU is the reference/fallback backend. A backend label alone does not prove GPU dispatch. |
| `--api-key KEY` | â€” | Require a full-access key on the main and compatibility ports for `/v1/*` and `/metrics`. Repeat for multiple keys. Also `RAPTOR_API_KEY`. |
| `--share-port N` | off | Start a separate inference API on `127.0.0.1:N` for an HTTPS tunnel or proxy. Requires local-only administration. |
| `--share-key KEY` | â€” | Repeat for multiple guest keys, or use `RAPTOR_SHARE_KEYS` with a comma-separated list. |
| `--share-open` | off | Allow anyone reaching the guest listener to run inference. We strongly recommend a key online. |
| `--share-lan` | off | Bind the guest port to all IPv4 interfaces over unencrypted HTTP. |

Logging uses `RUST_LOG` (e.g. `RUST_LOG=info`).

The Vulkan GPU selector accepts an eligible-device index or a name substring. Automatic selection
prefers discrete devices and then AMD; matching names select the first match. A numeric value
first selects an index, and an out-of-range value of at least three digits can match a model name.
`raptor-cli hw` prints the eligible devices and marks the selected one, but a selection error in
that output does not itself make the command fail. Enumeration and selection do not prove inference
or physical device identity across later process launches.

HIP resolves the selector against HIP devices, whose indices need not match Vulkan indices. With
no selector it uses HIP device 0. Names match case-insensitively and select the first match; a
numeric value first selects an index, with an out-of-range value of at least three digits also
tried as a name substring. Qwen4's HIP executor uses the same HIP preference. Selection and
validation do not prove that the requested model ran on that device; HIP can fall back to Vulkan
for some models. When changing the server's HIP selector, it validates the new preference before
unloading residents; an unchanged preference does not trigger validation. These selector changes
await runtime verification.

For Vulkan memory planning, AMD Linux telemetry is associated only through a unique full PCI
address match to the selected device. If no match is available, the Vulkan memory budget may be
used; where that is unavailable, some paths use a heap-based estimate or leave memory unknown.
An estimate is not a live free-memory reading or a safety guarantee. Identity matching and
NVIDIA inference remain unverified on the target hardware. See
[memory planning](ARCHITECTURE.md#memory-planning-for-large-models).

Single-request text prefill uses segments of at most 64 tokens for cooperative request checks.
The batcher also caps chunked prompt work between decode steps at 64 tokens; `RAPTOR_BATCH_PREFILL_CHUNK`
can lower that limit. Other paths can contain longer uninterruptible operations.
Different chunk boundaries can change floating-point rounding, output and throughput.
Parity and performance for these limits have not yet been measured.

## `raptor-cli` command line

| Command | Purpose |
| :--- | :--- |
| `raptor-cli hw` | GPU / CPU / Vulkan / HIP telemetry and capabilities |
| `raptor-cli hw --measure` | Adds copy rates on the selected Vulkan device: host to VRAM and back, VRAM to VRAM, the copy queue at full width and at the narrow width prefill overlap uses. Host-memory reads bound every model that does not fit in VRAM (host layers, expert-cache fills, host-resident experts), so a low host figure explains slow offloaded decode: a PCIe 4.0 x16 card reads ~28 GB/s, 3.0 x16 or 4.0 x8 ~14, a chipset or x4 slot less. Run it with the GPU otherwise idle. RX 6700 XT: 28.3 / 28.2 / 152 / 28.3 / 14.3 GB/s. |
| `raptor-cli inspect` | List models in the models directory with architecture, size and quant types |
| `raptor-cli run --model M --prompt P` | Answer one prompt without a server (`--prompt-file FILE`, `-` for stdin, `--no-think`, `--raw`, `--max-tokens`, `--temp`, `--max-ctx`, `--backend`) |
| `raptor-cli bench` | Prefill / decode throughput of every local model as a Markdown table (`--filter`, `--prompt-tokens`, `--decode-tokens`, `--backend`) |
| `raptor-cli count-test` | Long-context correctness check: continue "Counting: 1, 2, â€¦, N," on every native model |
| `raptor-cli parity-test` | Compare logits against the CPU path and llama.cpp (needs the parity oracle, see [DEVELOPMENT.md](DEVELOPMENT.md)) |
| `raptor-cli mtp-test` | Check that a model's MTP draft head agrees with the main model |
| `raptor-cli asr FILE` | Write down the speech in an audio file with Whisper, Parakeet, Cohere Transcribe or Qwen3-ASR: `--model` (default: Qwen3-ASR in the models directory), `--language tr` (Whisper, Cohere Transcribe), `--timestamps` (all but Qwen3-ASR), `--backend cpu` |
| `raptor-cli top` | Live terminal dashboard of a running `raptor-server` (`--addr`, `--api-key`) |

`raptor-cli run` puts the prompt in the model's chat format, as `raptor-server` does. The answer goes to stdout; the model's reasoning
and the speeds go to stderr. `--prompt-file` and `--prompt` together send the file followed by the prompt, and piped input
is read when neither is given. Without `--max-tokens` it runs until the model is done, and without `--max-ctx` the context
is 8192 tokens or what a longer prompt needs.

`--raw` sends the text as is (the only mode before v0.17.0), for base models, benchmarks and scripts that apply a chat
format themselves; it stops after 64 tokens and has a 2048-token context unless told otherwise. Many chat models answer
raw text with nothing at all.

## Model presets

`models-preset.ini` (llama.cpp's router preset format) holds per-model defaults. `[*]` applies to
every model; a section named after a model (its file name without `.gguf`) overrides it.

```ini
version = 1

[*]
sleep-idle-seconds = 900

[Qwen3.5-4B-Q4_K_M]
temp = 0.6
top-p = 0.95
top-k = 20
```

### Draft models per model

For dense models that spill to host memory, a small same-family model can speed up decoding
(speculative decoding; output is unchanged, see `RAPTOR_DRAFT_MODEL` below for when it pays off).
Set it per model in the preset file instead of for the whole server:

```ini
[gemma-3-27b-it-Q4_K_M]
draft-model = gemma-3-1b-it-Q4_K_M   ; a catalog model id, or a path to a .gguf
draft-tokens = 5                      ; tokens drafted per verify step (default 5)
```

`draft-model` overrides `RAPTOR_DRAFT_MODEL` for that model; `none` (or `off`) disables the draft for it,
including in `[*]` for every model that has no entry of its own. A draft that cannot be found, is
the model itself, or has an incompatible vocabulary is ignored with a log message. The draft's size
is counted when the server plans VRAM, and it loads before the target so it gets its VRAM first.

Keys RaptorLLM's native engine uses for sampling defaults (requests override them): `temp`, `top-p`,
`top-k`, `min-p`, `repeat-penalty`, `presence-penalty`, `frequency-penalty`. Built-in defaults:
temperature 0.7, top-p 0.95, top-k 40, the rest off. Models served through the llama.cpp bridge
additionally get `c`, `cache-type-k`, `cache-type-v`, `fa`, `n-gpu-layers`, `n-cpu-moe` and `ub`
passed to `llama-server`.

## Automatic drafting and expert caches

The CLI and desktop app use the same automatic policy. Load a model and start a
chat. No calibration file, extra checkpoint or tuning command is required.
The engine uses native multi-token prediction (MTP) where available, checks
repeated text for prompt lookup on eligible models, and can use a compatible
Drive pack when supplied. The target still verifies each proposal. Sampling,
routing, weight formats and KV precision keep their existing settings.

On Qwen4 Vulkan, placement uses the device budget. The default prediction head
cache targets six times the number of experts routed per token, up to 128 or the
expert count. On a discrete GPU with a live budget, it can shrink before allocation
to leave room for the verifier and target caches. During decoding, the smallest
active host-backed layer cache limits speculative width. Each verification needs
one row for the known token. With eight experts per row, 16 slots allow one
prediction and 24 allow two. A smaller active cache can force plain decoding.
If any layer has no cache, the policy allows at most one prediction. Fully
resident experts impose no extra limit.

The controller estimates time per useful token from completed steps, including
recovery after a rejection. It tracks acceptance separately at each position.
On longer answers it samples safe native widths over the first 12 eligible
steps and probes periodically. It requires three cost observations per compared
width and a 5% estimated advantage to switch. Very short native requests (under
16 requested tokens) keep the acceptance heuristic within the cache limit.
Estimates stay local to each request and reset across 2,048-token context bands.
Lookup and Drive can shorten or skip a proposal. Existing eligibility rules for
images, constraints, other assistants and simultaneous requests still apply.

Check the CLI load message or the desktop Activity page for the Qwen4 native policy,
draft limit and cache sizes. The depth counts show actual verification steps.
The limit can change as the device replans memory. Explicit source disables
and cache overrides still apply.

## Environment variables

### Common

| Variable | Meaning |
| :--- | :--- |
| `RAPTOR_MODELS_DIR` | Models directory (default `~/models`). |
| `RAPTOR_API_KEY` | API key (same as `--api-key`). |
| `RAPTOR_SHARE_KEYS` | Guest keys for `--share-port`, separated by commas. Setting keys alone leaves sharing off. |
| `RAPTOR_ALLOW_REMOTE_HOST=1` | Accept non-loopback `Host` headers while bound to loopback (e.g. behind a reverse proxy). |
| `RAPTOR_KV_PAGES` | KV page count (same as `--kv-pages`). |
| `RAPTOR_KV_GROW=0\|1` | Per-layer growable KV pool in `VkExec` (default on for UMA / integrated GPUs, off on discrete GPUs). Starts non-SWA KV pools at 256 pages (4096 tokens) and doubles layer-by-layer on demand so short chats do not reserve gigabytes upfront. `1` forces on, `0` disables. |
| `RAPTOR_KV_QUANT=tq4nc\|fib3\|hq8\|f16` | Experimental Vulkan paged KV layouts. `tq4nc` uses norm-corrected 4-bit TurboQuant keys and uniform 4-bit values (40 bytes per 32 K+V pairs). `fib3` uses FibQuant with 3 bits per component (32 bytes). `hq8` rotates both planes with FWHT before aligned Q8_0 storage (72 bytes, same size as Q8). `f16` is a 128-byte reference. Aliases in order are `turboquant_4bit_nc`, `fibquant`, `q8_0_fwht` and `fp16`. Restart to switch layouts. See [KV comparison](KV-COMPARISON.md) for measurements and limitations. |
| `RAPTOR_KV_QUANT=tq3\|tq3v2` | Experimental [TurboQuant-MSE](https://arxiv.org/abs/2504.19874) adaptation for Vulkan paged KV. Both use deterministic random signs and a normalized Walsh-Hadamard transform, followed by Gaussian Lloyd-Max codes with one f32 RMS per 32 components. `tq3` (alias `turboquant`) uses 3-bit keys and values, 32 bytes per block pair, the same space as `hk4v2`. `tq3v2` uses 2-bit values for 28 bytes per pair, 61.1% less than Q8. The implementation uses the MSE variant without QJL residual correction. Check quality on the target model. Restart the process to switch layouts. CPU, HIP, MLA and external engines do not use these formats. |
| `RAPTOR_KV_QUANT=q8\|k8v4\|hk8v4\|q4\|hq4\|hk4v2` | Vulkan defaults to `q4` for paged KV. AMD APUs with at most 16 GiB of RAM keep `hk8v4`. Use `q8` for the previous default. See [measured tradeoffs](KV-COMPARISON.md). A 32-value block is 36 bytes at 8 bits (scale + 32 int8), 20 bytes at 4 bits (scale + nibbles), and 12 bytes at 2 bits (scale + 2-bit codes). `k8v4` keeps K at 8 bits and stores V at 4: **22% less KV memory**, near-lossless (logits against the Q8 cache, 4-4.6k-token prompts: Qwen3-4B KL 0.0004-0.006, Gemma 3 4B 0.0002-0.002; the same top-1 token everywhere); `hk8v4` adds full-head Walsh-Hadamard rotation on V for even lower V quantization error at the same -22% memory. `q4` stores both at 4 bits: **44% less KV memory** (Qwen3-4B at 3000 pages 3.9 -> 2.2 GB, so the same VRAM holds about 1.8x the context) at a small quality cost (Qwen3-4B KL 0.02-0.05, Gemma 3 4B 0.005-0.01; the K side dominates, keys at 4 bits alone give KL 0.015-0.15 on Qwen3-4B, values alone <= 0.003). `hq4` applies a normalized Walsh-Hadamard rotation per head before 4-bit quantization (and un-rotates attention output): the **same 44% KV memory savings as `q4`** with **2.5-3.0x lower KL divergence** vs `q8` (4k-token `kv-probe`: Qwen3.5-4B KL `0.0098 -> 0.0038`, Gemma 3 4B `0.0718 -> 0.0242`, Gemma 4 E4B `0.0916 -> 0.0359` with 4/4 top-1 match) and unchanged 4k prefill/decode speed. `hk4v2` (Vulkan) keeps Hadamard-rotated 4-bit K and compresses Hadamard-rotated V to RMS-calibrated Lloyd-Max 2-bit (32 bytes per K+V pair vs 72 for `q8`: **56% less KV memory / 2.25Ã— smaller than `q8` / 4Ã— smaller than FP16**). **How much 4-bit keys cost depends on the model, not on the context length** (1K to 60K tokens give the same error): Qwen3.5-4B and Gemma 4 E4B stay at KL 0.004-0.05 with `q4`, but small models with outlier-heavy keys break: Qwen3-1.7B loses most of its accuracy with `q4` (KL 0.8-1.9; llama.cpp's `q4_0` cache hurts it too, 0.4-0.7) and is still visibly worse with `hq4` (0.2-0.5), while `k8v4` / `hk8v4` stay at 0.01-0.04. When unsure take `k8v4` or `hk8v4`, and prefer `hq4` to `q4`. The KL figures above predate the fitted 4-bit scale (Dec 22 2026), which lowers them by about a third to a half. Decode speed is unchanged at 12k context (148.8 / 148.6 / 149.0 tok/s for q8 / k8v4 / q4) and prefill is about 1% faster. A needle-in-a-haystack at 12k tokens finds 10/10 on all three layouts (Qwen3-4B, Gemma 3 4B). Applies to the generic Vulkan executor (dense, hybrid, Gemma, Qwen4) and the MTP drafter; on HIP it selects the quantized layout once it is on (see `RAPTOR_HIP_Q8_KV`; HIP's default is FP16, so `k8v4` / `hk8v4` / `q4` / `hq4` there turn the quantized cache on); the CPU executor and the MLA models (Xing, Inkling) ignore it. The disk KV cache and the prefix cache are tagged with the layout, so entries of different layouts never mix. |
| `RAPTOR_CONTEXT_SHIFT=0` | Disables mid-generation sliding-window context shifting (default `1` on pure-attention text generations). When enabled, hitting `max_ctx` during a long reply drops the oldest ~25% of middle tokens (keeping the system prompt head and most recent ~75%) and continues generating instead of stopping with `finish_reason=length`. |
| `RAPTOR_CONTEXT_REUSE_HEAD=1` | Experimental, unverified opt-in for context shifts on compatible pure-attention models without a separate drafter or sliding-window ring. Retains only fully evaluated, unchanged head pages and re-prefills the rest; other cases use full re-prefill. Changed batch shapes can affect floating-point results. |
| `RAPTOR_GPU_KIND=apu\|discrete` | Overrides the APU / discrete decision used for memory budgeting (amdgpu sysfs has no integrated-GPU flag, so by default a GPU with <= 2 GiB of VRAM and a larger GTT counts as an APU, whose budget is VRAM + GTT clamped by free host RAM). Set `discrete` for a small discrete card taken for an APU, or `apu` to force the unified accounting. |
| `RAPTOR_VRAM_RESERVE_MB=N` | VRAM (MiB) the Vulkan weight placement keeps free for the KV cache, activations and driver overhead on a discrete GPU (default: the KV pool size plus 512). Layers of a dense / hybrid model that do not fit under that line stay in host memory (`raptor: weights exceed free VRAM: layers N.. stay in host memory`), which is much slower. Lower it to keep more layers on the GPU, raise it if a load fails with an out-of-memory error. Measured on a 12 GB RX 6700 XT with the desktop idle: a 10.1 GiB model with 2048 context used about 0.55 GiB beyond its weights. |
| `RAPTOR_KV_GTT=1` | Keep the KV cache of dense / hybrid models in system RAM (host-visible GPU memory) instead of VRAM: context is then limited by RAM, at some decode speed cost. Not used by the models with their own executor (Qwen4, Nemotron-H, NemoChonk, Xing, Inkling). |
| `RAPTOR_KV_CACHE_FILE=PATH` | Persist the prefix KV cache to this file when a model is unloaded and restore matching prefixes after a restart (Vulkan, non-hybrid models). The file is tagged with the model and KV layout, so it never feeds one model's KV into another, but it holds one model at a time: when several models share a path, each unload replaces the previous model's entries. |
| `RAPTOR_REC_SNAP_MB=N` | Host-memory budget for recurrent-state snapshots used for prefix reuse on hybrid models (default 1536, `0` disables). A 27B DeltaNet model needs ~150 MiB per snapshot. |
| `RAPTOR_REC_SNAP_MIN=N` | Shortest prompt (tokens) that gets recurrent-state snapshots (default 1024). Capturing one splits the prefill, which costs an extra pass over the weights (~0.2-0.4 s on a 27B), more than a short prompt is worth. |
| `RAPTOR_REC_SNAP_EVERY=N` | Tokens between periodic recurrent-state snapshots during prefill (default 2048, rounded to 16). |
| `RAPTOR_N_CPU_MOE=N` | MoE models on Vulkan / HIP (Xing, Inkling, Qwen3 MoE, Gemma 4 MoE): number of layers whose experts stay in host memory. By default derived from the free VRAM at load: as few layers as keep the weights plus a KV / scratch reserve on the device, so a card with room for the whole model keeps none in host memory. When the requested context does not fit next to those, more layers move (at most three quarters of them) and the log says so: a long `--max-ctx` costs some speed instead of being cut short. A set `N` is never changed. Free VRAM comes from amdgpu's sysfs when the selected GPU is AMD on Linux, else from the driver's `VK_EXT_memory_budget` (NVIDIA, Intel, Windows; `raptor-cli hw` shows it; on an integrated GPU capped by the available RAM), else the device-local heap less 768 MiB. The same figure sizes the KV budget, the expert caches, the prefill chunks and the GPU / host layer split of every executor. Only with no figure at all does it fall back to 8 (Xing up to 11 GiB), 12 (Inkling) or 0 (Qwen3 / Gemma 4 MoE), the values for a 12 GB card. Greedy text does not depend on N as long as some layer is in host memory (checked with Qwen3-30B-A3B at N = 20 to 32); a card that holds the whole model (N = 0) may still word an answer to a short prompt differently. An N so large that no layer is resident (40 of 48 on a 12 GB card) loses the device. |
| `RAPTOR_DISABLE_MTP=1` | Turn speculative decoding off. |
| `RAPTOR_GRAMMAR_DRAFTS=1` | Experimental solo JSON-mode prompt lookup and eligible Drive proposals. Drafts are clipped to the grammar, and every target verification row, including the correction or bonus row, is masked. Open reasoning blocks fall back to normal decoding. Off by default; parity remains unverified. |
| `RAPTOR_THINKING_DRAFTS=1` | Experimental solo lookup and eligible Drive proposals with a thinking budget. Tentative drafts stop before a forced transition; the governor advances only on committed tokens. Off by default; output and boundary parity remain unverified. |
| `RAPTOR_LOGPROBS_DRAFTS=1` | Experimental solo lookup and eligible Drive proposals with log probabilities, using raw target logits for every emitted token. Off by default; seeded and greedy parity still need verification. |
| `RAPTOR_DRIVE_DRAFT_MODEL=1` | Experimental Drive coexistence with an external draft model on unconstrained solo requests with no MTP, DFlash or self-drafter. The selected proposal uses the existing target verifier. Off by default; parity, cancellation and performance remain unverified. Testing must use only approved weights or synthetic fixtures, never an external draft checkpoint. |
| `RAPTOR_DRIVE_PRIOR_WARM_START=1` | Experimental acceptance-only solo Drive warm start. A valid stored prior below 25% acceptance skips three of every four eligible proposals, at most 16 opportunities and only until a new verification completes. The measured time gate is unchanged, and no timing is inferred. Reset affects new requests; in-flight requests retain their starting snapshot but cannot write observations from before reset. Off by default; behavior and performance are unverified. |
| `RAPTOR_SLOTS_DRAFT=1` | Experimentally verify lookup or Drive drafts separately for eligible greedy pure-attention slots. Off by default; parity, cancellation, KV isolation and performance are unverified. |
| `RAPTOR_SAMPLER_NEON=1` | Opt into experimental ARM64 NEON argmax, candidate collection and small top-k scans. Off by default; correctness and speed still need native ARM64 verification. Read once per process. |
| `RAPTOR_DRAFT_MODEL` | Path of a small GGUF to use as a speculative-decoding draft model for dense (non-hybrid) models. The draft proposes tokens that the target verifies in one batched pass, so output is identical to normal decoding (greedy and seeded-sampled). The draft's vocabulary must be a prefix of the target's (same family, e.g. `gemma-3-1b-it` for `gemma-3-27b-it`); otherwise it is ignored with a message. It loads before the target so it gets its VRAM first. Worth it for models that do not fit in VRAM (PCIe-bound decode): Gemma 3 27B on a 12 GB card went from 2.9 to 4.5 tok/s (+53%) with the 1B draft; for models that fit in VRAM the draft costs about as much as it saves, and MoE models gain nothing when their experts live in host memory (a verify pass touches the experts of every drafted token: Qwen3-30B-A3B with a 1.7B draft accepted 100% of drafts and still ran at 30 tok/s, the same as without). A lone request runs on the single-request path and moves to a batched slot when another one arrives (see `RAPTOR_HYBRID_SOLO`). |
| `RAPTOR_DRAFT_TOKENS` | Tokens drafted per verify step with a draft model (default 5, 1-12). Longer passes stop being free: on the Gemma 3 27B setup 4 and 6 were best and 8 was slower. |
| `RAPTOR_LLAMA_BACKEND` | Desktop and server mode for the [Blood vendor executor](BLOOD.md). The default `auto` selects HIP or CUDA for dense DFlash2 targets and permits Vulkan fallback. `hip` or `cuda` requires that runtime. The CLI uses `run --backend llama-auto`, `llama-hip` or `llama-cuda`. |
| `RAPTOR_LLAMA_VERBOSE` | Set to `1` for llama.cpp load and execution diagnostics. |
| `RAPTOR_HIP_DRAFT_CHUNK_MIB` | Windows HIP groups DFlash2 draft weights into 64 MiB allocations by default. Values from 32 through 4096 select a different limit. Set `0` to restore the original allocator. Individual tensors remain intact. See [HIP placement](BLOOD.md#vendor-verification-controls). |
| `RAPTOR_LLAMA_DEVICE_GREEDY=0` | Force host selection for greedy verification. The patched HIP and CUDA builds can return one token ID per row. |
| `RAPTOR_VERIFY_WIDTHS=1` | Compare short and full verification by cost per committed token. Off by default because a shorter check may select a slower kernel and change rounding. |
| `RAPTOR_LLAMA_PREFIX=1` | Reuse the previous live target and draft token prefix if both caches cover it. Off by default. |
| `RAPTOR_DFLASH_SHORTLIST=1` | Try a 128K draft projection on eligible ASCII turns. The target vocabulary stays complete. |
| `RAPTOR_VERIFY_MLP=1`, `RAPTOR_VERIFY_GRAPHS=1` | Independently opt into [fused projections and width-specific graph reuse](BLOOD.md#vendor-verification-controls). Use `RAPTOR_VERIFY_TRACE=1` with verbose logging to check dispatch. |
| `RAPTOR_DFLASH` | Set to `0` to disable automatic DFlash / DFlash-2 block-diffusion speculative decoding (on by default, Vulkan, when a matching drafter sits next to the model: `dflash-*.gguf`, e.g. `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, or `<model>-DFlash2-*.gguf`, e.g. `LFM3-1.7B-DFlash2-Q4_0.gguf`; the smallest file if there are several). Steps with and without drafts are timed, and the faster way is used: drafts for code and other predictable text, none where few are accepted. The server uses the drafter for a lone request; when another one arrives, the running answer continues in a batched slot, without the drafter, and nobody waits. Supports lossless greedy verification, exact rejection sampling at `temperature > 0`, and multi-turn prefix reuse. |
| `RAPTOR_CPU_FFN` | Auto by default. A dense model larger than free VRAM (Vulkan, discrete GPU): the CPU computes a part of every layer's FFN from system RAM while the GPU does the rest, instead of the GPU reading whole layers over PCIe. At load RaptorLLM times the CPU and the bus (about 0.1 s) and splits accordingly, or not at all when the CPU is too slow to help. `0` never, `1` whenever the model allows it. Prompts and batches (drafts, several chats at once) are computed by the GPU alone. |
| `RAPTOR_DFLASH_MODEL` | Explicit path to a DFlash / DFlash-2 `.gguf` drafter file (overrides sibling auto-discovery). |
| `RAPTOR_DFLASH_SAMPLING` | On Vulkan, `probabilistic` (default) samples DFlash2 proposals at the target temperature. `greedy` uses the highest scoring proposal while keeping target sampling enabled. The CLI accepts `--dflash-sampling` with `--dflash-model`. |
| `RAPTOR_DFLASH_GTT` | Set to `1` to force all DFlash matrices into host-visible GTT. By default the loader admits whole matrices from the live VRAM budget after loading the target and reserving 768 MiB for other allocations. Matrices that do not fit are read by the GPU from system RAM. |
| `HF_TOKEN` | unset | Hugging Face token for the Download page (gated or private repositories); `HUGGING_FACE_HUB_TOKEN` or `~/.cache/huggingface/token` work too. |
| `RAPTOR_HYBRID_SOLO` | Hybrid models (Qwen3.5, Qwen4, LFM) and dense ones with prompt lookup, a draft model or DFlash run a lone request on a single-request path, where drafts (MTP, prompt lookup, a draft model, DFlash) work. When another request arrives, the running answer moves to a batched slot between two tokens, so nobody waits; nothing is evaluated again. Once it is alone again it goes back to the single-request path if its drafts exist only there (not DFlash; Qwen4 slots draft themselves, `RAPTOR_SLOTS_MTP`). Three chats at once on an RX 6700 XT, against waiting for the first one: 1.1-1.6x the throughput, and the last one starts after 0.1-0.9 s instead of 0.9-3.5 (Qwen4: 2.2 instead of 3.7). `1` or `always`: never switch, others wait (best speed for the first request). `0`: always use slots. Nemotron and NemoChonk have slots on Vulkan since Dec 2026. Xing and Inkling have none: their requests run one after the other. |
| `RAPTOR_EXPERT_TRACE` | Diagnostic for Xing and Inkling on Vulkan: file that receives, for every decoded token, the routed expert ids of each layer slot (one byte per id, `n_used` per slot; the server prints the layout on the first token). For measuring routing skew and cache hit rates; slows decoding a little. Prefill is not traced. |
| `RAPTOR_EXPERT_STATS` | Qwen3-MoE and Gemma 4 MoE on Vulkan with the expert cache: print the cache's hit/miss totals, with the per-layer miss rate, every N decoded tokens (e.g. `300`). Qwen3-30B-A3B at the default setting measured a 17.6-18.9% miss rate over 6 different prompts, from 5% to 33% per layer. |
| `RAPTOR_XING_MLA_UNABS=0` | Xing on Vulkan: keep prefill attention absorbed. By default a prefill chunk of 256+ tokens decompresses each 4096-key range of the latent cache into per-head keys and values (a transposed copy of `attn_k_b`, ~85 MiB of VRAM for 40 layers, and `attn_v_b`) and runs plain multi-head attention over 192 + 128 dims per key instead of 576 + 512. RX 6700 XT, Xing 4.0 IQ3_M prefill: 646 -> 683 tok/s at 256 tokens, 906 -> 1023 at 512, 805 -> 985 at 1k, 603 -> 854 at 4k, 272 -> 519 at 16k; decode and expert placement unchanged. Needs `VK_VALVE_shader_mixed_float_dot_product` (else always absorbed); HIP is unchanged. Different rounding from the absorbed path (decompressed keys and values in fp16, latent rows quantized to int8 for the matmuls): logits against the fp32 CPU path, 256-1024-token prompts, KL 0.003-0.014 against 0.003-0.010 absorbed, same top-1 token. |
| `RAPTOR_EXPERT_CACHE` | Routed-experts models whose experts do not all fit in VRAM: target number of experts (of 128) each host-resident layer keeps in a VRAM LRU cache for decoding. Default: `24` for Inkling, `32` for Qwen3-MoE and Gemma 4 MoE, `16` for Xing (64 experts per layer; the target is in experts of that layer, capped at 3/8 of them); `0` disables; values above 48 are capped (a cache that big leaves no layer resident and no VRAM headroom). The cache is paid for by keeping fewer layers fully resident (same total VRAM, minus some headroom), and decoding reads cached experts from VRAM instead of over PCIe. Output is identical to the uncached run with the same layers resident. Sweep on a 12 GB RX 6700 XT, 1.4k-token prompt, decode / prefill tok/s at targets 0 (off) / 16 / 24 / 32 / 40 / 48: Qwen3-30B-A3B Q4_K_M 33 / 45 / 50 / 60 / 64 / 69 decode and 457 / 416 / 389 / 375 / 353 / 329 prefill; Gemma 4 26B-A4B (MTP on) 37 / 36 / 55 / 70 / 74 / 74 and 466 / 426 / 403 / 393 / 373 / 355; Inkling 2 Mini Q4_K_XL (to 40) 26 / 31 / 35 / 36 / 37 and 647 / 751 / 710 / 529 / 489 (past 24 the prefill chunk shrinks from 2048 to 1024). The defaults are the best total time for a 2k prompt with a 400-token reply (Qwen3: 16.5 s off, 12.0 s at 32; Gemma 4: 15.2 -> 10.8; Inkling: 18.5 -> 14.2), and still ahead for an 8k prompt with a 300-token reply. Xing 4.0 IQ3_XXS (target 0 / 8 / 12 / 16 / 20 / 24): decode 37.6 / 39.5 / 40.1 / 40.6 / 40.9 / 40.9 tok/s, prefill 849 / 856 / 849 / 840 / 831 / 823, so only about +8% (its routing is less reusable and 30 of 38 layers were already resident). The HIP backend has the same expert cache for Inkling, Xing, Qwen3-MoE, and Gemma 4 MoE: Inkling decode 22.9 -> 29.0 tok/s on a short prompt and 16.2 -> 18.8 after a 1.6k prompt (prefill 210 -> 171), Xing 42.5 -> 44.8 (23.3 -> 23.9 after a 1.6k prompt, prefill unchanged); output is identical. Raise it for long replies, lower it (or use `0`) for long prompts with short answers. The host-memory footprint grows by about one layer per layer demoted (0.34 GiB for Qwen3-30B-A3B, 0.57 GiB for Inkling). `RAPTOR_EXPERT_TRACE` records the routing these caches are tuned on. |
| `RAPTOR_PROMPT_LOOKUP=0` | Turn off prompt-lookup speculative decoding, which models without an MTP drafter use by default: tokens that followed an earlier occurrence of the current `[6, 4, 3]`-gram are drafted (`3` tokens on recurrent/hybrid models incl. Nemotron-H Mamba-2, adaptive `3 -> 5 -> 7` tokens on pure-attention Vulkan models) and verified in one batched pass (lossless; backs off while drafts are rejected). Steps are timed: where a verify costs much more than a plain step (MoE models with experts in host memory), only longer matches are drafted. |
| `RAPTOR_MTP_DRAFTS=1..3` | Maximum native draft depth (default 2 on Qwen4). The engine may select a shorter prefix or plain decoding. |
| `RAPTOR_NUMBERED_LOOKUP=1` | Trial verified lookup from recent numbered OpenCode Read results for greedy chat API requests. Enable the existing block verifier with `RAPTOR_LOOKUP_BLOCK`. The prompt and cache keys retain the original tool contents. |
| `RAPTOR_QWEN4_SNAPSHOT_DIR` | Prototype restartable text prefixes on the Qwen4 Vulkan solo path. Set it to a dedicated private directory. It retains one snapshot of at most 512 MiB and may use an additional staging file during replacement. It requires the same loaded GGUF revision, KV format and prefix tokens. The snapshot contains prompt token IDs and model state. |
| `RAPTOR_VK_SPARSE_BT4=1` | Trial a four-key sparse-attention tile for Qwen4's Vulkan Q4 KV path. The default tile processes eight keys. The runtime tuner can evaluate the explicit `vk-sparse-bt4` trial with native MTP, `--objective prefill` and `--ctx 32768` or larger. A saved profile can run a long prompt via `--run-prompt-file`. |
| `RAPTOR_BENCH_TOKEN_SHA256=1` | Include the exact generated-token SHA-256 for single-result requests in the trace journal. With `RAPTOR_STEP_TRACE=1`, also record the number of numbered-source verifications. Use an isolated state directory for controlled benchmarks. |
| `RAPTOR_ADAPTIVE=0` | Use the previous acceptance heuristics and the previous default head cache target of 48 slots. Also suppress the 8/16-position probes on the Blood vendor path. Leave unset for automatic selection. |
| `RAPTOR_RECYCLE_MISS=0` | Disable single-token recycling. Enabled by default or with `1`. During eligible solo greedy lookup a miss may propose one successor after three matching committed observations. The existing cost gate and target verifier still apply. Native MTP, dedicated drafters and ranked lookup take precedence. See [recycling measurements](DECODE-EXPERIMENTS.md#single-token-recycling). |
| `RAPTOR_FIXED_DEPTH=1..3` | Diagnostic override for greedy solo native text generation, bounded by the reserved verifier and remaining tokens. Bypasses the adaptive cache limit. Leave unset for normal use. |
| `RAPTOR_MTP_FROM=PATH` | Borrow the NextN MTP head from another GGUF of the same model when the loaded file has none (e.g. a Qwen3.8 IQ2_S quant). |
| `RAPTOR_SEED=N` | Fixed sampling seed (default: random per request). |
| `LLAMA_CPP_DIR` | llama.cpp checkout used for the `llama-server` bridge and, at build time, the parity oracle (default `~/llama.cpp`). |
| `MERGEN_SERVER_URL` | Fleet server for `fleet:` models (default `127.0.0.1:8088`). |

### Performance tuning (Vulkan)

Defaults are tuned on an RX 6700 XT; these exist mainly for experiments
([PERFORMANCE.md](PERFORMANCE.md) explains each choice).

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `RAPTOR_PREFILL_CHUNK` | 256-2048 | Tokens per prefill chunk; can only be lowered. MoE models (Qwen3 MoE, MiniCPM5 MoE, Bienenelfe, gpt-oss) use the largest of 2048 / 1024 / 512 / 256 that fits the free VRAM, at most 512 on integrated GPUs and with a sliding window above 512 tokens (Gemma 4 MoE). Dense models: 512 up to half the VRAM, else 256. |
| `RAPTOR_PREFILL_Q256=1` | off | Coarser int8 activation scales in prefill (one per 256 values): a few % faster, slightly less accurate. |
| `RAPTOR_MMQ=0\|1` | on (off on AMD APUs without int8 dot product, i.e. Vega) | Disable (`0`) or force (`1`) the int8 prefill matmuls. Vega APUs lack hardware `sdot4` and default to the packed fp16 tiles while keeping int8 decode (`RAPTOR_QMV_INT8`). |
| `RAPTOR_QMV_INT8=0` | on | Disable the int8 decode matvecs (K-quants, IQ formats, NVFP4, PTQ1_0, Q8_0, Q5_0, Q4_0). |
| `RAPTOR_QMMT_MIN` | 9 (Intel Arc: 64) | Smallest batch that uses tiled matmuls. |
| `RAPTOR_QMV_ROWS` | AMD with an int8 dot product: 1 | Matvecs for 2 to 16 tokens at once (checking drafts, concurrent chats) take 4 rows per subgroup. `0`: one row, and tiled matmuls from `RAPTOR_QMMT_MIN` tokens on. |
| `RAPTOR_VK_COOP` | auto on supported RX 9000 / gfx12 | Set `0` to disable Vulkan cooperative matrices. The dense int8 tiled path uses them for batches of at least 9 (after small-batch matvec selection) with Q8_0, Q4_K, Q5_K, IQ4_XS, IQ3_S and IQ3_XXS weights and 32-value activation scales. Requires a shader compiler with `GL_KHR_cooperative_matrix` and a driver supporting signed 16Ã—16Ã—16 INT8 products, INT32 accumulators and full wave32 subgroups. Other cases keep the existing kernels. |
| `RAPTOR_QMM_TN16` | auto on RDNA3+ except Windows RX 9000 | Tile width for conventional dense int8 prefill without a minimum term. `1` uses TN=16 (BN=256) and `0` uses TN=8 (BN=128). The narrower tile improved IQ3 throughput on the Windows RX 9060 XT. |
| `RAPTOR_QMM_SPLITK` | 160 | Split-K workgroup target for small-`m` tiled int8 matmuls. |
| `RAPTOR_IDX_SLICE` | 128 | Qwen4 `idx_score` scratch slice size in token rows (clamped `16..=16384`), bounding long-context score scratch to ~17 MiB at 128k. |
| `RAPTOR_DELTANET_CHUNK=1` | off | Enable chunkwise-parallel DeltaNet (`deltanet_chunk_128`) for large prefill batches (`batch >= 256`, `head_dim == 128`, no snapshots; off by default due to float drift at 185k+ context). |
| `RAPTOR_SWIGLU_FUSE=0` | on | Disable fused `swiglu` + Q8 quantization (`quant_swiglu_q8`) on grouped MoE down projections. |
| `RAPTOR_LIVE_STATS=0` | on | Silence live `[speed]` prefill and rolling 32-token decode/draft lines on stderr. |
| `RAPTOR_ATTN_SPLIT_MIN` | 32 | Context length from which decode attention is split across workgroups. |
| `RAPTOR_ATTN_SPLIT_CHUNK` | 64 | Minimum tokens per split (per-head kernel). |
| `RAPTOR_ATTN_GQA=0` | on | Disable the grouped-query split attention kernel (head_dim up to 512; Gemma 4 global layers use a 4-head, 512-wide build). |
| `RAPTOR_ATTN_PREFILL_512=0` | on | Vulkan: disable the flash prefill attention kernel for head_dim 257-512 (Gemma 4 global layers; falls back to the single-pass wide kernel). |
| `RAPTOR_ATTN_GQA_HPW=8` | 4 | Query heads per workgroup in the grouped kernel. |
| `RAPTOR_ATTN_GQA_CHUNK` | 32 | Minimum tokens per split (grouped kernel; grows with context). |
| `RAPTOR_NO_FDOT2=1` | off | Do not use `VK_VALVE_shader_mixed_float_dot_product` in attention. |
| `RAPTOR_ATTN_QREG=0\|light\|full` | by driver | Prompt attention that keeps the queries in registers (head sizes 256 and 512, MLA models; `full` also 128). `light` needs fewer registers (default on NVIDIA, Intel and AMD's own drivers, such as Windows), `full` is the build for AMD with Mesa, `0` goes back to the shared-memory builds. With `VK_VALVE_shader_mixed_float_dot_product` only `0` makes a difference. |
| `RAPTOR_VK_SHARED_MAX=<bytes>` | device limit | Treat the device as having at most this much compute shared memory, to run the smaller prefill attention builds other GPUs get (49152: NVIDIA). |

### HIP backend

| Variable | Meaning |
| :--- | :--- |
| `RAPTOR_HIP_Q8_KV=1` | Quantized KV cache on HIP (8-bit; ~1.8Ã— the context of its FP16 default) for dense / hybrid models whose head size is a multiple of 32. `RAPTOR_KV_QUANT=k8v4`, `hk8v4`, `q4`, `hq4`, or `hk4v2` on HIP also selects the quantized cache in that layout (about 2.3Ã— / 3.2Ã— / 4.0Ã— the FP16 context; `hq4`, `hk8v4`, and `hk4v2` apply full-head Walsh-Hadamard rotation); `RAPTOR_KV_QUANT=q8` is the same as `RAPTOR_HIP_Q8_KV=1`. |
| `RAPTOR_HIP_FAST_MATH=1` | Compile the matmul kernels with `-ffast-math` (a few % faster; disables MTP, which would no longer be lossless). |
| `RAPTOR_HIP_CACHE_DISABLE=1` | Bypass the compiled-kernel cache in `$XDG_CACHE_HOME/raptor/hip`. |
| `RAPTOR_HIP_SMALL_BATCH=N` | Prefill chunks of 9..N tokens run their matmuls as groups of 8-row matvecs instead of a 128-token tile (default 31; `0` disables). 11-token prompts prefill 2.2x faster, 15-token ones on a 27B IQ model 3.1x. |
| `RAPTOR_EMBD_VRAM=1` | HIP and Vulkan: keep a large untied `token_embd.weight` and Gemma 4's `per_layer_token_embd.weight` in VRAM. By default they live in host-visible memory (they are only gathered, one row per token): frees 400-550 MiB on 9B-27B Qwen models and ~1.8 GiB on Gemma 4 E2B / E4B, at the same speed. The VRAM that frees goes to resident layers when a dense model spills (Qwen3.8-27B Q2_K: 52 -> 55 of 64 layers in VRAM, decode +17%). |
| `RAPTOR_HIP_INK_PB=N` | Inkling on HIP: prefill chunk in tokens (default 512; 256 is the fallback when the scratch does not fit). Each chunk re-stages every host-resident expert layer over PCIe, so 512 prefills about 40% faster than 256 on a 3k-token prompt; 1024 was slower again on a 12 GB card. `RAPTOR_HIP_INK_ATTN_OLD=1` goes back to the previous attention kernels. |
| `RAPTOR_QWEN4_VRAM_EXPERTS_MB` | Qwen4 on Vulkan: routed-expert bytes kept in VRAM (auto-sized from the free VRAM: amdgpu's sysfs on an AMD GPU, else the driver's `VK_EXT_memory_budget`, both less a 512 MiB margin, else the `DEVICE_LOCAL` heap less 768 MiB + 256 MiB; fallback 6500); the rest go to host-visible memory (`RAPTOR_QWEN4_GTT_EXPERTS_MB`: amdgpu's free GTT, else 14500 MiB capped by the available RAM), and layers that fit in neither run their experts on the CPU. |
| `RAPTOR_QWEN4_PB` | Qwen4 on Vulkan: prefill batch size in tokens (auto-sized: `2048` on 14+ GiB GPUs, `1024` on â‰¤12 GiB GPUs; override clamped to `256..=3072`). Every chunk streams the host-resident experts over PCIe once, so a bigger chunk helps long prompts, at the cost of expert-cache VRAM for the scratch. UD-IQ4_XS on a 12 GB RX 6700 XT, `3072` against the default `1024`: 2K-token prompt 846 -> 1126 tok/s, 16K 1058 -> 1196 tok/s, chat decode 85 -> 81 tok/s (84 -> 69 cached experts per layer). Worth it for long-prompt work (agents, documents), not for short chats. |
| `RAPTOR_QWEN4_PB_LEND` | Qwen4 on Vulkan: a long prompt borrows VRAM from the expert caches for bigger prefill chunks (default `3072` tokens, `0` off). It is used when it saves at least two chunks over `RAPTOR_QWEN4_PB`: the caches shrink (no weights move), the prompt runs in the bigger chunks, and the caches get their VRAM back at the first decoded token (~0.2 s each way on a 12 GB card). RX 6700 XT, UD-IQ4_XS, default 1024-token chunks: 12K-token prompt 700 -> 789 tok/s, 20K 725 -> 841 tok/s; prompts under ~3K tokens are unchanged. Unlike `RAPTOR_QWEN4_PB=3072`, decode keeps the full cache afterwards (20K prompt, same text: 63-66 vs 59-64 tok/s, 80.5% vs 76.7% cache hits). Only for single requests; multi-slot batches keep the normal chunk. |
| `RAPTOR_QWEN4_NO_STAGE` | Qwen4 on Vulkan: prefill reads host-resident experts in place instead of copying each layer into VRAM staging buffers first. Default on for an APU / integrated GPU (there VRAM and host memory are the same RAM, so the copy is RAM to RAM) and off on discrete cards, where reading over PCIe is slower (RX 6700 XT, 787-token prompt: 378 vs 520 tok/s). `1` forces it, `0` keeps the copies. Output is bit-identical either way. |
| `RAPTOR_MUSE_VISION_HOST` | auto | Where the Muse Glimmer vision encoder keeps its 1.9 GB of weights: `1` host memory the GPU reads over the bus, `0` VRAM. By default VRAM when it has the weights plus 1 GiB free when the encoder loads (it loads at the first image, after the decoder), else host memory; oversubscribing VRAM makes the submit fail. Host memory costs ~0.4 s per image on PCIe 4.0. |
| `RAPTOR_QWEN4_STAGE_OVERLAP` | Qwen4 on Vulkan: prefill copies the next host-resident layer's experts into a second VRAM staging set on the copy queue while the current layer computes (default on when the GPU has a second compute queue family and some experts live in host memory; about +30-38% prefill on a 12 GB card, bit-identical output; costs one layer of experts, ~416 MiB on UD-IQ4_XS, from the expert cache). `0` copies each layer just before use, as before. |
| `RAPTOR_QWEN4_RAW_GTT` | `1` | `qwen4exp` on Vulkan: keeps unpooled raw indexer keys (`ix.raw`, 5.12 KB/token, written once per token and pooled every 16 tokens) in host-visible GTT instead of VRAM (+639 MiB VRAM at 131k context, raising 12 GB max_ctx from 336k to 531k); `0` keeps them in VRAM. |
| `RAPTOR_QWEN4_GROW` | `1` | `qwen4exp` on Vulkan: `0` allocates the KV/indexer caches for the whole `--max-ctx` at load (the old behaviour); by default they start at 16k tokens and grow on demand, so a large `--max-ctx` costs nothing for short chats (docs/DESIGN-kv-grow.md). |
| `RAPTOR_QWEN4_CAP0` | `16384` | First KV capacity in tokens when growing (tests use a small value to force tier crossings). |
| `RAPTOR_QWEN4_SLOT_CAP0` | `2048` | `qwen4exp` on Vulkan: first KV capacity in tokens of each concurrent request's own cache set (it grows in doublings as that request needs; the request running when slots start keeps the solo caches). |
| `RAPTOR_QWEN4_SLOT_GTT` | unset | `qwen4exp` on Vulkan: `1` puts every concurrent request's cache set in host-visible GTT (normally only when VRAM is full; tests the fallback). |
| `RAPTOR_QWEN4_SHRINK` | `1` | `qwen4exp` on Vulkan: `0` keeps the grown KV capacity after a long request instead of shrinking back when the next request reuses nothing cached. |
| `RAPTOR_QWEN4_MIN_SLOTS` | Minimum useful cache per host-backed expert layer, default 12, at least the routed expert count per token. Automatic VRAM sizing accounts for the configured MTP verification depth. With MTP the loader reserves the verifier before filling optional expert caches and targets 256 MiB of headroom when the driver reports available VRAM. With 9 layers resident on a 12 GB card, decode was 34.5 tok/s with no cache, 36.2 with 8 slots, 46.9 with 13 and 53.9 with 31. It used to be 24, which removed the cache for any `--max-ctx` above about 20k. |
| `RAPTOR_QWEN4_PROF` | Qwen4 on Vulkan: print per-phase wall times per decoded token (CPU embed, upload, record, GPU + readback), dispatches/barriers per token and the expert-cache hit rate every 32 steps (`RAPTOR_GPU_PROFILE=1` adds per-kernel GPU times). `RAPTOR_QWEN4_TRACE=file` writes the routed expert ids per layer. |
| `RAPTOR_NEMOCHONK_PROF` | NemoChonk on Vulkan: print the per-token decode split every 32 tokens (GPU work + readback before the CPU-expert layers, CPU expert time, final GPU wait, total) and the expert-cache hit rate when a cache exists. The load line shows the expert placement (VRAM / GTT / CPU-mmap layers and cache slots). |
| `RAPTOR_NEMOCHONK_STREAM` | NemoChonk on Vulkan, when some MoE layers run from the CPU: `0` turns off the prefill stream buffer. Otherwise leftover VRAM (after the resident layers, up to the largest CPU-layer expert tensor) holds it, and a prefill chunk of 64+ tokens copies those layers' expert tensors through it, a range of experts at a time, and runs them as a grouped matmul on the GPU (CPU-layer time per 256-token chunk ~280 -> ~130 ms on IQ2_S). The GTT-layer expert cache gets what VRAM is left after it. |
| `RAPTOR_NEMOCHONK_STREAM_MB` | Caps the NemoChonk prefill stream buffer (MiB); a tensor larger than the buffer is streamed in several expert ranges. |
| `RAPTOR_NEMOCHONK_GTT_STAGE` | NemoChonk on Vulkan: `0` disables staging GTT-resident MoE layers through the VRAM stream buffer during prefill (from 256 tokens on a discrete AMD card, see `RAPTOR_MOE_STAGE_MIN`, else from 64); on by default (+7% 1K-token prefill). |
| `RAPTOR_MOE_STAGE_MIN=N` | Vulkan, mixture-of-experts models with experts in host memory: a prompt (or its last chunk) of at least N tokens copies each such layer to VRAM first, a shorter one reads the experts it needs in place. Same output. Default on discrete AMD cards: 96 (GLM) to 256 (NemoChonk, Inkling), 160 for the rest, only for formats that read well in place (Q4_0, Q4_K, Q5_K, Q6_K, IQ4_XS, MXFP4, NVFP4, IQ2_XS); other cards always copy (`0`). Worth trying `160` on NVIDIA and Intel Arc: 40-150-token prompts got up to twice as fast on an RX 6700 XT. |
| `RAPTOR_NEMOCHONK_PB` | NemoChonk on Vulkan: prefill chunk in tokens (32-1024, default 1024). Each chunk re-reads the GTT-resident experts over PCIe and streams the CPU-tier ones through VRAM, so larger chunks prefill faster (IQ2_S, 1024-token prompt: 256 -> 117, 1024 -> 169 tok/s); smaller ones need less VRAM for scratch buffers. |
| `RAPTOR_GTT_RESERVE_MB` | NemoChonk on Vulkan: GTT headroom reserved for command submission and staging (default `768` MiB). |
| `RAPTOR_NEMOCHONK_WARM_CPU` | NemoChonk on Vulkan (Unix): `0` disables the background `madvise(MADV_WILLNEED)` page-cache warm-up of CPU-mmap MoE layers after load (on by default to avoid cold random NVMe faults on short-prompt decode). |
| `RAPTOR_EXPERT_CACHE` (Qwen4) | For Qwen4 the cache is sized from the VRAM left after the resident layers (up to 128 experts per host layer, each host layer gets the same number); `0` disables. `RAPTOR_EXPERT_CACHE_BYPASS=1` keeps the placement but skips the cache (to check that the cache is lossless). |
| `RAPTOR_QWEN4_LAYERS` | Qwen4 (CPU and Vulkan): run only the first N layers (diagnostic, to compare hidden states with `RAPTOR_QWEN4_TOP=1`). |
| `RAPTOR_QWEN4_MTP` | Qwen4 on Vulkan: the MTP head from `mtp-<model>.gguf` (carried inside the model file, else next to it as `mtp-` plus the model's file name, which for a split model is its first part; or `RAPTOR_MTP_FROM`, which wins) drives self-speculative decoding, on by default when the file exists; `0` turns it off. See [automatic drafting](#automatic-drafting-and-expert-caches) for depth selection. |
| `RAPTOR_QWEN4_MTP_CACHE=N` | Override the prediction head cache target in expert slots. Zero or fewer than one routed group disables the head cache. |
| `RAPTOR_QWEN4_PREFILL_SPLIT` | Qwen4 on Vulkan: prefill chunks submit their command buffer every this many layers (default 8) instead of once per chunk. A whole chunk in one submission can run past the kernel's GPU hang timeout (amdgpu: 2 s by default) on long prompts and mid-range cards; the split costs no measurable prefill speed. |
| `RAPTOR_QWEN4_SPLIT` | Qwen4 on Vulkan: decode-sized steps (1-4 tokens) submit the command buffer after this many layers (default 10; `0` = one submit at the end) and keep recording the rest, so the GPU starts while the CPU is still recording (about +4% decode). Their small inputs are recorded into the command buffer instead of separate upload submits. |
| `RAPTOR_VK_SPLIT` | Vulkan decode (one token per step, every model except Qwen4, which has `RAPTOR_QWEN4_SPLIT`): submit the command buffer after this layer and keep recording the rest, so the GPU starts while the CPU is still recording. Default 4 for models of at least 8 layers (+4-9% decode on 1.7B-4B dense models, +5% on Gemma 4 E2B / E4B); `0` = one submit at the end. |
| `RAPTOR_QWEN4_DEFER` | Qwen4 on Vulkan: `0` puts a barrier after every dispatch instead of only where the recording needs one (the default lets independent work in a phase overlap: about +4-6% decode). For debugging suspected races. |
| `RAPTOR_QWEN4_NOBATCH` | Qwen4 on Vulkan: prefill one token at a time (diagnostic; the batched path is about 10x faster and agrees to within kernel noise). `RAPTOR_QWEN4_TOP=1` prints the top-6 log-probabilities after each prefill. |
| `RAPTOR_VISION_CPU` | Force the CPU vision encoder (diagnostic: much slower than the Vulkan one, which matches it to within about 2%). |
| `RAPTOR_QWEN4_DENSE` | Qwen4 on Vulkan: force dense attention even past ~2050 tokens (diagnostic; the model was trained with the sparse indexer, so this is less faithful). |
| `RAPTOR_DORY_LOOPS=N` | Dory 2.0: how often the looped layers run per token (1 to 4, default from the file: 4). Fewer loops are faster and less accurate: 110 / 77 / 59 / 48 tok/s with 1 / 2 / 3 / 4 on an RX 6700 XT. Read when the model loads. |
| `RAPTOR_DORY_KV` | Dory 2.0: `per_loop` (default from the file) keeps a KV cache for every loop, `last_loop` one that each loop overwrites: less than half the KV memory with 4 loops, slightly different results. |
| `RAPTOR_DORY_PB=N` | Dory 2.0 on Vulkan: prefill chunk in tokens (16-2048, default 512). |
| `RAPTOR_ZAYA_PB=N` | ZAYA1 on Vulkan: prefill chunk in tokens (32-2048, default 1024). |
| `RAPTOR_SELF_DRAFT` | On Vulkan, `0` disables masked diffusion for Nemotron-Labs-Diffusion. On that path and the HIP/CUDA llama.cpp DFlash2 path, `always` bypasses draft backoff for diagnostic comparisons. |
| `RAPTOR_SELF_DRAFTS=N` | Drafts per step (1-14) for it. By default the number follows how many were accepted lately. |
| `RAPTOR_SELF_DRAFT_LORA=DIR` | Folder with `adapter_model.safetensors` and `adapter_config.json`, NVIDIA's adapter for the drafting pass. Default: `linear_spec_lora` beside the model, if there. `0`: do not use it. |
| `RAPTOR_ZAYA_DRAFT` | ZAYA1.5-8B-Diffusion: `1` lets the model draft for itself with its diffusion heads, from the GGUF or from `draft-heads.safetensors` beside it (`RAPTOR_ZAYA_HEADS=PATH` for another place; 0.7 GiB of VRAM). Steps are timed, and it goes back to plain decoding while that is faster; `always` drafts regardless. Off by default. |
| `RAPTOR_ZAYA_CANVAS=N`, `RAPTOR_ZAYA_DRAFTS=N` | Mask tokens per drafting pass (1-16, default 12) and tokens drafted from them (1-7, default 5). The model was trained with 16 and 7; on an RX 6700 XT that is 10% slower. |
| `RAPTOR_DELTA_MLA_PB=N` | GigaChat 4 and Raon-1 on Vulkan: prefill chunk in tokens (16-2048, default 1024). Smaller chunks leave more VRAM for experts and read prompts more slowly. |
| `RAPTOR_DELTA_MLA_CACHE_SLOTS=N` | GigaChat 4 and Raon-1 on Vulkan: cached experts per host-resident layer to aim for (default 24); whole layers move to host memory to make room. |
| `RAPTOR_NO_LINEAR_SNAP` | Qwen4, Nemotron-H, Dory, ZAYA1, GigaChat 4 and Raon-1: do not snapshot the linear state before the final assistant turn (disables prefix reuse between chat turns). |
| `RAPTOR_LINEAR_SNAP_MIN=N` | Qwen4, Nemotron-H, Dory, ZAYA1, GigaChat 4 and Raon-1: shortest prefix (tokens before the final turn) that gets that snapshot (default 256). Taking it splits the prefill, an extra pass over the weights (~0.15-0.2 s on a 12 GB card with host-resident experts) that only a later, longer turn pays back. |
| `RAPTOR_PARK_SEQS=N` | Qwen4, Nemotron, NemoChonk, Dory, ZAYA1, GigaChat 4 and Raon-1 (Vulkan): conversations kept in host memory (default 4, `0` off). A request that cannot continue the live sequence (an agent's title or summary call, another chat) first copies it (KV, indexer keys, DeltaNet state; ~90 MiB at 1.1K tokens, ~200 MiB at 7.8K) to host memory, and a later request that extends a parked conversation copies it back instead of evaluating its prompt again: an 8K-token agent conversation with a side request between turns took 0.55 s per turn instead of 7 s, same output. Least recently used ones go first. |
| `RAPTOR_PARK_MIN=N` | Shortest sequence worth parking (default 256 tokens, Nemotron 1024). |
| `RAPTOR_PARK_RESERVE_MB=N` | RAM that parked conversations leave free (default 2048). With less available, nothing new is parked and each request first drops parked ones, least recently used first. |
| `RAPTOR_SLOTS_MTP=0` | Disable native Qwen4 slot drafting and its extra per-slot buffers. Enabled by default with a native head; `RAPTOR_DISABLE_MTP` also disables it. Only an unconstrained lone text slot drafts. Row batching or interleaved hybrid prefill disables drafting for the remainder of that request. Solo generation is unchanged. |
| `RAPTOR_SLOTS_MTP_WARM=0` | Skip prompt-tail warm-up for slot drafting (at most 256 evaluated rows). Does not disable drafting. Parked snapshots do not retain drafter buffers. |
| `RAPTOR_QWEN4_SLOT_PREFIX=1` | Qwen4 on Vulkan: opt into slot-path prefix reuse. A finished slot's evaluated token history and sequence state share the host/GTT LRU (`RAPTOR_PARK_SEQS`) with solo entries. A later slot must extend that entire evaluated history by at least one token. A shared system prompt alone is not enough. A hit consumes the entry; in-flight slots do not share live state. Off by default. |
| `RAPTOR_SWA_POOL=0` | Vulkan and HIP: turn off the sliding-window KV ring pool for Gemma 3/4 (SWA layers then use the full paged pool). On by default; see `docs/DESIGN-swa-kv-pool.md`. |
| `RAPTOR_SWA_LEASES=N` | Number of SWA ring leases, i.e. concurrent sequences plus retained continuations (default 5, down to 2 when free VRAM is short, so that the rings do not cost context or push layers to host memory; further concurrent requests wait for a ring). Disk KV cache is off for models using the pool. |
| `RAPTOR_HIP_TRACE_LAYERS=1` | Debug: no decode graph capture, per-layer hidden-state checksums. |

### Profiling and debugging

| Variable | Meaning |
| :--- | :--- |
| `RAPTOR_VK_QMM_ANY_WIDTH` | Vulkan, Intel: `1` lets the driver pick the subgroup width of the tiled matmuls and uses them from 9 tokens up; `0` pins them to 32 lanes, where they run out of registers (integrated GPUs then skip them). Default `1` on integrated GPUs (Iris Xe: 976-token prompt 34 -> 95 tok/s, issue #9), `0` on Arc cards, which nobody has measured yet. No effect on the width on AMD and NVIDIA. |
| `RAPTOR_VK_DELTANET_SG16=1` | Vulkan, for Intel Arc / Xe testing: the DeltaNet kernels (Qwen3.5/3.6/4 linear-attention layers) use 16-lane clusters and are pinned to 16-lane subgroups where the driver allows it. RaptorLLM normally pins Intel to 32 lanes, and SIMD32 may run out of registers in these kernels on Xe. On an Iris Xe a 35-token prompt got 1-8% faster with it (two models, one run each) and decode did not change; more numbers are welcome. Output is the same either way (checked on AMD, where it runs at the native width). |
| `RAPTOR_VK_COPY_QUEUE=0` | Vulkan: do not open the second (async compute) queue used for bulk copies alongside the main queue (`RAPTOR_QWEN4_STAGE_OVERLAP`). Only opened on discrete GPUs (an integrated GPU would copy RAM to RAM). With it, every buffer is shared by both queue families. |
| `RAPTOR_COPYQ_GROUPS` | Vulkan copy queue: workgroups of the strided copy shader (default `3`, about 14 GB/s on an RX 6700 XT; `0` uses the driver's copy). At full PCIe speed (8+ workgroups or the driver copy, ~28 GB/s) the host reads slow the main queue's kernels about as much as the overlap saves. |
| `RAPTOR_GPU_PROFILE=1` | After `raptor-cli run` / `raptor-cli bench`, print GPU time per kernel (dispatches are serialized while profiling). `=grid` splits it per dispatch shape. |
| `RAPTOR_VK_PROF_RECORD=1` | Vulkan decode: every 64 tokens print the CPU time spent recording the command buffer versus submit + GPU + read-back, per token (with the split on, the first part is already running while recording continues). |
| `RAPTOR_MTP_PROFILE=1` | Print speculative decoding statistics and timings. |
| `RAPTOR_MTP_NOFILL=1` | Experiment: skip refilling the draft head's KV for accepted tokens. |
| `RAPTOR_VK_VALIDATION=1` | Enable the Vulkan validation layer (needs it installed). |

### Tests and benchmarks

`RAPTOR_TEST_MODEL`, `RAPTOR_HIP_TEST_MODEL` (model used by some ignored tests), `RAPTOR_BENCH_SHAPE` /
`RAPTOR_BENCH_TYPES` (matmul micro-benchmark shape `k,m,batch` and formats), `RAPTOR_TOK_MODEL` /
`RAPTOR_TOK_TEXT` (print token ids for comparisons with llama.cpp). See [DEVELOPMENT.md](DEVELOPMENT.md).
