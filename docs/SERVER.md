# RaptorLLM API server

`raptor-server` loads GGUF models on demand from a models directory and serves them over HTTP with
OpenAI- and Anthropic-compatible APIs. One native model is resident at a time; requests for
another model unload the current one (or, if it is idle, the power governor already did).

Split models (`name-00001-of-0000N.gguf`, as `llama-gguf-split` and many Hugging Face repositories make them) are
loaded like any other: keep all parts in one folder; the catalog lists the model once, under `name`, and reads the
parts as one file. Opening a later part, or a model with a part missing, is refused naming the part.

```bash
./target/release/raptor-server --models-dir ~/models --port 8090
```

All options and environment variables are listed in [CONFIGURATION.md](CONFIGURATION.md).
The 2.0 server retains temporary aliases for prior administrative routes,
environment variables, model-list metadata and the fleet header. Canonical
settings and headers take precedence when both are supplied. See the
[naming policy](NAMING.md) and [profile migration](DESKTOP.md#files-and-compatibility).

## Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/v1/models` | Models found in the models directory; `raptor.max_ctx` is the context the resident model is actually served with (clamped to free VRAM at load), `null` for the others; `raptor.modalities` lists the inputs it takes (`text`, `image`, `audio`) |
| `POST` | `/v1/chat/completions` | OpenAI chat (streaming, tools, JSON mode, reasoning) |
| `POST` | `/v1/completions` | OpenAI legacy completions (raw prompt, streaming) |
| `POST` | `/v1/embeddings` | L2-normalised mean-pooled embeddings |
| `POST` | `/v1/audio/transcriptions` | Speech to text with Whisper, Parakeet, Cohere Transcribe or Qwen3-ASR (multipart `file` or a raw body of up to 64 MB and 2 hours; WAV, MP3, FLAC, Ogg Vorbis / Opus, M4A / AAC, ALAC, WebM). Fields: `model` (`whisper-1` picks an installed Whisper), `language` (two-letter code, Whisper and Cohere Transcribe; detected when missing) and `response_format`: `json`, `text`, `verbose_json`, `srt` or `vtt`. Gemma 4 takes audio in chat messages instead |
| `POST` | `/v1/messages` | Anthropic Messages API (streaming, tools, thinking) |
| `POST` | `/v1/messages/count_tokens` | Anthropic token counting |
| `GET` | `/v1/raptor/status` | Loaded model, context size, KV format and pages, GPU / host telemetry |
| `GET` | `/v1/raptor/traces` | Up to 25,000 inference records for this OS account across CLI runs, builds and server sessions. Admin port only. Pass `?after=<last-row-id>&limit=500` for bounded incremental pages; `has_more` indicates another page. A null `after` means replace the previous snapshot, including when the cursor has expired. Without `limit` the compatibility default is 25,000. The `since` field is zero because records no longer expire by age. Fetches request background journal refresh and do not wait for a disk flush, so another process's recent entries may appear on a later poll. |
| `GET` | `/v1/raptor/deep-dive` | Active native model startup phases, available layer load measurements and expert cache counters. Returns `null` when idle. Admin port only. |
| `GET` | `/v1/raptor/events` | The same status as a server-sent event stream |
| `POST` | `/v1/raptor/models/{id}/load` | Load a model now |
| `POST` | `/v1/raptor/models/{id}/sleep` | Unload a model and release the GPU |
| `POST` | `/v1/raptor/settings` | Save the server-wide idle timeout with `{"sleep_idle_seconds":900}`. Values are capped at 86,400 seconds. Use `0` to disable idle unloading. |
| `DELETE` | `/v1/raptor/models/{id}` | Delete the model's `.gguf` file from disk (every part of a split model; exact id only; unloads it first; a projector or MTP head is a separate file). Only files inside a models folder |
| `POST` | `/v1/raptor/documents/estimate` | `{"model", "filename", "file_data"}`: the tokens an attached document adds, counted with the model's tokenizer (`tokens` is the text; a scanned PDF's page images are `images`, and `image_tokens` bounds what they cost from above), and the context it has to fit in (loaded model: the served context; otherwise an upper bound) |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/health` | Liveness check |
| `GET` | `/v1/raptor/hf/search?q=&sort=` | Hugging Face GGUF repositories (`sort`: `downloads`, `likes`, `trendingScore`, `lastModified`) |
| `GET` | `/v1/raptor/hf/files?repo=owner/name` | A repository's GGUF files: size, quantization, kind (`model`, `mmproj`, `split`), already downloaded |
| `GET` | `/v1/raptor/starter` | Two or three tested models chosen for this PC (`best`, `middle`, `light`) with repository, files, size and fit report; what the web page and `raptor-cli chat` offer when there is no model. Counts the memory the PC normally has free, not what a game holds right now (`vram_busy_bytes`). Needs no network |
| `GET` | `/v1/raptor/hf/fit?repo=owner/name` | How each model file would load here (VRAM/RAM split, KV cache, context; `&ctx=N`, default `--max-ctx`). Reads one file's header, not the weights; the other quantizations are estimated from it (`exact: false`) |
| `POST` | `/v1/raptor/hf/download` | `{"repo", "files": [paths]}`: queue a download into the models folder |
| `GET` | `/v1/raptor/hf/downloads` | Download jobs with progress; `POST .../downloads/{id}/cancel`, `POST .../downloads/{id}/resume` (a failed, cancelled or interrupted job again, from its partial files), `POST .../downloads/clear`. The list is kept in `.raptor-downloads.json` in the models folder: after a restart, jobs that were going show as `interrupted` and wait for Resume |
| `GET` | `/v1/raptor/chats` | List up to 200 live chats ordered by file modification time, plus deletion markers. Use `before` with the last live entry's `_history_cursor` for older chats and optional `limit` from 1 to 200. Cursors are position markers, not a frozen snapshot. |
| `GET` | `/v1/raptor/chats/{id}` | Read one saved chat or deletion marker; returns JSON `null` when it does not exist. |
| `PUT` | `/v1/raptor/attachments` | Store the request body; returns `{"id", "size"}` with the SHA-256 of the body as id. The 4 GiB store rejects new data when full rather than evicting saved attachments. `GET` / `DELETE /v1/raptor/attachments/{id}` read and explicitly remove it. Used by the desktop to keep chat attachments |

`--compat-port N` serves the same routes on a second port (handy for clients that expect a fixed
port; RaptorLLM does not implement Ollama's `/api/*` endpoints).

## Using it from clients

- **OpenAI SDKs, Open WebUI, Continue, aider, …**: base URL `http://127.0.0.1:8090/v1`, any API
  key (or the one set with `--api-key`).
- **Claude Code, OpenCode, Pi**: `raptor-cli connect claude|opencode|pi` (v0.15.0 and newer) writes their settings from the
  running server's models (`--model`, `--addr`, `--api-key`, `--context`, `--global`, `--dry-run`,
  `--remove`; see `raptor-cli connect --help`). For Claude Code it sets `ANTHROPIC_BASE_URL`,
  `ANTHROPIC_AUTH_TOKEN`, the model and its aliases, and `CLAUDE_CODE_MAX_CONTEXT_TOKENS` (without
  it Claude Code assumes a 1M context for unknown models). By hand:
  ```bash
  ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_AUTH_TOKEN=local \
    CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 claude --model Qwen3.5-4B-Q4_K_M
  ```
  Claude Code sends long system prompts and many tool definitions, so start `raptor-server` with a
  context large enough for them (`--max-ctx 32768` or more if VRAM allows). If a prompt does
  not fit, `/v1/messages` returns the standard `prompt is too long` error, which makes Claude Code
  compact the conversation.

OpenCode and Pi use the `raptor` provider key. On an explicit connect, an existing
`raptorllm` provider is copied to the new key only if the new key is absent. The
original provider and its settings remain untouched. `--remove` removes the
new key and, in OpenCode, its default selection; it leaves the older provider.

## Request features

**Cancellation and deadlines.** Native chat, text completion and Anthropic message requests accept the optional
`timeout_ms` field. It sets a relative deadline from request handling, not a GPU execution time limit. A native
timeout is returned as a typed `timeout` error; disconnecting a client requests cancellation. Checks are
cooperative: model loading, input preparation, image encoding and already-submitted GPU work can remain
uninterruptible until their current operation completes. In particular, the deadline is not a promise that the
HTTP response or GPU work ends at that instant. For bridged and fleet chat, cancellation or a deadline stops
the local forwarding future or closes the local stream and returns a typed error; it cannot guarantee the
upstream provider stops computing. Fleet chat is buffered and cannot preserve text it has not sent yet.
Stop latency, cleanup and both approved models still need runtime verification.

Batch trace `queue_wait_ms` measures enqueue to dequeue, excluding later model-load and setup time.
`active_slots` counts active and pending slots at admission. An OpenAI request with multiple choices shares
one trace, so its last choice admitted overwrites the earlier admission values. These are not per-choice metrics.
Responses to requests marked `x-raptor-source: chat` carry `x-raptor-trace-id`, the exact journal row ID,
including for streams; OpenAI completion IDs are separate. Native admission can record its load ID, numeric
allocation, backend and KV format. Cached model digests are included only when valid digest sidecars exist for
all shards, in order; collecting them does not read weights. Missing measurements stay null. Retained-history
totals cover at most 25,000 recorded requests, include errors, and report token coverage separately.

**Chat templates.** ChatML (Qwen, LFM), Llama 3 and the native Xing and Inkling formats use
built-in renderers. For every other model (Gemma, Phi, DeepSeek, GLM, Mistral, ...) the chat
template stored in the GGUF is rendered with minijinja (`raise_exception`, `strftime_now` and
Python string methods are available). If the template rejects a system message (Gemma 2), the
system text is merged into the first user turn; a template that does not compile or fails a
sample render falls back to a plain layout. The BOS token is left out of the rendered text when the
tokenizer adds it itself. Message content never becomes control tokens: special-token text typed
by a user (`<|im_end|>`, `</s>`, …) stays plain text. Tool definitions are still folded into the
messages by the server rather than passed as a `tools` template variable.

**Structured output.** `response_format: {"type": "json_object"}` forces a JSON object. With
`{"type": "json_schema", "json_schema": {"schema": {...}}}` the reply is constrained to the schema
(properties are emitted in declared order, only declared properties, `required` honoured). Supported:
`type` (also as a list), `enum`, `const`, `anyOf` / `oneOf`, `properties` / `required`, `items` with
`minItems` / `maxItems` (up to 64), local `$ref` (bounded depth) and `nullable`; keywords such as
`pattern`, `minLength` or numeric bounds are ignored, and an object schema without `properties` accepts
any JSON object. A schema using something else (`allOf`, an unknown `type`, a `$ref` that recurses
too deeply, ...) is rejected with a 400 naming the construct.

**Log-probabilities.** `logprobs: true` with `top_logprobs` (0-20) returns, per generated token, its
log-probability under the model's own distribution (before penalties and grammar masks) and the most likely
alternatives, in the OpenAI `choices[].logprobs.content` shape. With `stream: true` they arrive in separate chunks with an
empty `delta` and `logprobs.content`, sent as tokens are decoded (slightly ahead of the text a stop filter may
hold back; on single-slot models all of them come once decoding ends). Speculative decoding is off by default for such a
request. The experimental solo opt-in is described in [configuration](CONFIGURATION.md).

**Bridged models** (llama.cpp): `stream: true` is relayed live from llama-server's own SSE, token by token.

**Seed, `n`, images.** `seed` (chat and completions) makes sampled replies reproducible. `n` (1-16,
non-streaming only) returns several choices, run as concurrent requests with seeds `seed`, `seed + 1`,
...; `n > 1` with `stream` is rejected. Image parts in messages (`image_url`, `input_image`, Anthropic
`image`) get a 400 on native models instead of being dropped silently, except vision models (below); bridged models
still receive them.

**Images (Qwen3-VL, Qwen4, Gemma 3, Gemma 4, Muse Glimmer; native).** A decoder that has its vision `mmproj-*.gguf` in the same
directory is served by the native engine with image input (on by default; `--native-vision false` / `RAPTOR_NATIVE_VISION=0`
keeps such models on the llama-server bridge). The decoder runs on Vulkan, HIP or the CPU (`--backend`); the vision encoder runs
on Vulkan whichever decoder is chosen (0.2 s for 200 tokens, 0.7 s for 576, falls back to the CPU encoder when the GPU one cannot be set up; Muse Glimmer's
1.9B-parameter encoder takes ~1.1 s for a 286-token image and ~2.6 s for 512, ~1.5 s / ~3.6 s when the decoder has filled
VRAM and its weights stay in host memory, versus ~25 s / ~47 s on 12 CPU threads) and
its output is cached per image; the KV pages of a prompt with an image are cached as well (keyed by the picture's
content), so a conversation that keeps sending the same picture pays once. Images must be base64: OpenAI `image_url` / `input_image` with a `data:` URL, Anthropic `image` with a
`base64` source; remote URLs are refused (400) rather than fetched. PNG and JPEG, up to 8 images per request.
Each image is scaled (aspect ratio kept, sides multiples of 32; 48 for Gemma 4, 28 for Muse Glimmer) to at most `--vision-max-tokens` decoder tokens
(default 512), so latency is bounded; streaming, `n`, sampling and stop sequences work as for text. Image
requests skip MTP drafting. Output matches `llama-mtmd-cli` for greedy decoding on the same image.

The projector has to belong to the model's family (`qwen3vl_merger` for Qwen3-VL / Qwen4, `gemma4v` / `gemma4uv`
for Gemma 4, `gemma3` for Gemma 3, `muse-glimmer` / `muse-glimmer-1.5` for Muse Glimmer) and end in its embedding width, so several projectors can share a folder. One in
the model's own folder wins; otherwise a matching projector anywhere in the models folders is used (e.g. a shared
`gemma-mmproj/`), the one with the closest file name first. `mtp-<model>.gguf` heads are companion files too: they
are not listed as models.
Gemma 4 images keep their aspect ratio in 48-pixel blocks, between 70 tokens and `--vision-max-tokens`; Gemma 3
always uses 896 x 896 (256 tokens): a non-square image is scaled to fit and centred on a black canvas, as llama.cpp does
(the transformers processor stretches it instead).
On Gemma 3 and on Gemma 4 12B and larger the tokens of one image attend to each other in both directions, so an
image is prefilled as one batch and is capped at 256 tokens there. The Gemma 4 E2B / E4B and Gemma 3 encoders
run on Vulkan (Gemma 3: about 2 s per image, 55 s on the CPU); the Gemma 4 12B+ embedder has no transformer and runs
on the CPU in well under 0.1 s.

**Audio (Gemma 4 E2B, E4B, 12B; native).** The same `mmproj` carries an audio encoder: send OpenAI `input_audio`
parts (`{"type": "input_audio", "input_audio": {"data": <base64 file>, "format": "wav"}}`) in chat messages, in any
order with text and images. WAV (16-bit PCM or 32-bit float), MP3, FLAC, Ogg Vorbis, Opus (Ogg `.opus` or WebM:
voice notes, browser recordings; mono or stereo), AAC-LC (M4A / MP4 or raw ADTS), ALAC and WebM / MKV with Vorbis
(`format` `wav`, `mp3`, `flac`, `ogg`, `opus`, `aac`, `m4a`, `alac`, `webm`, ...; the container is recognised from the
content), any rate from 8 to 192 kHz, mono or multi-channel, resampled to 16 kHz with a band-limited sinc filter; up
to 300 s per clip. HE-AAC (SBR), multichannel Opus and other formats are a 400. Each 40 ms of
audio becomes one decoder token (11 s = 275 tokens), attending causally. E2B / E4B run a 12-block conformer on Vulkan
(about 0.3 s per 30 s of audio, 3.3 s on the CPU encoder, which is the fallback and what `--backend cpu` uses; clips
past 30 s are encoded in independent 30 s segments, as llama.cpp does); the 12B projects raw 40 ms frames on the CPU
(well under 0.1 s). Embeddings match llama.cpp (worst token cosine 0.9999 on a speech
clip) and greedy replies match llama-server. E4B transcribes speech word for word with a prompt like "Transcribe
this audio."; the 12B tends to comment on what it hears instead (llama-server does the same). The 26B-A4B and 31B
have no audio encoder (400).

**Documents (every model).** Chat messages can carry documents: OpenAI `file` parts
(`{"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,..."}}`), Responses-style
`input_file` parts, and Anthropic `document` blocks (`base64` or `text` sources). The server extracts their text and puts
it in the message as `<document name="...">...</document>`, so native and bridged models read it like typed text. PDF
(the text layer, with `[page N]` markers; a scanned PDF, which has none, is sent to a vision model as the image of each page, the first 8: JPEG scans pass through, Flate / LZW pixel data in gray, RGB, CMYK or indexed colour is re-encoded as PNG; CCITT fax, JBIG2 and JPEG 2000 scans are a 400 naming the format, and a model without image input is a 400 saying so); Word / Excel / PowerPoint (DOCX with
tables, XLSX as `[sheet NAME]` blocks of tab-separated rows with stored values, PPTX as `[slide N]` blocks with speaker
notes) and the OpenDocument equivalents (ODT, ODS, ODP); EPUB (chapters in reading order); RTF (code pages, Unicode);
HTML (converted to readable text); UTF-8 / UTF-16 text files (plain text, Markdown, CSV, JSON, source code...). Legacy
binary Office files (Word / Excel / PowerPoint 97-2003: `.doc` text with fields resolved and tables as tab-separated
rows, `.xls` as `[sheet NAME]` blocks, `.ppt` as `[slide N]` blocks with notes) are read too; Word 6 / Excel 5 files
and password-protected ones are a 400 saying so. Up to 32 MiB and 2 million characters per document, 16 per request;
uploaded file ids and URLs are refused. A 250-page PDF extracts in under a second; extracted text is cached per file, so
a conversation that resends it pays once. The document still has to fit the context window.

**Downloading models in Model Hub.** Search GGUF repositories on Hugging Face, review files and select a quantization.
For vision, download the corresponding projector separately. Files go to `<first models dir>/<owner>_<repo>/` (projectors renamed `mmproj-<model>-<quant>.gguf`), one download at
a time, resumable (`.part` files: Cancel then Resume continues where it stopped), checked against the SHA-256 Hugging
Face publishes, after a free-space check. A finished download rescans the models folders, so the model is in the menu
without a restart. A split GGUF (`-00001-of-0000N`) is one entry, and all its parts are downloaded. The server contacts huggingface.co
only for these requests; gated or private repositories need `HF_TOKEN` (or `~/.cache/huggingface/token`).

**Length.** Without `max_tokens`, generation runs until the model stops or the context is full.
A conversation longer than the context window is trimmed on the OpenAI routes: the system
message and as many recent whole turns as fit are kept, and room is left for the reply. The
Anthropic route rejects it instead (see above).

**Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty` and
`frequency_penalty` are supported; anything not set in the request comes from the model's preset
(see [CONFIGURATION.md](CONFIGURATION.md#model-presets)). `temperature: 0` is greedy decoding.

**Stop sequences.** `stop` (OpenAI) and `stop_sequences` (Anthropic) are matched anywhere in the
output, even inside a token, and are never included in the reply or the stream. Anthropic
responses report `stop_reason: "stop_sequence"` with the matched string. At most 16 stop sequences
of up to 256 bytes each (they are checked at every token); more is a 400.

**Reasoning models.** Thinking output is returned separately: `reasoning_content` on OpenAI
routes, `thinking` blocks on `/v1/messages`.
- OpenAI: `chat_template_kwargs: {"enable_thinking": true|false}` switches thinking on templates
  that support it; `reasoning_max_tokens: N` caps the reasoning length.
- Anthropic: `thinking: {"type": "enabled", "budget_tokens": N}` or `{"type": "disabled"}`.

**Tool calling.** OpenAI `tools` / `tool_calls` and Anthropic `tools` / `tool_use` are supported
in both streaming and non-streaming mode. While a reply is streamed, text is sent as it is
generated; tool calls follow when the model emits them. `tool_choice`:
- `"auto"` (default): the model decides.
- `"none"`: tools are left out of the prompt.
- `"required"` / `{"type": "any"}`: the reply is started as a tool call, the model picks the tool.
- a named function / tool: the reply is started as a call to that tool, so the model only writes
  the arguments.

Forcing works by pre-filling the start of the reply, so it applies when the reply begins with the
answer; when the template opens a reasoning block first, a "must call" instruction is used
instead. Templates that open `<think>` only on request (Qwen3.5 family) are rendered in
non-thinking mode for a forced call so the pre-fill applies, and a forced reply ends after its
first call (`</tool_call>`), which keeps thinking models from continuing into an answer. The
pre-fill stops at a token boundary of the model's own call text (for example `<tool_call>\n`, not
`<tool_call>\n<function=`), since cutting a token in half made models misspell the tool name.

**JSON mode.** `response_format: {"type": "json_object"}` (or `json_schema`) constrains decoding to
a valid JSON *object*; with `json_schema` the reply is constrained to the schema (see Structured output). With reasoning models the constraint
starts after the reasoning block.

**Cancellation.** Closing the connection cancels the generation (also when tools are in use).

**Concurrency.** Up to 8 requests for the same dense model (`llama` / `qwen2` / `qwen3` / `gemma3` architectures) are
batched into one forward pass per step (continuous batching). The same holds for the hybrid
models (LFM, Qwen3.5 / 3.8, Qwen4), each sequence needing extra VRAM for its
recurrent state (~150 MiB on a 27B model; on Qwen4 its own KV and indexer caches too, about 100 MiB at 2k tokens); a lone request keeps speculative decoding and prefix
reuse, and requests that queue up behind a running one are then decoded together (image requests on these models
always run alone, after the running batch). Xing and Inkling
run one request at a time; further requests queue.

**Errors.** OpenAI routes return `{"error": {"message", "type", "code"}}`, the Anthropic route
returns `{"type": "error", "error": {"type", "message"}}`. Request bodies may be up to 64 MB.

## Security

By default `raptor-server` listens on `127.0.0.1` and only accepts requests whose `Host` header is a
loopback address (protection against DNS rebinding); cross-origin browser requests are refused.

- `--api-key KEY` (or `RAPTOR_API_KEY`) requires `Authorization: Bearer KEY` or `x-api-key: KEY` on
  `/v1/*` and `/metrics`. Repeat the option to authorize several full-access keys.
- Binding a non-loopback address (`--host 0.0.0.0`) or setting `RAPTOR_ALLOW_REMOTE_HOST=1`
  accepts other `Host` headers and enables remote administration. Keep this port private.

### Guest access

For the native app's built-in LAN and HTTPS sharing and saved keys, see [desktop sharing](DESKTOP.md#share-the-inference-api). The following controls are for `raptor-server` and use session-only keys.

Use [API sharing](../README.md#command-line-and-api) to expose inference on a separate
port. We strongly recommend an API key and HTTPS when sharing online. With the main server bound to loopback,
set `RAPTOR_SHARE_KEYS` to one or more comma-separated keys and run `raptor-server --share-port 8091`.
For open access, omit the keys and explicitly pass `--share-open`. To allow direct connections
over a trusted network, add `--share-lan`.

Neither listener serves `/` or `/ui`. A protected guest listener authenticates every request first, returning 401 without a valid key and 404 for an authenticated request to either removed page. Guest keys use the same two authentication headers as
the main server and authorize model listing, completions, chat, embeddings, audio transcription, Messages
and token counting. Management, saved conversations, request traces, and metrics are unavailable.
Configure your proxy to preserve the public Host header and allow long-running requests. Browser requests
with an Origin must match the guest host and port. All guests share the same inference resources and model
catalog. For an internet deployment, configure request limits at the proxy.

Local administrators can use `GET /v1/raptor/sharing` for status and `POST /v1/raptor/sharing` for start, stop, add and
revoke actions. Status contains key names and IDs only. A protected share must retain at least one key.
To switch to open access, stop the share and explicitly restart it without a key.

## Monitoring

- `GET /v1/raptor/status`: the loaded model with its effective `max_ctx`, KV page count, KV format
  (`q8`, `q8-gtt`, `mla-f16`, …), prefix-cache counters, VRAM / GTT use, GPU power and
  temperature. While a reply is being generated it answers immediately with the last snapshot and
  `"generating": true`. During a model change, status and the event stream include `model_progress`
  with `id`, `operation` (`loading` or `unloading`), `stage`, `layers_done` and `layers_total`.
  A zero total means no layer count is available. The last layer can be followed by engine setup.
  The field disappears when the operation ends. Use residency to confirm success.
- `GET /metrics`: Prometheus counters (requests, generated tokens, prefix-cache hits) and GPU
  gauges.
- `raptor-cli top --addr 127.0.0.1:8090`: the same telemetry in the terminal as a full-screen dashboard (bars for VRAM, GTT,
  GPU load and RAM, a GPU-load history, the tokens per second of the last request, the loaded model's backend, KV format
  and allocated context, and every model with whether it is on the GPU, asleep in RAM or only on disk). `NO_COLOR`
  turns colours off; piped output prints plain frames. For an MoE model whose experts partly live in host memory it shows the VRAM expert cache: hit
  rate since load, MiB copied in from host memory (over PCIe on a discrete GPU), and MiB per generated token of the
  last request seen while watching. `/v1/raptor/status` has the same counters under `active.expert_cache` (`hits`,
  `misses`, `fill_bytes`; refreshed between requests). Qwen4 IQ4_XS on a 12 GB RX 6700 XT, short chat, warm cache:
  93% hits, ~25-35 MiB per token.

## Power management

The server unloads a model after 15 minutes of inactivity by default, including on battery power.
The timer starts when the model loads and restarts after each reply. Unloading frees GPU memory.
The next request reloads the model. Switching models or manually unloading can free memory sooner.

Change the idle timeout in **Settings → Runtime**. The server saves the value
in `.raptorllm-idle-seconds` in the base models folder. A positive `--sleep-idle-seconds` flag
overrides the saved value at startup.

## Other model sources

- **llama.cpp bridge.** Models whose architecture RaptorLLM does not implement natively are served by
  a `llama-server` child process started on demand (from `$LLAMA_CPP_DIR/build/bin`, default
  `~/llama.cpp`), configured from the preset file. Requests are forwarded with all their fields.
- **Fleet.** Requests with the header `x-raptor-tier: fleet` or a model name starting with `fleet:`
  are forwarded to a mergen fleet server (`MERGEN_SERVER_URL`,
  default `127.0.0.1:8088`).

Both bridges relay streaming requests live from the upstream server's own SSE stream, token by token.

## Running as a service

```bash
mkdir -p ~/.config/systemd/user
cp packaging/raptor-server.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now raptor-server.service
```

The unit runs `/usr/bin/raptor-server` on port 8090 (plus `--compat-port 11434`) and uses
`RAPTOR_MODELS_DIR` / the default models directory; edit its `ExecStart` line for other options.

## Failure handling

- **Lost GPU device.** If a request fails with a device-lost error (Vulkan `ERROR_DEVICE_LOST`, HIP
  launch failure / illegal address) after a driver reset, the running requests get the error, the model
  is unloaded and the next request reloads it on a fresh device, instead of every request failing until
  `raptor-server` restarts.
- **Sleep / unload.** Persisting the disk prefix cache (`RAPTOR_KV_CACHE_FILE`) and releasing the device
  run on a blocking thread, so other requests are served meanwhile; no model loads until the old one has
  released its VRAM.

## RaptorLLM chat and context controls

- POST `/v1/raptor/context` accepts `{"model":"exact-id","context":8192}`. Use 0 to restore the startup default. Nonzero values must be 2,048 to 262,144 and within the GGUF training window. Add `"preview":true` to return the native memory plan without saving or unloading anything. An applied change affects all users of this model. The server persists overrides by exact model ID.
- POST `/v1/raptor/chat/estimate` accepts a native text chat request without tools. It counts the template, special tokens and messages without loading weights. The response includes tokens, context, loaded, budget, effort, always and sampling. Only the main listener exposes these administration routes.
- Both native OpenAI chat and raw completions accept `"protect_context":true`. After native loading and media expansion, a full prompt returns HTTP 400. Otherwise the total reply cap is reduced to available space. The engine preserves its prior overflow behavior by default for existing clients. Protected reasoning budgets use at most three quarters of the available output, with additional space reserved for multi-token transitions where possible. The cap cannot guarantee a final answer. A non-native server determines its own behavior.
- Effort values are off, low, medium, high and xhigh. Omit effort for the template default. A positive `reasoning_max_tokens` is a cumulative allowance for supported native reasoning blocks. Use `max_tokens` or `max_completion_tokens` for the total. Raw API clients must request their own limits.

## Model selection and chat persistence

Use the exact ID from the current model list for load, sleep, context, Drive and delete operations. Models with colliding names receive a path-derived suffix. The base model folder remembers collisions in `.raptor-model-ids.json` so that removing one folder does not silently redirect a saved selection. A previously ambiguous name should be reselected. The server does not copy preferences to both files.

Local status includes each model's revision and number of parts. The desktop sends the selected revision in a quoted `If-Match` header on deletion. A stale selection or an ambiguous delete returns HTTP 409. Refresh the list before retrying. The revision is a cache invalidation key based on file metadata across all shards. Use a verified digest for content integrity.

Native prompts that opt into protection are counted using the loaded tokenizer. Anthropic Messages also fails closed if counting fails. Legacy OpenAI callers allowing trimming can read `timings.dropped_tokens` or `usage.prompt_tokens_details.dropped_tokens` when usage is requested. This counts input removed at prompt preparation. It excludes later context shifts.

The desktop keeps a server revision per conversation. A PUT includes the current revision and the same ID as the route. On conflict, refresh before editing again. The server replaces a deleted or expired chat with a small deletion marker containing ID, revision and deletion state only. Devices apply these markers before uploading offline work. The 200-chat limit counts only live conversations. Deletion markers persist to prevent restoration by a stale client.

Model downloads reserve destination space for remaining staged bytes and a 1 GiB margin. Nested remote folders have distinct local names. Completed files retain their original names until the entire job verifies. An interrupted replacement can leave resumable partial files. A synced journal records the replacement plan before any renames. Publication hides the old first shard first and exposes its replacement last. Startup and download retries roll back an unfinished plan under a directory lock. Conflicting files stop recovery and produce a warning. Keep the journal, partial files and backups until resolved. A crash after journal removal may leave spare backups. This protects against process interruption and assumes a working filesystem.

### Named calls with addressed messages

When a client explicitly selects a declared function on a model using the Atem tool dialect, the server recognizes the template's assistant generation header. It addresses the pending message to the function and starts the XML invocation. This also covers reasoning-off prompts that were initially addressed to the user. The parser receives the XML without the private header. Both chat routes preserve automatic selection and leave unfamiliar template endings alone. The header override accepts ASCII letters, numbers, dots, underscores and hyphens. It excludes reserved recipients and names that could change the header syntax. A forced call still requires the model to supply valid arguments.
