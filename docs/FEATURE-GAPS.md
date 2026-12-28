> Historical browser-interface notes. Use the [native Rust desktop guide](DESKTOP.md) for current application builds, packages and checks.

# RaptorLLM feature gap register

Reviewed 26 December 2026 against public product documentation and the RaptorLLM server, native generation paths, Model Hub, main Chat and Studio. The comparison covers local GGUF discovery, loading, inference and everyday chat. It measures feature coverage. It does not benchmark competitor performance.

## Sources and priorities

- [LM Studio presets](https://lmstudio.ai/docs/app/presets) covers saved prompts and sampling controls. [Context length](https://beta.lmstudio.ai/docs/python/model-info/get-context-length) describes checking the templated input against a loaded model. [Document chat](https://lmstudio.ai/docs/app/basics/rag) distinguishes full documents from retrieval.
- [Unsloth Studio updates](https://unsloth.ai/docs/new/changelog) documents context usage, generation timing, saved prompts, presets and tool output. The [local inference guide](https://unsloth.ai/docs/models/gemma-4) covers automatic parameter choices, editable context, templates and training.
- [Lemonade model management](https://lemonade-server.ai/docs/guide/app/models/) covers load-time context tuning, model configuration, pinning and routing. [Lemonade Chat](https://lemonade-server.ai/docs/guide/app/chat/) covers thinking, editing, usage, multiple conversations and tools.

Critical gaps can lose input or produce runaway generation. High gaps affect getting a usable answer or fitting a model on a machine. Medium gaps cause repeated manual work, obscure results or require a second UI for an everyday text task. Low priorities include specialization, convenience where a working route exists and features beyond local GGUF inference.

## Critical through medium

| Priority | Gap found | Implemented behavior and verification point |
| --- | --- | --- |
| Critical | Main Chat left output unbounded until the engine stopped | Main Chat sends a finite total limit, initially 2,048. Studio starts at 2,048 for new settings. Stop and an optional Chat timer cancel the request. Partial answers are marked. |
| Critical | Long prompts could be silently shortened by the native engine | Chat counts the rendered text with the GGUF tokenizer. Chat and Studio request a second check after loading. The server rejects an input that fills the window and caps generation to remaining space. The raw API retains its prior behavior unless opted in. |
| Critical | A fresh thinking block reset its allowance and could consume the entire answer | One cumulative reasoning budget per reply in solo and batched decoding. Recognized formats can force the transition to an answer. The total limit also applies to models without a recognized transition. |
| High | Main Chat had no effort control and Studio had a checkbox | Both views expose Off, Auto, Low, Medium, High and Extra high, with an optional numeric reasoning allowance. Template support determines what the model honors. |
| High | Context length was a process-wide startup choice | My models and Chat can change or reset the native context per model. Preferences persist on the host and a changed window unloads the active model. The next load uses it for the engine and default KV page count. |
| High | No way to judge memory cost or distinguish training, requested and served limits while configuring | Context shows all three, previews KV memory and placement with the native planner, and offers an estimated fit. The loaded window is authoritative. |
| High | No control over which old turns enter a long prompt | Choose a previous-turn count in Chat. Keep the system prompt, complete recent pairs and latest question. Earlier messages remain visible. The meter warns when reply space shrinks. |
| High | Missing system instructions and repetition controls in main Chat | Generation settings add a system prompt, repeat, presence and frequency penalties, stop sequences, temperature, top P, top K and min P. Empty sampling fields preserve server defaults. |
| Medium | Guesswork about the actual run and why it stopped | Per-answer input/output usage, first token latency, throughput and limit feedback when reported. Native trace details include requested effort and configured reasoning budget. No prompt or reasoning text is added to traces. |
| Medium | Re-entering parameters for different tasks or models | Browser-local per-model defaults, reset, named presets, deterministic seed input and JSON mode. Changing effort restores that level's automatic reasoning allowance. |
| Medium | Starting over to correct a question, retry or reuse a reply | Edit and resend from any user message, retry the last answer, and copy text. Earlier turns stay intact. |
| Medium | Main Chat lost all conversations on reload | Explicit local snapshots, search, reopen, delete and Markdown export. Reasoning and system prompts are omitted from these copies. Guests have no host history or management access. |
| Medium | Inference controls dropped across transports | Main Chat uses the same generation options for streaming and tunnel requests. The server forwards explicit reasoning budgets to upstream chat engines. Upstream enforcement depends on that engine. |

## Already available before this pass

| Area | Existing coverage |
| --- | --- |
| Discovery and storage | Curated and live GGUF listings, split downloads, resume, multiple local folders, companion files, load and unload |
| Resource management | VRAM-aware loading, KV cache, prefix reuse, idle sleep, GPU selection, runtime metrics and benchmark export |
| Developer workflows | OpenAI and Anthropic interfaces, tool calls, JSON schemas, embeddings, streaming and API keys |
| Rich chat | Studio has server history, document extraction, image and audio input for supported models, and model deletion. Main Chat links to Studio. |
| Access | Separate guest listener, revocable keys and restricted routes |

## Lower priority and separate product work

| Priority | Remaining difference | Reason |
| --- | --- | --- |
| Low | Preset import, publishing, sharing and a visual template editor | Local named presets cover reuse. External templates and distribution need provenance handling. |
| Low | Pin an individual model across idle timeouts and switch registered runtime variants | Global idle sleep can already be disabled. The native executor currently hosts one active model. |
| Low | Parallel chat panes and side-by-side comparisons | Users can switch saved copies or open separate tabs. |
| Low | Automatic long-document retrieval with citations | Studio already extracts supported documents. Retrieval needs indexing, source tracking and evaluation. |
| Low | Integrated MCP client, browsing and code execution | The API already produces tool calls. Running tools locally needs an explicit permission and isolation model. |
| Low | Multi-model routers, training, dataset preparation and safetensors workflows | These require new backend workflows beyond this local GGUF runner. |

## Limits to verify per model

- A requested window may exceed available memory. A fit preview does not allocate weights and may be unavailable for unusual architectures.
- A model may ignore effort or always reason. The native governor recognizes specific opening and closing markers. Output caps count every generated token, including headers and closing markers. Very short limits may still leave no useful answer.
- The draft counter is for native text chat. Media is checked after expansion at send time. Guest chat cannot call the administrative estimator. Bridge and fleet behavior depends on their own servers.
- Explicitly saving a preset stores its system prompt in browser storage. Chat snapshots are browser-local, separate from Studio history. A timer stops the client request and cannot guarantee immediate termination of upstream processing.
