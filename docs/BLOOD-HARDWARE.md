# Blood execution interfaces

The [Blood build](BLOOD.md) uses two interfaces. A vendor executor passes Blood a table of in-process HIP or CUDA operations. A Vulkan executor asks Blood to produce a schedule and binds the resulting passes to device buffers in the Rust recorder. Both run in the process that loaded the model.

## Shared calling conventions

- The [build script](../crates/raptor-engine/blood/build.rs) generates `raptor.h` beside the library in Cargo's build output. The Blood feature currently builds natively for Windows x64 and Linux x86-64 GNU. The header and Rust declarations belong to the same build. Rebuild the programs and library together after changing a record or export.
- Use C layout and the platform C calling convention. Counts and indices are 64-bit unless declared otherwise. A slice passes a pointer and element count. Independent mutable slices must be disjoint. Neither the device nor the library retains these pointers after return.
- Check the calling thread's Blood trap status immediately through [the shared bindings](../crates/raptor-engine/blood/lib.rs). Zero can be a successful result, including a graph with no staging copies.
- Only the native executor owns device resources. An executor can move between threads under exclusive ownership. Batch submissions remain synchronous at the call boundary. Vulkan copy and compute queues can overlap within a submission sequence.

## Vendor execution

[The loader](../crates/raptor-engine/src/llama.rs) verifies `rll_abi() == 2` and binds symbols from the selected [bridge](../crates/raptor-engine/llama/bridge.cpp). Only one vendor runtime may load per process. The library mapping outlives its handles. `rll_open` takes local filenames, vendor and optional PCI address, signed context size, vocabulary size and proposal depth. It returns one exclusive handle plus model, context and compute bytes for each of target and draft. Close that handle exactly once with `rll_close`. Check actual resident dedicated and shared memory separately.

[Blood](../crates/raptor-engine/blood/vendor.blood) borrows the following `Vendor` fields in order. Function pointers, opaque pointers and counts each occupy one 64-bit word. Only trusted native code may construct this table.

| Fields | Meaning |
| --- | --- |
| `handle`, `decode` | Live engine and required `rll_decode` address |
| `greedy` | Optional `rll_greedy` address. Zero disables device selection. |
| `propose`, `shortlist` | Required `rll_propose` and optional `rll_shortlist` addresses |
| `poll`, `request` | Nonthrowing control probe and optional borrowed request. A null request skips polling. |
| `context`, `vocab`, `depth` | Loaded context capacity, vocabulary width and maximum proposals excluding the anchor |

### Dispatch and outputs

| Export | Operations and result |
| --- | --- |
| `raptor_vendor_forward` | Check the full span first. Poll control before each chunk of at most 512 IDs. Request one native output row per chunk. Pass null for the destination except when downloading final logits into a vocabulary-sized float slice. Return zero on success. |
| `raptor_vendor_propose` | Disable a shortlist when the anchor leaves its range. Reserve the full 16-position DFlash2 block even for partial proposals. Poll before execution. Return the proposal count, bounded by depth, capacity and 15. Zero means no proposals. |
| `raptor_vendor_verify` | Verify one anchor plus drafts. Select device reduction only for greedy decoding without repeat, frequency or presence penalties and with a valid device entry point. Return a positive count for reduced IDs. A trimmed result includes the first mismatch or the bonus row on a complete match. Zero means logits are available in the supplied float buffer or via `rll_rows`. |

Native calls return before output slices are consumed. `rll_rows` lends contiguous mutable scores after a multi-row decode with every row requested. Sample them before the next call on the handle. No pointer can survive a subsequent bridge operation. A device error ends the current attempt. Retrying the decode would advance the sequence twice.

| Dispatch status | Meaning |
| --- | --- |
| −1 | Bridge failure. Read the thread-local `rll_error` before another operation. |
| −2 | Invalid position, capacity, row count or output dimensions |
| −3, −4 | Request cancelled or deadline exceeded |
| −5, −6 | Out-of-vocabulary greedy ID or proposal count beyond the supplied capacity |

### Remaining native work

The bridge still initializes llama.cpp, maintains the contiguous sequence and paired history, accepts speculative prefixes and trims target and draft KV. It also submits llama.cpp model graphs, injects features and invokes the upstream DFlash2 proposal machinery. The corresponding kernels, graph capture and allocations use ggml. Removing this dependency requires equivalent model graphs and paired state semantics. The Windows [HIP placement patch](../crates/raptor-engine/llama/hip-placement.patch) still groups draft weights at 64 MiB by default. Keep the disabled control and override behavior described in [vendor controls](BLOOD.md#vendor-verification-controls).

## Vulkan execution

### Qwen4

[The Qwen4 planner](../crates/raptor-engine/blood/qwen_graph.blood) consumes the live layer descriptors from [the recorder adapter](../crates/raptor-engine/src/qwen4_vk/graph.rs). Refresh these descriptors after a cache loan, replan or slot swap. The executor retains the storage for inputs, passes and ordered staging indices. One call to `raptor_qwen_graph` schedules the whole chunk. A one-row MTP prediction uses a separate one-layer plan for its routed experts.

For consecutive rows, `raptor_qwen_attention` computes the sparse threshold, completed pools and stride, and chooses dense prefill or split-K once per chunk. The recorder also uses this plan for single-row MTP attention. Independent slots retain individual attention state. After rejection, `raptor_qwen_rollback` chooses the checkpoint slot, replay count, PLE history to preserve and suffix copy offset. The recorder performs the actual copies and replay. Invalid geometry fails before the caller consumes a plan.

The return value counts ordered staging entries. A value of `UINT64_MAX` rejects the request. Read one pass per input layer, in order. The state index counts layers of the same mixer family, independent of the other family's index. Mixer codes 0 through 3 mean linear single-sequence, independent slots, per-row snapshots and one pre-block checkpoint respectively. Codes 4 and 5 mean full attention for one sequence and independent slots.

The pass also controls early splits, final FFN elimination, grouped expert matmuls, host staging, cache use, shared-expert fusion, fill overlap and cache seeding. The [native recorder](../crates/raptor-engine/src/qwen4_vk.rs) owns Vulkan dispatches, barriers, copies and timeline points. For staging entry `k`, use set `k % 2`. Wait for its copy signal before reading the set and signal `base + k + 1` when it is free. Copy `k + 2` waits for that signal. There is no transfer for a skipped final FFN. CPU expert computation is distinct from GPU reads of host-resident experts.

`raptor_qwen_verify` returns 0 to decline unsupported widths, 1 for per-row snapshots and 2 for a wider greedy block that replays the accepted prefix on rejection. The recorder allocates snapshots and handles allocation failure, performs the rollback copies, updates PLE history and runs any replay. GPU top-k selection and weighted expert arithmetic remain in the existing kernels.

### Generic dense and MoE models

[The Vulkan planner](../crates/raptor-engine/blood/vulkan.blood) receives tensor dimensions, the available byte budget, memory margin, ring limit, device class and configured capacities through [the shape adapter](../crates/raptor-engine/src/vk_exec/graph.rs). `raptor_vk_scratch` returns false on invalid or overflowing dimensions. Its output sizes count 32-bit words. [The allocator](../crates/raptor-engine/src/vk_exec/load.rs) applies a 16-byte minimum for empty descriptor placeholders. Activation sizes are distinct from model weights, KV storage, driver reservations and host buffers.

`raptor_vk_tail` returns the number of rows that require the final FFN. Zero skips it, one computes just the last row, and the full batch preserves all residuals. A nonzero split is the first layer after the early submission. The [executor](../crates/raptor-engine/src/vk_exec.rs) still records model-specific projections, attention, FFNs and device reads. Rust also owns native allocation failures and queue cancellation.

## Verification

Use [the build prerequisites](BLOOD.md#build-on-windows-x64) and an isolated empty model directory. The following CPU-only filters exercise schedules and ABI calls without loading weights.

```powershell
cargo test --locked --release -p raptor-engine --features blood --lib qwen4_vk::graph::tests -- --test-threads=1
cargo test --locked --release -p raptor-engine --features blood --lib vk_exec::graph:: -- --test-threads=1
cargo test --locked --release -p raptor-engine --features blood --lib llama::tests -- --test-threads=1
```

Use [the synthetic device tests](BLOOD.md#check-each-vendor-independently) separately on each vendor. Compare sampled and greedy generation, cancellation and retry, prefix restoration and allocation controls. A passing schedule comparison cannot establish numerical parity across different kernel shapes.

## Diagnose a verification mismatch

The [row diagnostic](../scripts/diagnose_llama_rows.py) compares HIP or CUDA target logits using the [code prompt](../scripts/gpu_bench.py) and the [reference tokenizer example](../crates/raptor-tok/examples/verify_prompt.rs). It uses the CLI's single-message Muse format with reasoning disabled. Run on Windows with NumPy installed. Set `$library` to the matching vendor's bridge DLL, `$muse` to the directory containing the approved UD-IQ3_XXS target and `$draft` to the approved companion filename with its full path. Use fresh output filenames.

```powershell
cargo build --locked -p raptor-tok --example verify_prompt
python -m unittest scripts.test_diagnose_llama_rows
$renderer = "target/debug/examples/verify_prompt.exe"
python scripts/diagnose_llama_rows.py --vendor hip --library $library --prompt-helper $renderer --muse-dir $muse --out target/solo-rows.json
python scripts/diagnose_llama_rows.py --vendor hip --library $library --prompt-helper $renderer --muse-dir $muse --draft $draft --out target/paired-rows.json
```

The [isolation helper](../scripts/validate_windows.py) checks model names and sizes and verifies the draft hash before loading. The diagnostic reserves the GPU, checks idle state, opens one context at 16,384 tokens and generates a 96-token greedy reference for each width. Use `--vendor cuda` with a CUDA library on NVIDIA. A paired context maintains the draft state but never proposes tokens in this comparison.

After serial decoding, the probe replaces blocks from the end toward the prompt so each block starts with serial KV. Each row sees exactly the same prior token IDs as the reference. The first prediction comes from prompt prefill. Indices 1 through 95 compare the remaining predictions. A short final block may include one extra input to maintain the requested width. The report records the actual row count, winning IDs, their score gaps in each execution, the reference top-two margin, maximum absolute error and RMS error over the vocabulary. Match the serial token hash to the CLI control before interpreting disagreements. Kernel arithmetic and accumulated within-block state can both affect the scores. This experiment isolates a batch-width effect without replaying the adaptive proposal sequence.
