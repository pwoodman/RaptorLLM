# Blood execution interfaces

The [Blood build](BLOOD.md) plans Vulkan execution in process. Native recorders bind the passes to device buffers. The [optional Windows executor](OFFICIAL-RUNTIME.md) uses the public llama.cpp API and its own Vulkan kernels.

## Shared calling conventions

- The [build script](../crates/raptor-engine/blood/build.rs) generates `raptor.h` beside the library in Cargo's build output. The Blood feature currently builds natively for Windows x64 and Linux x86-64 GNU. The header and Rust declarations belong to the same build. Rebuild the programs and library together after changing a record or export.
- Use C layout and the platform C calling convention. Counts and indices are 64-bit unless declared otherwise. A slice passes a pointer and element count. Independent mutable slices must be disjoint. Neither the device nor the library retains these pointers after return.
- Check the calling thread's Blood trap status immediately through [the shared bindings](../crates/raptor-engine/blood/lib.rs). Zero can be a successful result, including a graph with no staging copies.
- Only the native executor owns device resources. An executor can move between threads under exclusive ownership. Batch submissions remain synchronous at the call boundary. Vulkan copy and compute queues can overlap within a submission sequence.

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
```

Run the [native package checks](BLOOD.md#desktop-and-distribution) separately from graph tests.

## Diagnose a verification mismatch

Compare the native build against the previous binary with the [paired procedure](BLOOD.md#compare-two-packaged-blood-builds). Check the token digest, sampled or greedy policy, active backend, allocation, cached input length and stop reason. The [historical row investigation](DECODE-EXPERIMENTS.md#forced-prefix-comparison) involved the removed vendor runtime.
