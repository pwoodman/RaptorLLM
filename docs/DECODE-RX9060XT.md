# Single-request output speed on the RX 9060 XT

**The two models exceeded 2× on one high-overlap edit. Fresh generation remains below 2×.** The best use of the new switch is returning a largely unchanged file after a localized edit. It is experimental and off by default. Keep the ordinary path for conversational generation. For Qwen on this machine, the 10,240 MiB host budget is also worth using independently of block lookup.

## Controlled edit results

The task adds a specified docstring to a Python file or renames a function at its definition and call. Both require the full edited file. A already uses short prompt lookup on Muse and native multi-token prediction (MTP) on Qwen. B enables `RAPTOR_LOOKUP_BLOCK=256` on the same executable. Both variants generate one answer at a time, with a 16,384-token context, temperature zero, seed 42 and thinking off. The limit is 640 output tokens. Both models stopped naturally. Rates exclude prompt processing and startup.

| Model | KV | Edit | Output tokens | A tok/s | B tok/s | B / A |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Muse | Default | Add docstring | 440 | 85.35 | 213.00 | 2.50× |
| Qwen | Default | Add docstring | 465 | 92.20 | 288.05 | 3.12× |
| Muse | Default | Rename | 432 | 83.95 | 143.50 | 1.71× |
| Qwen | Default | Rename | 456 | 92.65 | 139.20 | 1.50× |
| Muse | Q8 | Add docstring | 440 | 89.10 | 212.45 | 2.38× |
| Qwen | Q8 | Add docstring | 465 | 96.95 | 326.40 | 3.37× |

For the default-cache docstring task, the wide proposals supplied 398/440 Muse output tokens and 430/465 Qwen output tokens. Every proposed token matched. The corresponding generation times fell from roughly 5.2 to 2.1 seconds on Muse and 5.0 to 1.6 seconds on Qwen. Median wall times for a fresh CLI process fell from 19.84 to 13.33 seconds and 28.90 to 19.02 seconds respectively. These wall times include startup noise, including one 22.7-second Qwen load.

The rename crosses two changes. Muse accepted 167/255 and 156/213 long proposals. Qwen accepted 180/255 and 167/232. For Qwen this triggered two checkpoint restores and replays. In both default-cache edit comparisons, Qwen used the 10,240 MiB host budget on both sides. Its cache slots per cached host layer fell from 121 to 115 with the larger verification buffer.

[Raw measurements and answer digests](DECODE-RX9060XT-20261226.csv) include each trial. The two models have different tokenizers. Compare ratios within each row. A visible output digest checks byte-for-byte agreement between variants. The harness independently compares the edited file to the expected result after normalizing line endings and trimming outside whitespace.

## What the existing models can do

The tests used the installed Unsloth Muse-Glimmer-1.5-30B UD-IQ3_XXS and both shards of Qwen4-35B-A3B UD-Q3_K_XL. Model revisions are listed in [GPU testing](GPU-TESTING.md). Qwen's MTP head loaded from its own first shard. No extra model, weight conversion, expert pruning or cache precision reduction was used. The [current Vulkan default](KV-COMPARISON.md) is Q4 KV. Every A/B pair has the same KV layout.

### Fresh text

The original release CLI produced these medians on the existing 96-token tests. The Qwen B runs changed only the host-visible expert budget from 14,500 to 10,240 MiB. Each cell contains two observations. The 2× column doubles the current default for each task.

| Model | Task | Default tok/s | 2× goal | With 10,240 MiB host budget |
| --- | --- | ---: | ---: | ---: |
| Muse | Rust tutorial | 23.05 | 46.10 | n/a |
| Muse | Production audit | 23.25 | 46.50 | n/a |
| Qwen | Rust tutorial | 74.15 | 148.30 | 81.35 |
| Qwen | Production audit | 66.50 | 133.00 | 77.30 |

The rebuilt CLI ran each fresh prompt once more with long lookup enabled. Muse reached 23.2 and 23.3 tokens/s. Qwen reached 78.9 and 68.1 at 10,240 MiB. All four answers matched their original digests and none triggered a wide verification. The new buffer still consumed VRAM and Qwen had 115 cache slots per cached layer. Leave long lookup off for these workloads. The individual retests cannot isolate a slowdown.

Qwen spent 1,067 of 1,217 ms in target verification on the tutorial and 1,230 of 1,409 ms on the audit. Even eliminating the draft time entirely would save only about 11% and 10% of total decode time respectively. Prioritize target-side expert traffic and accepted tokens per verification over speeding up the prediction head alone.

Muse accepted 0 of 3 short proposals on the tutorial and 3 of 6 on the audit. The 731-tensor GGUF uses 12,354,787,328 bytes for its transformer block tensors and output matrix combined, counting aligned tensor spans and excluding the input embedding table. With [AMD's 320 GB/s peak bandwidth](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9060xt.html?specs=1), one full read per token gives an optimistic 25.9 tokens/s. At 46.1 tokens/s that same read pattern would require about 570 GB/s. This estimate assumes perfect bandwidth utilization and ignores KV traffic and compute overhead. Small shader improvements alone are unlikely to close the gap. At the observed 43 ms per token, a verifier taking 80 ms would need to commit an average of 3.69 tokens per call to hit 46.1 tokens/s.

Qwen moved from 3 to 15 layers fully in VRAM, leaving 25 with host backing. The two configurations accepted the same 46/53 proposals on the tutorial and 45/53 on the audit, with matching output digests per prompt. The audit default ranged from 61.8 to 71.2 tokens/s, so the 16% median gain deserves a longer test. The host budget controls expert placement. On a different machine it can leave too little room for verification or force CPU work.

## How the experiment works

Set `RAPTOR_LOOKUP_BLOCK=256` before loading either model with Vulkan. The switch is off by default. Supported widths are 64, 128 and 256 rows including the current token. Clearing it restores the previous behavior. Ordinary short lookup on Muse and native MTP on Qwen remain available when a long match is absent.

* The [lookup code](../crates/raptor-engine/src/lookup.rs) finds a 16-token exact match to the current output suffix in the last 32K tokens of the prompt, excluding a 16-token margin at the end. It requires at least 63 following tokens. Only this request supplies draft text.
* The [generation loop](../crates/raptor-engine/src/engine/generate.rs) caps proposals to available context and remaining output. The target computes the greedy token for each position. The loop emits only the matching prefix and uses the target's correction at the first mismatch. A miss before half a block pauses long proposals for 32 output tokens. Sampling, images, grammar-constrained requests and logprobs do not use this path.
* [Muse](../crates/raptor-engine/src/vk_exec/load.rs) allocates wider verification outputs for its non-recurrent Vulkan path without a sliding-window pool. [Qwen](../crates/raptor-engine/src/qwen4_vk.rs) saves one recurrent checkpoint and the convolution history before each long block. When a proposal diverges, it restores the checkpoint and replays the accepted input prefix. This avoids allocating 255 recurrent snapshots. The cost of replay is visible when edits occur in the middle of the file.
* The wider logits buffer needs up to roughly 197–240 MiB for these models at 256 rows. This can reduce expert cache capacity. A large block also delays the next streamed chunk, even if the whole response finishes sooner. Keep this opt-in where prompt overlap is likely. The results here cover one request at a time and greedy decoding only.

## Research behind the choices

1. **Reuse long runs of unchanged text.** [SuffixDecoding, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7aea253ab34a773967f1e4cdea9e4fb-Paper-Conference.pdf) measured repeated agent workloads and ordinary single-turn tasks separately. Its Llama 3.1 8B comparison used a single H100 at batch one. The useful insight here is to spend more verification work where long continuations are predictable. [vLLM's implementation merged November 3, 2026](https://github.com/vllm-project/vllm/pull/60339) and its [current documentation](https://docs.vllm.ai/en/stable/features/speculative_decoding/suffix/) describe GPU suffix matching and draft trimming. This prototype uses a much simpler CPU lookup within a single request. The [llama.cpp n-gram methods](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) provide another implementation reference.
2. **Keep MoE verification cost visible.** [DraftExpert, July 2026 preprint](https://arxiv.org/html/2607.24434v1) measured two different MoEs on an RTX 4090 and a mobile NPU. Each extra row can bring in more distinct experts. Its trained draft experts fall outside this experiment. For Qwen, profile bytes transferred, distinct experts, draft time and replay time per **committed** token before increasing native MTP depth. Keep the original router's decisions.
3. **Investigate new text separately.** [Embedding-space probing, March 2026 preprint](https://arxiv.org/html/2603.17942v1) proposes model-only lookahead with mask embeddings and a verification tree. It reports gains against other lookahead methods on Llama and Qwen, without establishing a 2× gain here. An alternative is [Token Recycling, ACL 2025](https://aclanthology.org/2025.acl-long.338.pdf), which turns earlier candidate logits into possible continuations. Its roughly 2× greedy results used a single A100 and an autoregressive baseline. Muse already has prompt lookup, and neither paper measures these GGUFs on Vulkan. A bounded prototype for Muse would need branch-specific attention masks, positions and KV commit logic. First measure accepted tokens per millisecond including tree construction. Stop if it cannot reach 46 tokens/s with matching outputs across unseen prose and coding prompts.
4. **Prevent benchmark leakage.** A [llama.cpp issue](https://github.com/ggml-org/llama.cpp/issues/27852) describes proposal caches contaminated by earlier requests. Fresh CLI processes remove this confound. In an [April 2026 LocalLLaMA discussion](https://www.reddit.com/r/LocalLLaMA/comments/1sl48t7/), one user reported gains for repetitive frontend code and another saw little change. These reports are anecdotal. The local comparison against an already speculative baseline is the relevant evidence.

## Reproduction

Use a fresh shell on this GPU. Set `$muse` and `$qwen` to the installed Muse file and the first Qwen shard. The [benchmark](../scripts/gpu_bench.py) clears inherited RAPTOR variables in its children, runs the CLI serially, and records the CLI hash, generated tokens, placement, accepted drafts and full output digest. A missing long block in an edit comparison, wrong edit, differing answer or mismatched token count fails the benchmark. The Q8 MoE control uses an 8,192 MiB host budget in **both** arms. Only compare A and B within each row.

```powershell
cargo build --locked --release -p raptor-app --bin raptor-cli
python scripts/test_gpu_bench.py
$run = "target/decode-$(Get-Date -Format yyyyMMdd-HHmmss)"
$gpu = "RX 9060 XT"
python scripts/gpu_bench.py --gpu $gpu --model $muse --workloads code audit --out "$run/muse.jsonl"
python scripts/gpu_bench.py --gpu $gpu --model $qwen --workloads code audit --gtt 10240 --require-mtp --out "$run/qwen.jsonl"
$opts = @('--gpu', $gpu, '--tokens', '640', '--lookup-block', '256')
python scripts/gpu_bench.py @opts --model $muse --workloads header edit --out "$run/muse-edit.jsonl"
python scripts/gpu_bench.py @opts --model $qwen --workloads header edit --host-mib 10240 --require-mtp --out "$run/qwen-edit.jsonl"
python scripts/gpu_bench.py @opts --model $qwen --workloads header --host-mib 8192 --require-mtp --q8-kv --out "$run/qwen-q8.jsonl"
python scripts/gpu_bench.py @opts --model $muse --workloads header --q8-kv --out "$run/muse-q8.jsonl"
```

Use `--blocks 3` or more for tuning. The default in this study is one ABBA sequence per comparison. Some CPU compilation overlapped the Muse runs. The Windows desktop remained active. Loading and teardown vary substantially. The initial 96-token tests used the pre-change CLI. The edit comparisons use the rebuilt CLI for both arms. Earlier exploratory runs used different proposal boundaries and are excluded. For a paired fresh-text check, run the code and audit commands with new output paths and `--lookup-block 256`, replacing `--gtt` with `--host-mib` for Qwen.

### Correctness

The release engine suite passed 105 tests with 36 ignored. The Python harness passed five tests. A separate real-GGUF test on the 256-row Qwen verifier compared a partial acceptance followed by a different token against a clean evaluation of the retained prefix. Keeping 1, 128 or 255 rows produced zero maximum absolute difference on the reference top 16 logits in each case. This checks the checkpoint and replay path. Finite precision across batch shapes can still change close greedy decisions. Matching answers here cannot certify all prompts or sampling settings.

```powershell
cargo test --release --locked -p raptor-engine --lib -- --test-threads=1
$env:RAPTOR_QWEN4_TEST_MODEL = $qwen
$env:RAPTOR_QWEN4_GTT_EXPERTS_MB = "10240"
$env:RAPTOR_LOOKUP_BLOCK = "256"
cargo test --release --locked -p raptor-engine --lib block_rejection_restores_prefix -- --ignored --nocapture --test-threads=1
```
