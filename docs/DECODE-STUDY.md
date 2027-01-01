# Checking throughput with speculation disabled

Use the [paired release benchmark](GPU-TESTING.md) to compare fresh single requests. Use this study to measure independent concurrent requests and longer generations. It uses the engine directly. It does not measure HTTP concurrency, queue latency, time to first token, or task success.

## Reproduce the study

Check the approved GGUF names and byte counts first. Set `$model` to one approved model path, using the first shard for Qwen with both files present. Select an idle adapter and keep other GPU runs stopped.

```powershell
cargo build --locked --release -p raptor-app --example decode_study
$env:RAPTOR_GPU = "9060"
python scripts/decode_study.py --exe target/release/examples/decode_study.exe --model $model --ctx 16384 --tokens 96 --long-tokens 256 --out target/study.json
```

Use a fresh report path for every run. Increase `--batches` from 100 to lengthen the audit input. Stay within the configured context. Only use the study on a trusted local build.

The script runs three fresh processes. The first decodes two messages separately with cleared KV, the second decodes the same messages in lockstep, and the third generates a longer audit. For dense models the paired path reserves both prompts before prefill to prevent chat template reuse. Hybrid slots own recurrent state and open sequentially. The diagnostic requires full output lengths, zero cached prompt tokens and zero MTP proposals. It hashes the generated token IDs in order. A disagreement fails the comparison. The JSON retains the underlying measurements for inspection.

The runner reserves the GPU across worktrees and clears engine overrides except for the GPU selector. A shared run reports aggregate throughput. Keep it separate from single-request generation speed.

## Inspect routed expert reuse

Set `RAPTOR_QWEN4_TRACE` to a fresh file for a separate plain Qwen CLI run of at least 32 decode steps. Clear the override before timing. For a 40-layer model run the following command.

```powershell
python scripts/expert_profile.py target/trace.txt --layers 40 --slots 60 --span 16
```

Use [offline Blood replay](EXPERT-REPLAY.md#offline-blood-replay) to run the same scoring calculation with the optional Blood executable. Each trace line starts with a layer index followed by the routed expert IDs. The script estimates reuse near a cache eviction boundary and prints one relative score per layer. It makes no placement changes.
