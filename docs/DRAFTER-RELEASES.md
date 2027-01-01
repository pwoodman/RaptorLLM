# Maintaining Raptor Drive in RaptorLLM

[Browse the library](../drive/) · [Manage packs in the app](RAPTOR-DRIVE.md)

Engine tags use `v1.1.0` style names. Pack tags use `drafter-<model-id>-v<version>`. Each pack has its own release, history, test report and raw measurements. The Windows updater follows the latest engine release. The pack publisher always passes `--latest=false`. Compatible pack updates require no new engine build. A new runtime algorithm or format still needs engine support.

The 2.0.0 product candidate also reports engine and bundled Drive runtime version 2.0.0 from `drive/version.txt`. Catalog entries with `min_engine` at or below 2.0.0 pass the version threshold; entries above it do not. This does not override the independent target, format or pack validation checks, and does not change pack versions or catalog requirements. Existing v1 packs remain supported subject to those checks. Verification of the 2.0.0 candidate is pending.

For local target-generated training and held-out domain measurements, see [Train and evaluate a domain drafter](DRIVE-TRAINING.md). The tooling accepts v1 and v2 pack formats, while existing v1 releases remain valid. Do not add a v2 catalog entry until its exact pack and release measurements have been independently prepared and validated.

## One-command Windows preparation

From the repository root with the release CLI built, set `$model` to a GGUF or first shard and `$examples` to the original examples file. This example prepares a new local version. Choose a fresh version each time and use your GPU name.

```powershell
./scripts/New-Drafter.ps1 -Id qwen4-35b-a3b -Version 1.1.0 -Name "Qwen4 35B A3B" -Notes "Additional Rust examples." -Model $model -Gpu "RX 9060 XT" -Examples $examples
```

Use `-Pack` with a prebuilt .raptor file in place of `-Examples` to benchmark an existing pack. The helper creates the metadata, runs the tests and updates the catalog. It leaves publishing to the normal Git review process. Skip to **Generate and publish** after reviewing the results.

## Manual preparation

Keep a stable lowercase model ID for one architecture and tokenizer fingerprint. For a new target, give it a new ID. Use three numeric version components. Never replace a published pack or reuse its version. Start in the repository root with a built CLI and the target GGUF on disk. For the example below set `$model` to the full path of your approved file or first shard. Set `$examples` to a UTF-8 file of additional original examples. Omit that argument to use just the built-in corpus.

```powershell
$folder = "drive/models/qwen4-35b-a3b/1.1.0"
New-Item -ItemType Directory -Path $folder -ErrorAction Stop
cargo run --locked --release -p raptor-engine --example raptor_pack -- $model "$folder/pack.raptor" $examples
```

Copy the previous version's `details.json` into this folder and update its model display name, test date, tested engine version, minimum engine version and change notes. Use the first [Qwen record](../drive/models/qwen4-35b-a3b/1.0.0/details.json) as a template. The engine needs at least version 1.1.0 for independent downloads. Only include examples you can redistribute. Token tables can retain fragments of the training examples.

## Test that exact file

Close other GPU workloads. Choose the GPU and driver that actually ran the test. The command below requires native MTP for Qwen4. Omit `--require-mtp` for Muse. Every new Qwen measurement must report a positive native proposal count for each run. Only the original, unchanged Qwen 1.0.0 report predates this requirement. Both variants use the same release executable, weights, sampling settings and prompt. The tool verifies the pack hash reported by the CLI. It saves no prompts or generated text in the log.

```powershell
$cli = "target/release/raptor-cli.exe"
$driver = (Get-CimInstance Win32_VideoController | Where-Object Name -Like '*9060 XT*').DriverVersion
python scripts/gpu_bench.py --cli $cli --candidate-cli $cli --drive-pack "$folder/pack.raptor" --model $model --gpu "RX 9060 XT" --driver $driver --ctx 16384 --tokens 96 --workloads audit code copy --require-mtp --out "$folder/runs.jsonl"
```

Review the log and exit code. Missing or incomplete runs require another test. Catalog generation and publication both reject output differences or a failed exact-copy check. Keep failed experiments outside the release catalog. A high copy acceptance rate alone gives little evidence of better coding performance. Compare Rust and audit generation separately. Use the input rates and load times to distinguish inference from startup. The log contains GGUF filename, hardware information and hashes. Review it for private information before committing.

## Generate and publish

```powershell
python scripts/drafters.py
python scripts/drafters.py --check
python -m unittest scripts.test_drafters scripts.test_gpu_bench scripts.test_tune_placement
git diff -- drive
git status --short -- drive
```

The two archived 1.0.0 reports omit an obsolete environment variable from
the hardware help text. All measurement rows and benchmark settings are
unchanged. The Qwen validation exception is pinned to the edited report
and applies only to that version. The original reports remain in Git history.

The generator reads each version's `pack.raptor`, `details.json` and `runs.jsonl`. It creates the version report, model history, [catalog table](../drive/) and [app catalog](../drive/catalog.json). Review the new files as well as the diff. Commit the version folder and generated files together. Changes to those files on main trigger **Drafter catalog** in Actions. That workflow verifies the records and creates missing GitHub releases. The release notes link to each tag's raw data. Pull requests only validate.

If publishing fails, check the workflow log. Re-run **Drafter catalog** from main after fixing the cause. Existing matching assets are skipped. Never replace a file under a published tag. While a new release is uploading, the catalog can appear before its asset. A failed download leaves the user's existing pack in place.

The app checks GitHub only on request. It filters by engine compatibility, format, architecture and tokenizer fingerprint, then checks the selected SHA-256 against a fresh catalog and the downloaded bytes. It validates pack contents before switching. This relies on HTTPS and repository access controls. There is no separate signing key.
