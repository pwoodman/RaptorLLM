# Train and evaluate a domain drafter

This local experiment uses the target GGUF to produce its own training and development continuations. Each target gets its own pack. The old automatic drafter remains the control and the fallback. No model is downloaded, no generated actions run, and no catalog or installed preference changes.

## Run the workflow

Start in the repository root on Windows with Vulkan, the shader compiler on PATH and an idle GPU. Use a fresh worktree-local output directory. Build the desktop, CLI and server together using the [native build guide](DESKTOP.md). The additional build target is the training example.

```powershell
cargo build --locked --release -p raptor-app --example drive_train
python scripts/drive_training.py --out target/domain-study --models $muse $qwen --gpu "AMD Radeon RX 9060 XT" --driver $driver --tokens 96 --require-goal
```

Set the model variables to the approved Muse filename and the first Qwen shard after verifying all three files and sizes. Both Qwen shards must stay together. Set the driver variable to the installed version. Models run one at a time. The runner clears inherited engine overrides, disables external DFlash and requires Qwen's native head. It uses seed 42 for target draws and 16,384 context. Greedy is the default. Keep separate output directories for sampled runs with `--temperature` and never pool them with greedy observations.

With no models supplied, the script prepares the splits only. The built-in study combines the [training curriculum](../scripts/drive_curriculum.py) with [additional task families](../scripts/drive_families.txt) and excludes retired evaluation cases. Pass `--retired-test` with each prior test file when preparing a custom study. The goal flag returns exit code 2 if the completed study misses a threshold.

## Give each task family one split

Use `--tasks FILE` with a UTF-8 JSON array. Use only original or authorized text. Each record has an independent ID, a stable family, a domain and a prompt. Optional fields are `split`, `json`, `schema`, `expected_json` and `expected_text`. For example, one record might look like this.

```json
{
  "id": "agent-window-01",
  "domain": "agent",
  "family": "report-window-status",
  "prompt": "Reply in JSON with status open and count 3.",
  "json": true,
  "expected_json": {"status": "open", "count": 3}
}
```

- Domains are `code`, `agent`, `cli` and `website`. Use one family for all variants of a problem, including paraphrases, translations, renamed functions, related files and turns from one trajectory. Keep repository or task provenance together. A family belongs to one domain.
- By default the runner orders families within each domain by a stable seeded digest, reserves about 15% each for test and development, and uses the rest for training. At least three distinct families per domain are required. The allocation balances family counts. A family with many variants can change the number of prompts per split.
- To extend a study, pin every family to `train`, `dev` or `test` before the first run. Adding families can otherwise change membership. The runner checks IDs, normalized text, simple literal variants, family ownership and contradictory pins. It cannot infer semantic equivalence. Review the data against the built-in templates, past studies and each other before freezing it.
- A JSON schema uses the actual engine constraint. Expected values are used by the test scorer only. A JSON parse check without an expected value establishes syntax only. Include deterministic outcome checks where possible. Command execution, code execution and live browser control require separate isolated task harnesses.
- Pass one or more previous test files with repeated `--retired-test` arguments to reject matching IDs, families and normalized prompts. Do not tune on inspected test outcomes. Reserve new families for an independent claim. With seed 42 the bundled split contains 73 training families, 40 development families and 415 test families. Check the per-domain counts in `split/manifest.json` before comparing runs. For a larger campaign, start with 500 to 1,000 independent training tasks per domain, then measure the gain before increasing the budget. Keep at least 100 independent test families in each domain.

## What the engine learns

The [trainer](../crates/raptor-engine/src/raptor/domains.rs) combines the training partition with original embedded templates. It indexes suffixes of 2 to 16 tokens in dialect, domain and shared tables. Within a family, variants vote only for their common prefix. An uncertain continuation cuts the draft short. A candidate must keep support for the entire prefix at every depth. The conservative table requires eight tokens of context for a one-family match. The broader table can also try a single token from a shorter context within a domain or dialect. Each domain has its own budget of 5,600 rules, plus 1,600 shared rules. A 24,000-rule budget favors supported prefixes. The file limit is 4 MiB.

Development replay compares one to five proposed tokens per inferred domain. It counts misses at the first token, charges three points per rejected token and requires at least 75% of the five-token baseline's accepted tokens and reach. The trainer compares both tables for each domain, applies the retention check to the broader option and prefers it on a tie with no proposals. The selected tables and limits are frozen before the Rust runner opens the test file. Labels from the test set never choose a route. Replay estimates do not include all effects of live verification, grammar constraints or backoff.

Runtime routing uses prompt cues, unambiguous key/value hints, tool signatures, recent token repetitions and a lightweight code delimiter check. These are heuristics. They cannot resolve arbitrary source scopes or page state. The target still verifies each token. In JSON mode a disposable grammar state clips invalid proposals. Verification masks the target logits and advances the live grammar only on accepted tokens. Images, explicit thinking budgets and unsupported verifier paths still bypass this feature.

## Review a run

- `split/manifest.json` records family counts, seed and split digests. The split files themselves contain the prompts.
- Each model directory contains a pack, `frozen.json` with selection evidence and target settings, `results.jsonl` with test hashes and counters, and per-domain results in `scores.json` and `report.md`. `summary.json` consolidates completed models. Use `python scripts/drive_training.py --out target/domain-study --rescore` to verify the recorded hashes and rebuild the reports locally. Keep these local. A pack can preserve tokenized fragments of private examples.
- Each test prompt runs with Drive off, the original automatic pack and the frozen candidate in rotating order and with fresh KV. Token acceptance is accepted divided by proposed. Mean acceptance weights each reached prompt equally. Reach and accepted/output keep abstention visible. No proposals means undefined acceptance.
- Each model/domain needs at least 100 proposals, 20% reach, 90% token and mean acceptance, 75% of the control's accepted volume and hits, no output divergence and no failed outcome checks. A sustained result additionally needs 100 independent test families and one-sided 95% bootstrap lower bounds of 90% for both rates. Bootstrap samples whole families, including all their turns. Report task correctness and coverage of outcome checks separately. No speedup follows from these scores.

For an isolated CLI or desktop experiment, set `RAPTOR_DRIVE_DIR` in the launching process to the absolute path of the run's `candidates` directory. Each file is named for its target fingerprint. Keep the desktop preference on Automatic. Explicit saved choices have precedence. Restart without that environment variable to return to the standard automatic pack. These v2 files require a runtime with v2 support. The [release process](DRAFTER-RELEASES.md) accepts both formats, but an actual release still needs a validated pack and measurements.
