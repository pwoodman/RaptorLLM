> Historical browser-interface notes. Use the [native Rust desktop guide](DESKTOP.md) for current application builds, packages and checks.

# Chat controls verification

The December 26, 2026 Windows build is **RaptorLLM-Chat-Controls-Windows-x64.zip**. The archive includes the server, CLI, offline preview, notices and [feature register](FEATURE-GAPS.md). The package check matched both HTML pages against the executable and verified the ZIP. The test server used a separate base folder and port. No model preferences were written to the regular server.

## Real GGUF runs

Each test used 4,096 context tokens and a total reply cap of 64. The question asked for a one-digit answer to 2 + 3. High requested eight reasoning tokens. Off requested a direct answer. These are behavior checks, not quality or speed benchmarks.

| Model | Effort | Draft count | Actual prompt | Output including markers | Reasoning characters | Final answer characters |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B UD-IQ3_XXS | High | 165 | 165 | 18 | 26 | 1 |
| Muse Glimmer 1.5 30B UD-IQ3_XXS | Off | 168 | 168 | 1 | 0 | 1 |
| Qwen4 35B A3B UD-Q3_K_XL | High | 35 | 35 | 10 | 24 | 1 |
| Qwen4 35B A3B UD-Q3_K_XL | Off | 36 | 36 | 1 | 0 | 1 |

Both models rejected the intentionally oversized prompt with HTTP 400. Changing context to 8,192 unloaded the active model. The test restored each isolated configuration afterward. The native traces recorded the requested effort, reasoning allowance, loaded context, token counts and outcome.

To reproduce, start an isolated server with a separate models directory, pass the model library with `--extra-models-dir`, and run `python scripts/verify_chat_limits.py PORT MODEL_ID`. The script intentionally changes the context and unloads the tested model.

## Interface checks

Main Chat was exercised against the local browser fixture. The checks covered a 4K window, named preset, Low effort, 128-token reply and 32-token reasoning limits, streamed stats, edit, retry, stop, restoring a saved conversation across reload and blocking a draft that exceeded the window. Studio passed a JavaScript syntax check. Browser policy blocked the interactive Studio check. The two tested GGUFs do not cover every supported reasoning format or external bridge.

## Automated checks

| Suite | Passed |
| --- | ---: |
| Frontend | 22 |
| Engine library | 100 |
| Server library | 114 |
| Tokenizer library | 40 |
| Synthetic CPU and GPU comparisons | 22 |
| Folder and guest integration | 2 |
| Total | 300 |

The totals count each passing test once and exclude ignored tests. Three synthetic GPU tests initially failed. The corrected fixtures release mapped files before rewriting, allocate distinct recurrent state for each simulated chat and use a HIP-compatible DeltaNet state dimension. All 22 comparison tests then passed with their original numerical assertions.

The packaged build is a snapshot. Concurrent diagnostics work in the shared workspace continued after the package was compiled.
