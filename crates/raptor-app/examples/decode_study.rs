//! Measure one loaded Vulkan target with no speculation. Each row uses its own sequence.
use anyhow::{ensure, Result};
use clap::Parser;
use raptor_engine::{BackendKind, DraftChoice, EngineOptions, GenRequest, NativeEngine, SamplerParams};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// JSON array of input messages. Never executed or included in the report.
    #[arg(long)]
    prompts: PathBuf,
    #[arg(long, default_value_t = 256)]
    tokens: usize,
    #[arg(long, default_value_t = 16384)]
    ctx: usize,
    /// Rows to decode together, or 1 for the ordinary solo path.
    #[arg(long, default_value_t = 1)]
    rows: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let prompts: Vec<String> = serde_json::from_slice(&std::fs::read(&args.prompts)?)?;
    ensure!(args.rows > 0 && args.rows <= 8 && !prompts.is_empty() && prompts.len().is_multiple_of(args.rows));
    ensure!(args.tokens >= 2 && args.tokens < args.ctx);
    std::env::set_var("RAPTOR_DISABLE_MTP", "1");
    std::env::set_var("RAPTOR_DRAFT", "off");
    for key in ["RAPTOR_SELF_DRAFT", "RAPTOR_PROMPT_LOOKUP", "RAPTOR_DFLASH", "RAPTOR_ZAYA_DRAFT"] {
        std::env::set_var(key, "0");
    }
    for key in ["RAPTOR_MTP_FROM", "RAPTOR_DRAFT_MODEL"] {
        std::env::remove_var(key);
    }
    let mut eng = NativeEngine::load_with_draft(
        &args.model,
        EngineOptions {
            backend: BackendKind::Vulkan,
            max_ctx: args.ctx,
            kv_pages: 128,
        },
        DraftChoice::Off,
    )?;
    ensure!(eng.backend_name().to_lowercase().contains("vulkan"));
    println!(
        "{}",
        json!({"model":args.model.file_name().unwrap().to_string_lossy(),"backend":eng.backend_name(),
        "kv":eng.kv_format(),"ctx":args.ctx,"tokens":args.tokens,"rows":args.rows})
    );
    for group in prompts.chunks(args.rows) {
        let mut requests = Vec::new();
        let mut lengths = Vec::new();
        for text in group {
            let chat = raptor_server::oneshot::chat_prompt(&eng.tokenizer, &eng.cfg.arch, text, false);
            let body = chat.map_or_else(|| text.clone(), |c| c.prompt);
            let n = eng.tokenizer.encode(&body, true, true).len();
            ensure!(n + args.tokens < args.ctx);
            lengths.push(n);
            requests.push(GenRequest {
                control: Default::default(),
                prompt: body.into(),
                parse_special: true,
                max_tokens: args.tokens,
                sampler: SamplerParams {
                    temperature: 0.0,
                    seed: 42,
                    repeat_penalty: 1.0,
                    ..Default::default()
                },
                stop: vec![],
                json_mode: false,
                json_schema: None,
                logprobs: None,
                thinking: None,
                images: vec![],
                numbered_lookup_sources: Vec::new(),
            });
        }
        eng.clear_kv();
        let (results, seconds) = if args.rows == 1 {
            let res = eng.benchmark_generation(&requests[0], None, false)?;
            let elapsed = res.timings.predicted_ms / 1000.0;
            (vec![res], elapsed)
        } else {
            ensure!(eng.supports_multi_slot());
            // Reserve all dense prompts before inserting any chat prefix into the
            // radix cache. A partial prefill can change floating-point reductions.
            // Hybrid models require exclusive access to the recurrent state.
            let mut slots = if eng.chunked_prefill_exclusive() {
                requests.into_iter().map(|r| eng.open_slot(r)).collect::<Result<Vec<_>, _>>()?
            } else {
                let pending = requests
                    .into_iter()
                    .map(|r| eng.begin_slot_chunked(r))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut slots = Vec::new();
                let chunk = eng.prefill_chunk_hint().max(1);
                for mut p in pending {
                    while !eng.advance_prefill(&mut p, chunk)? {}
                    slots.push(eng.finish_slot(p)?);
                }
                slots
            };
            let start = Instant::now();
            for _ in 0..args.tokens {
                if eng.step_slots(&mut slots, |_, _, _| true)?.into_iter().all(|done| done) {
                    break;
                }
            }
            let elapsed = start.elapsed().as_secs_f64();
            (slots.into_iter().map(|slot| eng.close_slot(slot)).collect(), elapsed)
        };
        let mut hashes = Vec::new();
        for (r, n) in results.iter().zip(&lengths) {
            ensure!(
                r.timings.cache_n == 0 && r.timings.mtp_drafted == 0 && r.timings.prompt_n == *n,
                "unexpected timing {:?}",
                r.timings
            );
            ensure!(r.tokens.len() == args.tokens, "generation stopped at {} tokens", r.tokens.len());
            let mut h = Sha256::new();
            for id in &r.tokens {
                h.update(id.to_le_bytes());
            }
            hashes.push(format!("{:x}", h.finalize()));
        }
        let mut layers = Vec::new();
        let totals = eng.expert_cache_snapshot(&mut layers);
        println!(
            "{}",
            json!({"token_hashes":hashes, "prompt_lengths":lengths, "seconds":seconds,
            "aggregate_tps":(args.rows*args.tokens) as f64/seconds,
            "cached_tokens":results.iter().map(|r|r.timings.cache_n).collect::<Vec<_>>(), "prompt_ms":results.iter().map(|r|r.timings.prompt_ms).sum::<f64>(),
            "cumulative_cache":totals,"layers":layers})
        );
    }
    Ok(())
}
