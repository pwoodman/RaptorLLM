//! Offline driver for scripts/drive_training.py. No generated text is executed.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use raptor_engine::{
    raptor::{Pack, Target, Trace},
    DraftChoice, EngineOptions, GenRequest, NativeEngine, SamplerParams,
};
use raptor_gguf::GgufFile;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    split: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 96)]
    tokens: usize,
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
}

fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    fs::File::create_new(path)?.write_all(bytes)?;
    Ok(())
}

fn field<'a>(row: &'a Value, key: &str) -> Result<&'a str> {
    row[key].as_str().filter(|v| !v.is_empty()).context("missing text field")
}

fn request(eng: &NativeEngine, row: &Value, args: &Args) -> Result<GenRequest> {
    let text = field(row, "prompt")?;
    let chat = raptor_server::oneshot::chat_prompt(&eng.tokenizer, &eng.cfg.arch, text, false);
    let schema = row.get("schema").cloned();
    if let Some(ref value) = schema {
        raptor_tok::SchemaGrammar::new(value).map_err(anyhow::Error::msg)?;
    }
    Ok(GenRequest {
        control: Default::default(),
        prompt: chat.map_or_else(|| text.to_string(), |c| c.prompt).into(),
        parse_special: true,
        max_tokens: args.tokens,
        sampler: SamplerParams {
            temperature: args.temperature,
            seed: 42,
            ..Default::default()
        },
        stop: vec![],
        json_mode: schema.is_some() || row["json"] == true,
        json_schema: schema.map(Into::into),
        logprobs: None,
        thinking: None,
        images: vec![],
        numbered_lookup_sources: Vec::new(),
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!((8..=2048).contains(&args.tokens) && args.temperature.is_finite() && args.temperature >= 0.);
    fs::create_dir(&args.out)?;
    let mut eng = NativeEngine::load_with_draft(
        &args.model,
        EngineOptions {
            max_ctx: 16384,
            kv_pages: 128,
            ..Default::default()
        },
        DraftChoice::Off,
    )?;
    ensure!(eng.raptor_status().is_some(), "Drive unavailable");
    ensure!(eng.cfg.arch != "qwen4exp" || eng.has_mtp(), "native MTP unavailable");
    let target = Target::identify(&GgufFile::open(&args.model)?, &eng.tokenizer);
    let old = Pack::train(target.clone(), &eng.tokenizer, "").map_err(anyhow::Error::msg)?;
    let baseline = serde_json::to_vec(&old)?;
    let manifest: Value = serde_json::from_slice(&fs::read(args.split.join("manifest.json"))?)?;
    let mut seen = HashMap::new();
    let mut read = |name: &'static str| -> Result<Vec<Value>> {
        let bytes = fs::read(args.split.join(format!("{name}.json")))?;
        ensure!(manifest["sha256"][name] == hash(&bytes), "split changed: {name}");
        let rows: Vec<Value> = serde_json::from_slice(&bytes)?;
        ensure!(!rows.is_empty());
        for row in &rows {
            for key in ["family", "prompt"] {
                let value = field(row, key)?.to_lowercase().split_whitespace().collect::<String>();
                ensure!(*seen.entry((key, value)).or_insert(name) == name, "overlap at {name}");
            }
        }
        Ok(rows)
    };
    let mut collect = |rows: Vec<Value>| -> Result<Vec<Trace>> {
        let mut traces = Vec::new();
        for row in rows {
            let req = request(&eng, &row, &args)?;
            let n = eng.tokenizer.encode(&req.prompt, true, true).len();
            ensure!(n + req.max_tokens <= eng.max_ctx(), "prompt too long");
            let result = eng.benchmark_generation(&req, None, false)?;
            ensure!(
                result.timings.cache_n == 0 && n == result.timings.prompt_n && !result.tokens.is_empty(),
                "empty or truncated trace"
            );
            traces.push(Trace {
                family: field(&row, "family")?.into(),
                domain: field(&row, "domain")?.into(),
                prompt: field(&row, "prompt")?.into(),
                tokens: result.tokens,
                prompt_tokens: eng.tokenizer.encode(&req.prompt, true, true),
            });
        }
        Ok(traces)
    };
    let train = collect(read("train")?)?;
    let dev = collect(read("dev")?)?;
    let (pack, calibration) = Pack::learn(target.clone(), &eng.tokenizer, &train, &dev).map_err(anyhow::Error::msg)?;
    let bytes = serde_json::to_vec(&pack)?;
    let filename = format!("{}.raptor", target.fingerprint);
    write_new(&args.out.join(&filename), &bytes)?;
    let meta = json!({"target":target,"tokens":args.tokens,"temperature":args.temperature,"seed":42,"context":eng.max_ctx(),
        "backend":eng.backend_name(),"kv":eng.kv_format(),"mtp":eng.has_mtp(),"allocation":eng.allocation(),
        "pack":filename,"sha256":hash(&bytes),"baseline_sha256":hash(&baseline),"rules":pack.rules.len(),
        "bytes":bytes.len(),"calibration":calibration,"split":manifest["sha256"]});
    write_new(&args.out.join("frozen.json"), &serde_json::to_vec_pretty(&meta)?)?;

    // The test set is opened only after model selection and immutable output.
    let test = read("test")?;
    let mut log = fs::File::create_new(args.out.join("results.jsonl"))?;
    for (index, row) in test.iter().enumerate() {
        let req = request(&eng, row, &args)?;
        let n = eng.tokenizer.encode(&req.prompt, true, true).len();
        ensure!(n + req.max_tokens <= eng.max_ctx(), "test prompt too long");
        let mut arms = ["off", "baseline", "candidate"];
        arms.rotate_left(index % 3);
        for arm in arms {
            if arm != "off" {
                eng.configure_raptor(Some(if arm == "baseline" { &baseline } else { &bytes }), arm)
                    .map_err(anyhow::Error::msg)?;
            }
            let before = eng.raptor_status().unwrap().clone();
            let result = eng.benchmark_generation(&req, None, arm != "off")?;
            ensure!(
                result.timings.cache_n == 0 && n == result.timings.prompt_n && !result.tokens.is_empty(),
                "invalid test trace"
            );
            let after = eng.raptor_status().unwrap();
            let mut digest = Sha256::new();
            for id in result.tokens {
                digest.update(id.to_le_bytes())
            }
            let parsed = serde_json::from_str::<Value>(&result.text).ok();
            let valid = if let Some(expected) = row.get("expected_json") {
                Some(parsed.as_ref() == Some(expected))
            } else if let Some(expected) = row.get("expected_text") {
                Some(expected == result.text.trim())
            } else if req.json_mode {
                Some(parsed.is_some())
            } else {
                None
            };
            writeln!(
                log,
                "{}",
                json!({"id":row["id"],"family":row["family"],"domain":row["domain"],"arm":arm,
                "proposed":after.proposed-before.proposed,"accepted":after.accepted-before.accepted,
                "output":result.timings.predicted_n,"prompt":n,"cache":result.timings.cache_n,
                "prefill_ms":result.timings.prompt_ms,"decode_ms":result.timings.predicted_ms,
                "finish":result.finish_reason,"valid":valid,"constrained":req.json_mode,
                "tokens_sha256":format!("{:x}",digest.finalize()),"text_sha256":hash(result.text.as_bytes())})
            )?;
        }
    }
    Ok(())
}
