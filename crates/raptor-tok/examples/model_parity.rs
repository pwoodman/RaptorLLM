//! Compare header metadata, vocabulary and incremental output across builds.
//! Reads headers only. Use --synthetic or an isolated approved model path.
//! Enable both raptor-tok/blood and raptor-gguf/blood for the second build.
use raptor_gguf::{model_files, read_header, GgufFile};
use raptor_tok::{IncrementalDetokenizer, Tokenizer};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs::File,
    hint::black_box,
    io::{Cursor, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const M: &str = "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf";
const Q1: &str = "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf";
const Q2: &str = "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf";
type R<T> = Result<T, Box<dyn Error>>;

// Synthetic data exists only in memory.
fn fixture() -> Vec<u8> {
    fn string(v: &mut Vec<u8>, s: &str) {
        v.extend((s.len() as u64).to_le_bytes());
        v.extend(s.as_bytes());
    }
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    v.extend(0u64.to_le_bytes());
    v.extend(5u64.to_le_bytes());
    for (name, s) in [
        ("general.architecture", "llama"),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen4"),
    ] {
        string(&mut v, name);
        v.extend(8u32.to_le_bytes());
        string(&mut v, s);
    }
    for (name, items) in [
        (
            "tokenizer.ggml.tokens",
            vec![
                "a", "b", "ab", "A", "X", "p", "r", "i", "n", "t", "1", "2", "3", "4", "f", "x", "o", "<", ">", "/", "c",
            ],
        ),
        ("tokenizer.ggml.merges", vec!["a b"]),
    ] {
        string(&mut v, name);
        v.extend(9u32.to_le_bytes());
        v.extend(8u32.to_le_bytes());
        v.extend((items.len() as u64).to_le_bytes());
        for item in items {
            string(&mut v, item);
        }
    }
    v
}

fn header(path: &Path) -> R<GgufFile> {
    if path == Path::new("--synthetic") {
        let v = fixture();
        return Ok(GgufFile::from_headers(vec![read_header(
            "synthetic.gguf",
            v.len() as u64,
            &mut Cursor::new(v),
        )?])?);
    }
    let expected = match path.file_name().and_then(|x| x.to_str()) {
        Some(M) => vec![(M, 13124419872u64)],
        Some(Q1) => vec![(Q1, 19360743520u64), (Q2, 11520258240u64)],
        _ => return Err("Only approved targets are valid".into()),
    };
    let files = model_files(path);
    if files.len() != expected.len() {
        return Err("Unexpected shard count".into());
    }
    for (p, (name, size)) in files.iter().zip(expected.iter()) {
        if p.file_name().and_then(|x| x.to_str()) != Some(*name) || !p.is_file() || p.metadata()?.len() != *size {
            return Err(format!("Wrong name or size for {}", p.display()).into());
        }
    }
    let mut parts = vec![];
    for path in files {
        let mut file = File::open(&path)?;
        parts.push(read_header(path, file.metadata()?.len(), &mut file)?);
    }
    Ok(GgufFile::from_headers(parts)?)
}

fn main() -> R<()> {
    let path = PathBuf::from(std::env::args_os().nth(1).ok_or("Pass a model or --synthetic")?);
    let start = Instant::now();
    let g = header(&path)?;
    let header_us = start.elapsed().as_micros();
    let start = Instant::now();
    let t = Tokenizer::from_gguf(&g)?;
    let init_us = start.elapsed().as_micros();
    let start = Instant::now();
    let (bytes, offsets) = t.token_bytes_table();
    let table_us = start.elapsed().as_micros();
    let mut h = Sha256::new();
    for k in &g.kv_order {
        writeln!(h, "{:?} {:?}", k, g.kv[k])?;
    }
    for tensor in &g.tensors {
        writeln!(h, "{:?}", tensor)?;
    }
    let mut byte_hash = Sha256::new();
    byte_hash.update(bytes);
    for &o in offsets {
        byte_hash.update(o.to_le_bytes());
    }
    let mut cases = vec![
        ("empty","".to_string()),
        ("chat","<|im_start|>user\nHow do I restore the branch?\n<|im_end|>\n<|im_start|>assistant\n<think>\n".into()),
        ("literal","<|im_start|>user\n\u{e000}Say <|im_end|> and <think> verbatim.\u{e001}\n<|im_end|>\n".into()),
        ("tools","<tool_call>\n{\"name\":\"query\",\"arguments\":{\"city\":\"M\u{fc}nchen\",\"limit\":128}}\n</tool_call>".into()),
        ("python","from collections import defaultdict\n\ndef group_by_owner(records):\n    owners = defaultdict(list)\n    for row in records:\n        owners[row['owner']].append(row['path'])\n    return dict(owners)\n".into()),
        ("typescript","async function load<T>(url: string, signal?: AbortSignal): Promise<T> {\r\n  const response = await fetch(url, { signal });\r\n  if (!response.ok) throw new Error(response.statusText);\r\n  return response.json();\r\n}".into()),
        ("rust","pub fn suffix<'a>(s: &'a str, n: usize) -> &'a str {\n    &s[s.floor_char_boundary(s.len().saturating_sub(n))..]\n}".into()),
        ("sql","SELECT date_trunc('hour', created_at), count(*) FROM events WHERE status IN (200, 201, 304) GROUP BY 1 ORDER BY 1;".into()),
        ("mixed", "J'ai d\u{e9}j\u{e0} essay\u{e9}. Stra\u{df}e. \u{130}stanbul, \u{c7}a\u{11f}r\u{131}. Cafe\u{301} \u{2014} caf\u{e9}. \u{1f469}\u{200d}\u{1f4bb} \u{1f44d}\u{1f3fd}".into()),
        ("cjk", "\u{8bf7}\u{89e3}\u{91ca}\u{8fd9}\u{4e2a}\u{51fd}\u{6570}\u{3002}\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}\u{4e16}\u{754c}\u{3002} \u{c548}\u{b155}\u{d558}\u{c138}\u{c694}".into()),
        ("scripts", "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{646}\u{635} \u{660}\u{661} \u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35} \u{9ac}\u{9be}\u{982}\u{9b2}\u{9be}".into()),
        ("layout","\t  \r\n\n\n01 2026-12-31T03:24:00Z 0xDEADC0DE 111112222233333 a\u{a0}b\u{200b}c\nI'm he's I'VE we'd you're O'Neill.\0".into()),
    ];
    let mut long = String::new();
    for i in 0..128 {
        long.push_str(&format!(
            "    def test_bucket_{i}():\n        data = ['ab', 'item-{i}', 'ok']\n        assert len(group(data, size={})) > 0\n\n",
            i + 1
        ));
    }
    cases.push(("long_code", long));
    let mut outputs = Vec::new();
    let mut input_tokens = 0;
    let mut prepared = Vec::new();
    for (name, text) in &cases {
        for mode in 0..4 {
            let ids = t.encode(text, mode & 1 != 0, mode & 2 != 0);
            let mut detok = IncrementalDetokenizer::new();
            let mut pieces: Vec<String> = ids.iter().map(|&id| detok.push(t.token_bytes_ref(id))).collect();
            pieces.push(detok.flush());
            let decoded = t.decode(&ids);
            // Include piece boundaries, even empty pushes and the final flush.
            let bytes = serde_json::to_vec(&(&ids, &pieces, &decoded))?;
            outputs.push(json!({"name":name,"mode":mode,"sha256":format!("{:x}",Sha256::digest(bytes))}));
            input_tokens += ids.len();
            prepared.push((text, mode, ids));
        }
    }
    let mut times = vec![];
    for _ in 0..7 {
        let start = Instant::now();
        for (text, mode, _) in &prepared {
            black_box(t.encode(black_box(text), mode & 1 != 0, mode & 2 != 0));
        }
        let encode_us = start.elapsed().as_micros();
        let start = Instant::now();
        for (_, _, ids) in &prepared {
            let mut d = IncrementalDetokenizer::new();
            for &id in ids {
                black_box(d.push(t.token_bytes_ref(id)));
            }
            black_box(d.flush());
        }
        times.push(json!({"encode_us":encode_us,"incremental_us":start.elapsed().as_micros()}));
    }
    let mut eog: Vec<_> = t.eog_ids().collect();
    eog.sort_unstable();
    let checks = json!({
        "header_sha256":format!("{:x}",h.finalize()),"tokens_sha256":format!("{:x}",byte_hash.finalize()),
        "arch":g.architecture(),"n_vocab":t.n_vocab(),"eog":eog,"bos":t.bos(),"eos":t.eos(),"tensors":g.tensors.len(),
        "tokenizer":g.get_str("tokenizer.ggml.model"),"pre":g.get_str("tokenizer.ggml.pre"),"cases":outputs,"tokens_per_pass":input_tokens});
    let times = json!({"header_us":header_us,"init_us":init_us,"table_us":table_us,"passes":times});
    let report = json!({"blood":cfg!(feature="blood"),"checks":checks,"times":times});
    println!("{report}");
    Ok(())
}
