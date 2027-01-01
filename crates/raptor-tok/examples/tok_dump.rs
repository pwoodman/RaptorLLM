//! Compare two tokenizer builds on the same UTF-8 corpus and explicit model paths.
//! The legacy digest treats each token as a single integer, including IDs above 255.
use std::{
    error::Error,
    path::Path,
    time::{Duration, Instant},
};

fn fingerprint(stream: impl IntoIterator<Item = u32>) -> u64 {
    let mut acc = 14_695_981_039_346_656_037_u64;
    for id in stream {
        acc ^= u64::from(id);
        acc = acc.wrapping_mul(1_099_511_628_211);
    }
    acc
}

fn windows(mut text: &str) -> impl Iterator<Item = (usize, &str)> {
    let length = text.len();
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        let offset = length - text.len();
        let (part, rest) = text.split_at(text.ceil_char_boundary(4096));
        text = rest;
        Some((offset, part))
    })
}

fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let value = f();
    (value, start.elapsed())
}

fn measure(path: &Path, text: &str) -> Result<(), Box<dyn Error>> {
    let view = raptor_gguf::GgufFile::open(path)?;
    let (loaded, startup) = timed(|| raptor_tok::Tokenizer::from_gguf(&view));
    let codec = loaded?;
    let (tokens, latency) = timed(|| codec.encode(text, false, false));
    let count = tokens.len();
    let digest = fingerprint(tokens);
    let slices = windows(text)
        .map(|(byte, part)| {
            let rotation = ((byte >> 12) % 63) as u32;
            fingerprint(codec.encode(part, true, true)).rotate_left(rotation)
        })
        .fold(0, std::ops::BitXor::bitxor);
    let label = path.file_name().unwrap_or_default().to_string_lossy();
    let ms = |elapsed: Duration| elapsed.as_secs_f64() * 1000.0;
    let rate = text.len() as f64 / latency.as_micros().max(1) as f64;
    println!(
        "{label}: n={count} hash={digest:016x} slices={slices:016x} | load {:.1} ms, encode {:.1} ms ({rate:.2} MB/s)",
        ms(startup),
        ms(latency)
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let inputs: Vec<_> = std::env::args_os().skip(1).collect();
    let [file, first, others @ ..] = &inputs[..] else {
        return Err("Usage: tok_dump CORPUS.txt MODEL.gguf [MODEL.gguf ...]".into());
    };
    let text = std::fs::read_to_string(file)?;
    for model in std::iter::once(first).chain(others) {
        measure(Path::new(model), &text)?;
    }
    Ok(())
}

#[test]
fn fingerprint_uses_full_ids_and_wraps() {
    assert_eq!(fingerprint([]), 0xcbf29ce484222325);
    assert_eq!(fingerprint([0, 257]), 0x08318707b4e9bb3a);
    assert_ne!(fingerprint([0, 1]), fingerprint([0, 257]));
}

#[test]
fn unicode_windows_advance_to_the_next_boundary_without_gaps() {
    assert_eq!(windows("").count(), 0);
    let corpus = format!("{}\u{1f409}{}!", "a".repeat(4095), "b".repeat(4096));
    let parts: Vec<_> = windows(&corpus).map(|(i, s)| (i, s.len())).collect();
    assert_eq!(parts, [(0, 4099), (4099, 4096), (8195, 1)]);
}
