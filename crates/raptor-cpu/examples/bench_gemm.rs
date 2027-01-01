//! cargo run --release -p raptor-cpu --example bench_gemm -- [GGML_TYPE]
//! Measure one 32-token prefill tile, with an optional exact format filter.
#[path = "support/matrix.rs"]
mod matrix;
use raptor_cpu::gemm;
use std::hint::black_box;

fn main() {
    const WIDTH: usize = 4096;
    const ROWS: usize = 4096;
    const TOKENS: usize = 32;
    let wanted = std::env::args().nth(1);
    let x = matrix::activations(WIDTH * TOKENS);
    let mut output = vec![0.; ROWS * TOKENS];
    for &format in matrix::FORMATS
        .iter()
        .filter(|t| wanted.as_ref().is_none_or(|name| *name == t.name()))
    {
        let w = matrix::weights(format, WIDTH, ROWS);
        let elapsed = matrix::median_time(|| {
            gemm(format, &w, &x, black_box(&mut output), WIDTH, ROWS, TOKENS);
        });
        let seconds = elapsed.as_secs_f64();
        let checksum = output.iter().copied().map(f64::from).sum::<f64>();
        println!(
            "{} {:.2} ms  {:.1} GMAC/s  (checksum {checksum:.3})",
            format.name(),
            seconds * 1e3,
            (WIDTH * ROWS * TOKENS) as f64 / seconds / 1e9
        );
    }
}

#[test]
fn batch_agrees_with_single_token_dispatch() {
    let tokens = 5;
    let x = matrix::activations(256 * tokens);
    for &format in matrix::FORMATS {
        let w = matrix::weights(format, 256, 3);
        let mut batch = vec![0.; 3 * tokens];
        gemm(format, &w, &x, &mut batch, 256, 3, tokens);
        for (sample, actual) in x.chunks_exact(256).zip(batch.chunks_exact(3)) {
            let mut single = [0.; 3];
            raptor_cpu::gemv(format, &w, sample, &mut single, 256, 3);
            for (a, b) in actual.iter().zip(single) {
                assert!((a - b).abs() < 1e-4 * (1. + b.abs()), "{format:?} {a} vs {b}");
            }
        }
    }
}
