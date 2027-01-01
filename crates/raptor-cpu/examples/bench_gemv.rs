//! cargo run --release -p raptor-cpu --example bench_gemv
//! Compare FP32 activation processing and normal CPU dispatch per matrix size.
#[path = "support/matrix.rs"]
mod matrix;
use raptor_cpu::{gemv, gemv_f32, q8};
use raptor_gguf::GgmlType::{self, *};
use std::hint::black_box;

fn formats() -> impl Iterator<Item = GgmlType> {
    matrix::FORMATS
        .iter()
        .copied()
        .chain([IQ1S, IQ2S, IQ2XXS, IQ3S, IQ3XXS, NVFP4, Q4_1, Q5_1])
}

fn main() {
    let x = matrix::activations(4096);
    for format in formats() {
        let fast = if q8::enabled() && q8::supported(format) {
            "q8"
        } else {
            "f32 fallback"
        };
        for rows in [4096, 32768] {
            let weights = matrix::weights(format, x.len(), rows);
            let mut output = vec![0.; rows];
            for label in ["f32", fast] {
                let kernel = if label == "f32" { gemv_f32 } else { gemv };
                let elapsed = matrix::median_time(|| {
                    kernel(format, &weights, &x, black_box(&mut output), x.len(), rows);
                });
                let us = elapsed.as_secs_f64() * 1e6;
                let bandwidth = weights.len() as f64 / (us * 1e3);
                println!("{} m={rows} {label}  {us:.1} us  {bandwidth:.1} GB/s", format.name());
            }
        }
    }
}

#[test]
fn fixtures_exercise_both_paths() {
    let x = matrix::activations(256);
    for format in formats() {
        let w = matrix::weights(format, 256, 5);
        let mut reference = [0.; 5];
        let mut result = [0.; 5];
        gemv_f32(format, &w, &x, &mut reference, 256, 5);
        gemv(format, &w, &x, &mut result, 256, 5);
        let signal: f32 = reference.iter().map(|v| v * v).sum();
        let noise: f32 = result.into_iter().zip(reference).map(|(a, b)| (a - b).powi(2)).sum();
        assert!(signal.is_finite() && signal > 0. && noise < signal * 0.01, "{format:?} failed");
    }
}
