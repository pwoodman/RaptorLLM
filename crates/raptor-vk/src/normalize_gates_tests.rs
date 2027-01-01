//! Synthetic gated projections checked against independent f64 equations.
use crate::{Buffer, VkContext};
use std::sync::Arc;

const EPS: f32 = 0.000013;
const CANARY: f32 = -123.25;

fn data(n: usize, mut state: u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

fn upload(ctx: &Arc<VkContext>, values: &[f32]) -> Buffer {
    let bytes = bytemuck::cast_slice(values);
    let buffer = ctx.create_device_buffer((bytes.len() as u64).max(16)).unwrap();
    ctx.upload(&buffer, 0, bytes).unwrap();
    buffer
}

fn normalized(row: &[f32], weights: &[f32]) -> Vec<f64> {
    let energy: f64 = row.iter().map(|&x| f64::from(x).powi(2)).sum();
    let rms = (energy / row.len() as f64 + f64::from(EPS)).sqrt();
    row.iter().zip(weights).map(|(&x, &w)| f64::from(x) * f64::from(w) / rms).collect()
}

fn verify(ctx: &VkContext, out: &Buffer, reference: &[f64], width: usize, stride: usize, rows: usize) {
    let mut values = vec![0f32; reference.len()];
    ctx.download(out, 0, bytemuck::cast_slice_mut(&mut values)).unwrap();
    for (index, (actual, &expected)) in values.into_iter().zip(reference).enumerate() {
        if index >= stride * rows || index % stride >= width {
            assert_eq!(actual.to_bits(), (expected as f32).to_bits(), "changed padding at {index}");
        } else {
            let error = (f64::from(actual) - expected).abs();
            assert!(
                error <= 1e-5 * (1. + expected.abs()),
                "width={width} at {index} GPU={actual} CPU={expected}"
            );
        }
    }
}

#[test]
fn vk_head_gates_match_sigmoid_and_silu_at_partial_widths() {
    let ctx = VkContext::new().expect("Vulkan for gated projections");
    let (batch, heads) = (3, 5);
    let rows = batch * heads;
    for width in [1, 79, 128, 141, 384] {
        let n = rows * width;
        let mut samples = data(n, 72);
        samples[width..2 * width].fill(0.);
        let weights = data(width, 47);
        let logits = data(n, 931);
        let input = upload(&ctx, &samples);
        let gain = upload(&ctx, &weights);
        let gate = upload(&ctx, &logits);
        for sigmoid in [false, true] {
            let out = upload(&ctx, &vec![CANARY; n + 11]);
            let mut rec = ctx.begin();
            if sigmoid {
                rec.gated_rms_norm_sigmoid_batch(&input, &gain, &gate, &out, heads as u32, width as u32, EPS, batch as u32);
            } else {
                rec.gated_rms_norm_batch(&input, &gain, &gate, &out, heads as u32, width as u32, EPS, batch as u32);
            }
            rec.finish_and_wait().unwrap();
            let mut reference = vec![f64::from(CANARY); n + 11];
            for (row, source) in samples.chunks_exact(width).enumerate() {
                for (channel, value) in normalized(source, &weights).into_iter().enumerate() {
                    let index = row * width + channel;
                    let z = f64::from(logits[index]);
                    reference[index] = value * (if sigmoid { 1. } else { z }) / (1. + (-z).exp());
                }
            }
            verify(&ctx, &out, &reference, width, width, rows);
        }
    }
}

#[test]
fn vk_rank16_gate_preserves_stride_offset_and_residual() {
    let ctx = VkContext::new().expect("Vulkan for low-rank gates");
    let (width, stride, batch) = (283usize, 303usize, 3usize);
    let weights = data(width, 313);
    let up: Vec<_> = data(16 * width, 81).into_iter().map(|v| v / 16.).collect();
    let down = data(16 * width, 41);
    let gain = upload(&ctx, &weights);
    let expansion = upload(&ctx, &up);
    let contraction = upload(&ctx, &down);
    let factor = -0.72f32;
    for (first, in_place, add) in [(1, false, false), (1, false, true), (0, true, false), (0, true, true)] {
        let samples = data((first + batch) * stride + 9, 818);
        let input = upload(&ctx, &samples);
        let initial = if in_place {
            samples.clone()
        } else {
            vec![CANARY; batch * stride + 9]
        };
        let output = upload(&ctx, &initial);
        let dest = if in_place { &input } else { &output };
        let mut rec = ctx.begin();
        rec.gated_norm(
            &input,
            [&gain, &expansion, &contraction],
            dest,
            (width as u32, stride as u32),
            first as u32,
            add,
            EPS,
            factor,
            batch as u32,
        );
        rec.finish_and_wait().unwrap();

        let mut reference: Vec<f64> = initial.iter().copied().map(f64::from).collect();
        for row in 0..batch {
            let at = (first + row) * stride;
            let value = normalized(&samples[at..at + width], &weights);
            let latent: Vec<f64> = up
                .chunks_exact(width)
                .map(|projection| {
                    let x: f64 = projection.iter().zip(&value).map(|(&w, v)| f64::from(w) * v).sum();
                    x / (1. + (-x).exp())
                })
                .collect();
            for (i, coeffs) in down.chunks_exact(16).enumerate() {
                let logit: f64 = coeffs.iter().zip(&latent).map(|(&w, v)| f64::from(w) * v).sum();
                let y = 2. * f64::from(factor) * value[i] / (1. + (-logit).exp());
                let dst = &mut reference[row * stride + i];
                *dst = if add { *dst + y } else { y };
            }
        }
        verify(&ctx, dest, &reference, width, stride, batch);
    }
}
