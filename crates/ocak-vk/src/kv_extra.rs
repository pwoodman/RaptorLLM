//! CPU codecs for the experimental paged KV layouts. Inputs are already in the
//! attention basis. A whole head is needed for TurboQuant's per-head scales.
use crate::KvMode;
use half::f16;
use std::sync::OnceLock;

include!(concat!(env!("OUT_DIR"), "/kv_tables.rs"));

/// Seeded Gaussian QR (positive diagonal) gives a fixed Haar orthogonal basis.
pub(crate) fn haar32() -> &'static [f32; 1024] {
    static MATRIX: OnceLock<[f32; 1024]> = OnceLock::new();
    MATRIX.get_or_init(|| {
        let mut seed = 20261226u64;
        let mut uniform = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 12) as f64 + 0.5) / (1u64 << 52) as f64
        };
        let mut matrix = [0f64; 1024];
        for i in 0..32 {
            let (prev, tail) = matrix.split_at_mut(i * 32);
            let row = &mut tail[..32];
            for x in row.iter_mut() {
                *x = (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
            }
            for axis in prev.chunks_exact(32) {
                let dot: f64 = row.iter().zip(axis).map(|(x, y)| x * y).sum();
                for (x, y) in row.iter_mut().zip(axis) {
                    *x -= dot * y;
                }
            }
            let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            for x in row {
                *x /= norm;
            }
        }
        matrix.map(|x| x as f32)
    })
}

fn half_bits(x: f32) -> u32 {
    f16::from_f32(x).to_bits() as u32
}
fn half_float(bits: u32) -> f32 {
    f16::from_bits(bits as u16).to_f32()
}
fn level(q: u32) -> f32 {
    TQ4[(q & 7) as usize] * if q < 8 { 1.0 } else { -1.0 }
}
fn index(x: f32, rms: f32) -> u32 {
    let i = TQ4.windows(2).take_while(|w| x.abs() > (w[0] + w[1]) * 0.5 * rms).count();
    i as u32 + if x < 0.0 { 8 } else { 0 }
}
fn norm(x: &[f32]) -> f32 {
    x.iter().map(|a| a * a).sum::<f32>().sqrt()
}

pub fn encode(mode: KvMode, is_v: bool, x: &[f32], words: &mut [u32]) {
    words.fill(0);
    let width = words.len() / x.len().div_ceil(32);
    if mode == KvMode::TQ4NC {
        let (meta, offset, scale) = if is_v {
            let min = x.iter().copied().fold(f32::INFINITY, f32::min);
            let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            // Match the shader's f32 reciprocal multiplication at bin boundaries.
            let step = ((max - min) * (1.0 / 15.0)).max(1e-8);
            (half_bits(step) | half_bits(min) << 16, min, step)
        } else {
            let ss = x.iter().map(|a| a * a).sum::<f32>();
            let rms = (ss / x.len() as f32).sqrt();
            let qq = x.iter().map(|&a| level(index(a, rms)).powi(2)).sum::<f32>();
            ((half_float(half_bits(ss.sqrt())) / qq.sqrt()).to_bits(), 0.0, rms)
        };
        for (b, w) in x.chunks(32).zip(words.chunks_exact_mut(width)) {
            for (i, &a) in b.iter().enumerate() {
                let q = if is_v {
                    ((a - offset) / scale + 0.5).floor().clamp(0.0, 15.0) as u32
                } else {
                    index(a, scale)
                };
                w[i / 8] |= q << (4 * (i % 8));
            }
            w[4] = meta;
        }
        return;
    }
    for (b, w) in x.chunks(32).zip(words.chunks_exact_mut(width)) {
        match mode {
            KvMode::F16 => {
                for (i, &a) in b.iter().enumerate() {
                    w[i / 2] |= half_bits(a) << (16 * (i % 2));
                }
            }
            KvMode::HQ8 => {
                let d = b.iter().fold(0f32, |m, a| m.max(a.abs())) / 127.0;
                w[0] = half_bits(d);
                for (i, &a) in b.iter().enumerate() {
                    let byte = (a / d.max(1e-30)).round() as i8 as u8;
                    w[(i + 2) / 4] |= u32::from(byte) << (8 * ((i + 2) % 4));
                }
            }
            KvMode::Fib3 => {
                let d = norm(b);
                w[3] = d.to_bits();
                for (i, pair) in b.chunks(2).enumerate() {
                    let a = pair[0] / d.max(1e-30);
                    let b = pair.get(1).copied().unwrap_or(0.0) / d.max(1e-30);
                    let mut best = f32::INFINITY;
                    let mut id = 0u32;
                    for (j, c) in FIB.chunks_exact(2).enumerate() {
                        let err = (c[0] - a).powi(2) + (c[1] - b).powi(2);
                        if err < best {
                            best = err;
                            id = j as u32;
                        }
                    }
                    w[i / 8] |= (id & 15) << (4 * (i % 8));
                    w[2] |= (id >> 4) << (2 * i);
                }
            }
            _ => unreachable!(),
        }
    }
}

pub fn decode(mode: KvMode, is_v: bool, words: &[u32], out: &mut [f32]) {
    let width = words.len() / out.len().div_ceil(32);
    for (b, w) in out.chunks_mut(32).zip(words.chunks_exact(width)) {
        for (i, x) in b.iter_mut().enumerate() {
            *x = match mode {
                KvMode::F16 => half_float(w[i / 2] >> (16 * (i % 2))),
                KvMode::HQ8 => {
                    let q = (w[(i + 2) / 4] >> (8 * ((i + 2) % 4))) as i8;
                    q as f32 * half_float(w[0])
                }
                KvMode::Fib3 => {
                    let j = i / 2;
                    let low = w[j / 8] >> (4 * (j % 8)) & 15;
                    let high = w[2] >> (2 * j) & 3;
                    FIB[(low | high << 4) as usize * 2 + i % 2] * f32::from_bits(w[3])
                }
                KvMode::TQ4NC => {
                    let q = w[i / 8] >> (4 * (i % 8)) & 15;
                    if is_v {
                        q as f32 * half_float(w[4]) + half_float(w[4] >> 16)
                    } else {
                        level(q) * f32::from_bits(w[4])
                    }
                }
                _ => unreachable!(),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haar_rows_are_orthonormal() {
        for (i, a) in haar32().chunks_exact(32).enumerate() {
            for (j, b) in haar32().chunks_exact(32).enumerate() {
                let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                assert!((dot - u8::from(i == j) as f32).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn q8_0_preserves_signed_byte_order_and_padding() {
        let mut x = [0.0; 32];
        x[0] = -127.0;
        x[1] = 127.0;
        x[30] = 1.0;
        x[31] = -2.0;
        let mut words = [u32::MAX; 9];
        encode(KvMode::HQ8, false, &x, &mut words);
        assert_eq!(words, [0x7f813c00, 0, 0, 0, 0, 0, 0, 0, 0xfe01]);
        let mut y = [0.0; 32];
        decode(KvMode::HQ8, false, &words, &mut y);
        assert_eq!(x, y);
    }

    #[test]
    fn norm_correction_spans_the_whole_key() {
        let x: Vec<_> = (0..80).map(|i| (i as f32 - 12.0) / 23.0).collect();
        let mut words = [0; 15];
        let mut y = [0.0; 80];
        encode(KvMode::TQ4NC, false, &x, &mut words);
        assert_eq!(words[4], words[9]);
        assert_eq!(words[4], words[14]);
        decode(KvMode::TQ4NC, false, &words, &mut y);
        assert!((norm(&y) - half_float(half_bits(norm(&x)))).abs() < 1e-5);
    }
}
