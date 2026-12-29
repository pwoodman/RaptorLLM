//! Host codec for rotated KV blocks, used by disk prefix caching and Vulkan reference tests.
//! The block width selects the codebook. See shaders/turboquant.glsl.

const LEVELS_2: [f32; 2] = [0.45278004, 1.5104176];
const LEVELS_3: [f32; 4] = [0.24509418, 0.7560053, 1.3439093, 2.1519456];

/// Pack up to 32 values into a 3-word (2 bits) or 4-word (3 bits) block.
pub fn encode(x: &[f32], words: &mut [u32]) {
    assert!((1..=32).contains(&x.len()) && matches!(words.len(), 3 | 4));
    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    words.fill(0);
    for (i, &v) in x.iter().enumerate() {
        words[0] |= u32::from(v < 0.0) << i;
        let a = v.abs();
        if words.len() == 3 {
            words[1] |= u32::from(a > 0.9815988 * rms) << i;
        } else {
            let mag = u32::from(a > 0.50054973 * rms) + u32::from(a > 1.0499573 * rms) + u32::from(a > 1.7479275 * rms);
            words[1 + i / 16] |= mag << (2 * (i % 16));
        }
    }
    words[words.len() - 1] = rms.to_bits();
}

/// Unpack only the valid components of a possibly padded block.
pub fn decode(words: &[u32], x: &mut [f32]) {
    assert!(x.len() <= 32 && matches!(words.len(), 3 | 4));
    let rms = f32::from_bits(words[words.len() - 1]);
    for (i, v) in x.iter_mut().enumerate() {
        let mag = if words.len() == 3 {
            LEVELS_2[((words[1] >> i) & 1) as usize]
        } else {
            LEVELS_3[((words[1 + i / 16] >> (2 * (i % 16))) & 3) as usize]
        };
        *v = if words[0] & (1 << i) == 0 { mag } else { -mag } * rms;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turboquant_zero_and_tail_blocks() {
        for width in [3, 4] {
            let words = &mut [u32::MAX; 4][..width];
            let mut x = [0.0; 32];
            encode(&x, words);
            assert!(words.iter().all(|&w| w == 0));
            decode(words, &mut x);
            assert_eq!(x, [0.0; 32]);

            let mut tail = [-1.0, 0.1, -0.5, 2.0];
            encode(&tail, words);
            assert_eq!(words[0], 0b0101);
            // 2 / rms = 1.744..., just below the outer 3-bit threshold of 1.7479275.
            assert_eq!(words[1], if width == 3 { 0b1000 } else { 0b10000001 });
            decode(words, &mut tail);
            assert!(tail[3] > 1.5 && tail[0] < 0.0 && tail[1] > 0.0 && tail[2] < 0.0);

            x[31] = -6.0;
            encode(&x, words);
            assert_eq!(words[0], 1 << 31);
            assert_eq!(words[width - 2], if width == 3 { 1 << 31 } else { 3 << 30 });
        }
    }
}
