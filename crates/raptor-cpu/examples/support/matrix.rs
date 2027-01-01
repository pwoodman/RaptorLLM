//! Deterministic, synthetic inputs for the CPU kernel examples. No model I/O.
use raptor_gguf::GgmlType::{self, *};
use std::time::{Duration, Instant};

pub const FORMATS: &[GgmlType] = &[Q2K, Q3K, Q4K, Q5K, Q6K, Q4_0, Q5_0, Q8_0, IQ4XS, PTQ1_0];

pub fn weights(format: GgmlType, width: usize, rows: usize) -> Vec<u8> {
    let mut data = vec![0; format.row_bytes(width).unwrap() * rows];
    let mut state = 0x91be_70ac_u32;
    for word in data.chunks_exact_mut(4) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        word.copy_from_slice(&state.to_le_bytes());
    }
    let (_, size) = format.block().unwrap();
    // Constrain floating-point scales without removing variation from the codes.
    for block in data.chunks_exact_mut(size) {
        let scales = match format {
            NVFP4 => {
                for byte in &mut block[..4] {
                    *byte &= 0x3f;
                }
                continue;
            }
            Q2K => &mut block[size - 4..],
            Q3K | Q6K | PTQ1_0 => &mut block[size - 2..],
            Q4K | Q5K | Q4_1 | Q5_1 => &mut block[..4],
            _ => &mut block[..2],
        };
        for scale in scales.chunks_exact_mut(2) {
            // Half-precision exponent of -7 and a randomized significand.
            scale[1] = 0x20 | (scale[1] & 3);
        }
    }
    data
}

pub fn activations(count: usize) -> Vec<f32> {
    (0..count).map(|i| ((i * 157) % 997) as f32 / 498.0 - 1.0).collect()
}

pub fn median_time(mut kernel: impl FnMut()) -> Duration {
    kernel();
    let mut runs = [Duration::ZERO; 5];
    for elapsed in &mut runs {
        let start = Instant::now();
        kernel();
        *elapsed = start.elapsed();
    }
    runs.sort_unstable();
    runs[2]
}
