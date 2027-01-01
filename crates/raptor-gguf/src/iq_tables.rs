//! Public GGML codebooks and the binary interface consumed by the compute
//! shaders. Numeric inputs are regenerated from a pinned official header.
//! See scripts/ggml_data.py and LICENSE-ggml.
#[path = "ggml_data.rs"]
mod upstream;
pub use upstream::*;

const LUT_WORDS: usize = 13_456;
const BIASED_IQ1: usize = 8_592;

fn write_grid(dst: &mut [u32], cells: &[u64]) {
    assert_eq!(dst.len(), 2 * cells.len());
    for (pair, &cell) in dst.chunks_exact_mut(2).zip(cells) {
        pair.copy_from_slice(&[cell as u32, (cell >> 32) as u32]);
    }
}

/// All offsets are shader word indices, independent of host endianness.
pub fn packed_gpu_table() -> Vec<u32> {
    let mut table = vec![0; LUT_WORDS];
    write_grid(&mut table[..1024], &IQ2XS_GRID);
    table[1024..1280].copy_from_slice(&IQ3XXS_GRID);
    table[1280..1792].copy_from_slice(&IQ3S_GRID);
    table[1792..1920].copy_from_slice(&KSIGNS_IQ2XS.map(u32::from));
    table[1920..1936].copy_from_slice(&KVALUES_IQ4NL.map(|code| i32::from(code) as u32));
    write_grid(&mut table[1936..2448], &IQ2XXS_GRID);
    write_grid(&mut table[2448..4496], &IQ2S_GRID);
    write_grid(&mut table[4496..BIASED_IQ1], &IQ1S_GRID);
    integer_lanes(&mut table[BIASED_IQ1..]);
    table
}

#[cfg(feature = "blood")]
fn integer_lanes(output: &mut [u32]) {
    unsafe extern "C" {
        fn raptor_iq_lanes(grid: *const u64, n: usize, masks: *const u8, count: usize, lanes: *mut u32, capacity: usize) -> bool;
    }
    // Both immutable arrays are static and disjoint from the output allocation.
    assert!(raptor_blood::checked(unsafe {
        raptor_iq_lanes(
            IQ1S_GRID.as_ptr(),
            IQ1S_GRID.len(),
            KSIGNS_IQ2XS.as_ptr(),
            KSIGNS_IQ2XS.len(),
            output.as_mut_ptr(),
            output.len(),
        )
    }));
}

#[cfg(not(feature = "blood"))]
fn integer_lanes(output: &mut [u32]) {
    let biased = IQ1S_GRID.map(|v| u64::from_le_bytes(v.to_le_bytes().map(|c| c.wrapping_add(1) * 8)));
    let (data, masks) = output.split_at_mut(biased.len() * 2);
    write_grid(data, &biased);
    let signs = KSIGNS_IQ2XS.into_iter().chain(0..=u8::MAX);
    for (words, bits) in masks.chunks_exact_mut(2).zip(signs) {
        let lanes = std::array::from_fn(|n| if bits & (1 << n) == 0 { 0 } else { 255 });
        write_grid(words, &[u64::from_le_bytes(lanes)]);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn shader_codebook_abi() {
        use sha2::{Digest, Sha256};
        let bytes: Vec<_> = super::packed_gpu_table().into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(bytes.len(), 53_824);
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            "8e1266cdea61d158a9e40c2a13ffaf78a77448f452022fc54aa42e90ca0c6067"
        );
    }
}
