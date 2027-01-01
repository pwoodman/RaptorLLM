//! Vulkan supports a subset of the container's tensor encodings.
use crate::VkError;
use raptor_gguf::GgmlType;

// Generate both directions from the list that shader dispatch matches against.
// GGML wire IDs are sparse and independent of the Rust variant order.
macro_rules! weight_formats {
    ($($format:ident),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum WType {
            $($format),+
        }

        impl WType {
            pub fn from_ggml(source: GgmlType) -> Result<Self, VkError> {
                match source {
                    $(GgmlType::$format => Ok(Self::$format),)+
                    unsupported => Err(VkError::UnsupportedType(unsupported.name())),
                }
            }

            pub fn ggml(self) -> GgmlType {
                match self {
                    $(Self::$format => GgmlType::$format,)+
                }
            }
        }
    };
}

weight_formats! {
    F32, F16, BF16,
    Q8_0, Q4_0, Q5_0, Q5_1,
    Q2K, Q3K, Q4K, Q5K, Q6K,
    IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ1S, IQ1M, IQ4NL, IQ4XS,
    MXFP4, NVFP4, PTQ1_0,
}

impl WType {
    /// Byte stride for a whole number of blocks, representable by the shader.
    pub fn row_bytes(self, k: u32) -> u32 {
        let bytes = self.ggml().row_bytes(k as usize).expect("k not aligned to block size");
        u32::try_from(bytes).expect("Vulkan row stride exceeds 32 bits")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_formats_round_trip_only_when_dispatchable() {
        for id in (0..=255).chain([u32::MAX]) {
            let ty = GgmlType::from_u32(id);
            let result = WType::from_ggml(ty);
            if matches!(id, 0..=2 | 6..=8 | 10..=14 | 16..=23 | 29 | 30 | 39 | 40 | 143) {
                let device = result.unwrap();
                assert_eq!(device.ggml(), ty);
                let (elements, bytes) = ty.block().unwrap();
                for blocks in [0, 1, 3, 257] {
                    assert_eq!(device.row_bytes((elements * blocks) as u32) as usize, bytes * blocks);
                }
            } else {
                assert!(matches!(result, Err(VkError::UnsupportedType(name)) if name == ty.name()));
            }
        }
    }

    #[test]
    #[should_panic(expected = "not aligned")]
    fn partial_blocks_have_no_stride() {
        WType::Q4K.row_bytes(255);
    }

    #[test]
    #[should_panic(expected = "stride exceeds 32 bits")]
    fn oversized_stride_cannot_alias_another_row() {
        WType::F32.row_bytes(1 << 30);
    }
}
