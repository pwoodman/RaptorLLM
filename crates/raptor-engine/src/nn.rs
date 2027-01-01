//! Bulk host buffers for the encoder and the Zaya routing network.

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_encoder_gelu(data: *mut f32, count: usize, bias: *const f32, width: usize) -> bool;
    fn raptor_encoder_norm(
        input: *const f32,
        n: usize,
        gain: *const f32,
        g: usize,
        shift: *const f32,
        b: usize,
        epsilon: f32,
        output: *mut f32,
        m: usize,
    ) -> bool;
}

pub(crate) fn gelu(values: &mut [f32], bias: &[f32]) {
    assert!(bias.is_empty() || bias.len() == values.len());
    #[cfg(feature = "blood")]
    // SAFETY: Unique output, immutable optional bias and lengths in elements. No pointer escapes.
    assert!(raptor_blood::checked(unsafe {
        raptor_encoder_gelu(values.as_mut_ptr(), values.len(), bias.as_ptr(), bias.len())
    }));
    #[cfg(not(feature = "blood"))]
    for (i, value) in values.iter_mut().enumerate() {
        let x = *value + bias.get(i).copied().unwrap_or_default();
        *value = x * 0.5 * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2));
    }
}

pub(crate) fn normalize(input: &[f32], gain: &[f32], shift: &[f32], epsilon: f32, dst: &mut [f32]) {
    let width = input.len();
    assert_eq!(dst.len(), width);
    assert_eq!(gain.len(), shift.len());
    assert!(gain.is_empty() || gain.len() == width);
    if input.is_empty() {
        return;
    }
    #[cfg(feature = "blood")]
    // SAFETY: the three spans remain readable until the call returns. dst is separate and exactly one row.
    assert!(raptor_blood::checked(unsafe {
        raptor_encoder_norm(
            input.as_ptr(),
            width,
            gain.as_ptr(),
            gain.len(),
            shift.as_ptr(),
            shift.len(),
            epsilon,
            dst.as_mut_ptr(),
            width,
        )
    }));
    #[cfg(not(feature = "blood"))]
    {
        let center = if gain.is_empty() {
            0.0
        } else {
            input.iter().sum::<f32>() / width as f32
        };
        let mut power = 0.0;
        for (d, x) in dst.iter_mut().zip(input) {
            *d = x - center;
            power += *d * *d;
        }
        let scale = (epsilon + power / width as f32).sqrt().recip();
        for d in &mut *dst {
            *d *= scale;
        }
        for ((d, g), offset) in dst.iter_mut().zip(gain).zip(shift) {
            *d = *d * g + offset;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_matches_double_precision_cdf_with_and_without_bias() {
        for with_bias in [true, false] {
            let mut values: Vec<_> = (-1024..=1024).map(|t| t as f32 / 64.0).collect();
            let bias = if with_bias { vec![0.125; values.len()] } else { Vec::new() };
            let source = values.clone();
            gelu(&mut values, &bias);
            for (i, &result) in values.iter().enumerate() {
                let x = f64::from(source[i] + bias.get(i).copied().unwrap_or_default());
                let exact = x * 0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2);
                assert!((f64::from(result) - exact).abs() < 2e-6, "{x}: {result} vs {exact}");
            }
        }
    }

    #[test]
    fn encoder_affine_and_image_rms_have_distinct_centering() {
        let mut dst = [0.; 2];
        normalize(&[2., 4.], &[2., 3.], &[5., 7.], 0., &mut dst);
        assert_eq!(dst, [3., 10.]);
        normalize(&[2., 2.], &[], &[], 0., &mut dst);
        assert_eq!(dst, [1., 1.]);
        normalize(&[2., 2.], &[2., 3.], &[5., 7.], 1e-5, &mut dst);
        assert_eq!(dst, [5., 7.]);
    }
}
