//! cargo run --release -p raptor-cpu --example real_tensor -- APPROVED_MODEL.gguf TENSOR
//! Compare normal CPU dispatch with FP32 activations on up to 256 rows.
use raptor_cpu::{gemv, gemv_f32, q8};
use raptor_gguf::{GgmlType, GgufFile};
use std::path::{Path, PathBuf};

const MUSE: &str = "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf";
const QWEN: &str = "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf";
const SECOND: &str = "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf";

fn validate(path: &Path, length: impl Fn(&Path) -> Option<u64>) -> Result<(), String> {
    let required: &[(&str, u64)] = match path.file_name().and_then(|s| s.to_str()) {
        Some(MUSE) => &[(MUSE, 13_124_419_872)],
        Some(QWEN) => &[(QWEN, 19_360_743_520), (SECOND, 11_520_258_240)],
        _ => return Err("Expected the approved Muse filename or Qwen first shard".into()),
    };
    for &(name, bytes) in required {
        if length(&path.with_file_name(name)) != Some(bytes) {
            return Err(format!("Missing or incomplete {name}, expected {bytes} bytes"));
        }
    }
    Ok(())
}

struct Comparison {
    relative_error: f64,
    output: Vec<f32>,
    reference: Vec<f32>,
}

fn compare(format: GgmlType, data: &[u8], width: usize, rows: usize) -> Result<Comparison, String> {
    if width == 0 || rows == 0 || !gemv::supported(format) {
        return Err("Expected a nonempty tensor supported by CPU matrix-vector kernels".into());
    }
    let bytes = format
        .row_bytes(width)
        .and_then(|stride| stride.checked_mul(rows))
        .ok_or("Invalid tensor dimensions")?;
    let weights = data.get(..bytes).ok_or("Truncated tensor rows")?;
    let probe: Vec<f32> = (0..width).map(|i| ((i as f32 + 0.5) * 0.31).sin()).collect();
    let mut output = vec![0.; rows];
    let mut reference = vec![0.; rows];
    gemv(format, weights, &probe, &mut output, width, rows);
    gemv_f32(format, weights, &probe, &mut reference, width, rows);

    let mut norm = 0_f64;
    let mut distance = 0_f64;
    for (&y, &expected) in output.iter().zip(&reference) {
        let expected = f64::from(expected);
        distance = distance.hypot(f64::from(y) - expected);
        norm = norm.hypot(expected);
    }
    if !norm.is_finite() || !distance.is_finite() {
        return Err("Non-finite CPU result".into());
    }
    let relative_error = if distance == 0. { 0. } else { distance / norm };
    Ok(Comparison {
        relative_error,
        output,
        reference,
    })
}

fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let (Some(path), Some(name), None) = (args.next(), args.next(), args.next()) else {
        return Err("Usage: real_tensor APPROVED_MODEL.gguf TENSOR".into());
    };
    let path = PathBuf::from(path);
    let name = name.to_str().ok_or("Tensor name must be UTF-8")?;
    validate(&path, |file| file.metadata().ok().filter(|m| m.is_file()).map(|m| m.len()))?;
    let model = GgufFile::open(path).map_err(|e| e.to_string())?;
    let tensor = model.tensor(name).ok_or_else(|| format!("Unknown tensor {name}"))?;
    let width = tensor.n_cols();
    let rows = tensor.n_rows().min(256);
    let result = compare(tensor.ty, model.tensor_data(tensor), width, rows)?;
    let limit = rows.min(3);
    let q8_active = q8::enabled() && q8::supported(tensor.ty) && width.is_multiple_of(32);
    println!(
        "{name} {:?} k={width} rows={rows} q8={q8_active} rel err {:.5}, y[0..{limit}]={:?} ref[0..{limit}]={:?}",
        tensor.ty,
        result.relative_error,
        &result.output[..limit],
        &result.reference[..limit]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_checks_both_lengths_in_same_directory() {
        let first = Path::new("mock").join(QWEN);
        let size = |part: &Path| {
            if part == first {
                Some(19_360_743_520)
            } else if part == Path::new("mock").join(SECOND) {
                Some(11_520_258_240)
            } else {
                None
            }
        };
        validate(&first, size).unwrap();
        validate(Path::new(MUSE), |_| Some(13_124_419_872)).unwrap();
        assert!(validate(&first, |part| (part == first).then_some(19_360_743_520)).is_err());
        assert!(validate(&first, |part| size(part).map(|v| v - 1)).is_err());
        assert!(validate(Path::new(MUSE), |_| Some(13_124_419_871)).is_err());
        for bad in [SECOND, "unknown.gguf", &format!("{MUSE}.partial"), &MUSE.to_lowercase()] {
            assert!(validate(Path::new(bad), |_| panic!("unexpected I/O")).is_err());
        }
    }

    #[test]
    fn compares_single_row_and_rejects_short_buffers() {
        let mut bytes = Vec::new();
        raptor_gguf::quant::quantize_q8_0(&[1.; 32], &mut bytes);
        let result = compare(GgmlType::Q8_0, &bytes, 32, 1).unwrap();
        assert_eq!(result.output.len(), 1);
        assert!(result.relative_error < 0.02);
        assert!(compare(GgmlType::Q8_0, &bytes, 32, 2).is_err());
        assert!(compare(GgmlType::Q8_0, &bytes, 33, 1).is_err());
        assert!(compare(GgmlType::Q8_0, &bytes, 0, 0).is_err());
    }
}
