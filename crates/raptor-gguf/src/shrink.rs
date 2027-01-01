//! Make a single-file Q3_K copy while preserving every unselected tensor verbatim.
use crate::gguf::{raw_metadata, GgufError, GgufFile, TensorInfo};
use crate::quant::{dequantize_row, quantize_q3_k, GgmlType, QK_K};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const FTYPE_Q3_K_S: u32 = 11;
const TYPE_KEY: &str = "general.file_type";

#[cfg(feature = "blood")]
mod policy {
    use super::*;
    use raptor_blood::checked;

    unsafe extern "C" {
        fn raptor_shrink_tensor(name: *const u8, len: usize, rank: u32, cols: u64, rows: u64, size: u64, readable: bool) -> u64;
        fn raptor_shrink_estimate(total: u64, saved: u64) -> u64;
        fn raptor_shrink_suffix(tag: *const u8, len: usize) -> bool;
    }

    pub fn target(t: &TensorInfo) -> u64 {
        // Both strings stay borrowed for the duration of their read-only calls.
        checked(unsafe {
            raptor_shrink_tensor(
                t.name.as_ptr(),
                t.name.len(),
                t.n_dims,
                t.ne[0],
                t.ne[1],
                t.n_bytes,
                t.ty.dequant_supported(),
            )
        })
    }

    pub fn estimate(total: u64, saved: u64) -> u64 {
        checked(unsafe { raptor_shrink_estimate(total, saved) })
    }

    pub fn suffix(tag: &str) -> bool {
        checked(unsafe { raptor_shrink_suffix(tag.as_ptr(), tag.len()) })
    }
}

#[cfg(not(feature = "blood"))]
mod policy {
    use super::*;

    pub fn target(t: &TensorInfo) -> u64 {
        let mut parts = t.name.split('.');
        let layer =
            matches!(parts.next(), Some("blk")) && parts.next().is_some_and(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()));
        let projection = matches!(
            parts.next(),
            Some("attn_q" | "attn_gate" | "attn_output" | "attn_qkv" | "ffn_gate" | "ffn_up" | "ffn_down")
        );
        if !layer || !projection || parts.next() != Some("weight") || parts.next().is_some() || t.n_dims != 2 || !t.ty.dequant_supported() {
            return 0;
        }
        let (values, bytes) = GgmlType::Q3K.block().unwrap();
        let blocks = t.ne[0] / values as u64;
        let size = blocks.saturating_mul(bytes as u64).saturating_mul(t.ne[1]);
        if t.ne[0].is_multiple_of(values as u64) && size < t.n_bytes {
            size
        } else {
            0
        }
    }

    pub fn estimate(total: u64, saved: u64) -> u64 {
        if saved > total / 20 {
            total.saturating_sub(saved)
        } else {
            0
        }
    }

    pub fn suffix(tag: &str) -> bool {
        match tag.to_ascii_lowercase().as_bytes() {
            b"f16" | b"bf16" | b"f32" | [b'i', b'q', b'0'..=b'9', ..] => true,
            [b'q', b'0'..=b'9', rest @ ..] => rest.contains(&b'_'),
            _ => false,
        }
    }
}

fn aligned(n: u64, alignment: u64) -> Result<u64, GgufError> {
    n.checked_next_multiple_of(alignment)
        .ok_or_else(|| GgufError::Bad("GGUF offset overflow".into()))
}

// Estimates and the writer share a single pass over the source descriptors.
// Each offset is relative to the new, merged data section.
fn layout(g: &GgufFile) -> Result<(Vec<TensorInfo>, u64), GgufError> {
    let mut result = g.tensors.clone();
    let mut saved = 0u64;
    let mut position = 0u64;
    for t in &mut result {
        if t.ty.block().is_none() {
            return Err(GgufError::Bad(format!("unknown type {} for {}", t.ty.name(), t.name)));
        }
        let target = policy::target(t);
        if target != 0 {
            saved = saved
                .checked_add(t.n_bytes - target)
                .ok_or_else(|| GgufError::Bad("GGUF savings overflow".into()))?;
            t.ty = GgmlType::Q3K;
            t.n_bytes = target;
        }
        t.offset = position;
        position = position
            .checked_add(aligned(t.n_bytes, g.alignment)?)
            .ok_or_else(|| GgufError::Bad("GGUF size overflow".into()))?;
    }
    Ok((result, saved))
}

/// Header-only estimate for the fit advisor. Padding and metadata sizes are approximate.
pub fn shrunk_header(g: &GgufFile) -> Option<GgufFile> {
    let (tensors, saved) = layout(g).ok()?;
    let length = policy::estimate(g.file_len(), saved);
    if length == 0 {
        return None;
    }
    g.with_tensors(tensors, length).ok()
}

pub fn output_name(src: &Path) -> PathBuf {
    let stem = crate::split_name(src)
        .map(|(name, _, _)| name)
        .unwrap_or_else(|| src.file_stem().unwrap_or_default().to_string_lossy().into_owned());
    let base = stem
        .rsplit_once(['.', '-'])
        .filter(|(prefix, tag)| !prefix.is_empty() && policy::suffix(tag))
        .map_or(&*stem, |(prefix, _)| prefix);
    src.with_file_name(format!("{base}-Q3_K_S.gguf"))
}

fn put_str(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
}

fn header(g: &GgufFile, tensors: &[TensorInfo]) -> Result<Vec<u8>, GgufError> {
    let mut fields = raw_metadata(&g.path)?;
    fields.retain(|(name, _)| name != TYPE_KEY && !name.starts_with("split."));
    fields.push((TYPE_KEY.into(), [4u32.to_le_bytes(), FTYPE_Q3_K_S.to_le_bytes()].concat()));
    let mut data = b"GGUF".to_vec();
    data.extend(3u32.to_le_bytes());
    data.extend((tensors.len() as u64).to_le_bytes());
    data.extend((fields.len() as u64).to_le_bytes());
    for (name, value) in fields {
        put_str(&mut data, &name);
        data.extend(value);
    }
    for descriptor in tensors {
        put_str(&mut data, &descriptor.name);
        data.extend(descriptor.n_dims.to_le_bytes());
        data.extend(descriptor.ne.iter().take(descriptor.n_dims as usize).flat_map(|n| n.to_le_bytes()));
        data.extend(descriptor.ty.id().to_le_bytes());
        data.extend(descriptor.offset.to_le_bytes());
    }
    Ok(data)
}

// Every supported input block divides QK_K. Parallelize by disjoint runs of
// output blocks, bounding scratch independently of the matrix dimensions.
fn encode(out: &mut impl Write, t: &TensorInfo, src: &[u8]) -> Result<(), GgufError> {
    const WINDOW: usize = 1 << 17;
    let input = t.ty.row_bytes(QK_K).unwrap();
    let stride = GgmlType::Q3K.row_bytes(QK_K).unwrap();
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let mut buffer = vec![0; stride * (src.len() / input).min(WINDOW)];
    for chunk in src.chunks(input * WINDOW) {
        let count = chunk.len() / input;
        let batch = count.div_ceil(workers).max(128);
        let bytes = &mut buffer[..count * stride];
        std::thread::scope(|scope| {
            let mut threads = Vec::new();
            for (from, into) in chunk.chunks(batch * input).zip(bytes.chunks_mut(batch * stride)) {
                threads.push(scope.spawn(move || {
                    let mut values = [0.0; QK_K];
                    for (block, dest) in from.chunks_exact(input).zip(into.chunks_exact_mut(stride)) {
                        dequantize_row(t.ty, block, &mut values, QK_K);
                        if !values.iter().all(|x| x.is_finite()) {
                            return Err(GgufError::Bad(format!("non-finite values in {}", t.name)));
                        }
                        quantize_q3_k(&values, dest);
                    }
                    Ok(())
                }));
            }
            for thread in threads {
                thread.join().unwrap()?;
            }
            Ok::<_, GgufError>(())
        })?;
        out.write_all(bytes)?;
    }
    Ok(())
}

fn pad(out: &mut impl Write, size: u64, alignment: u64) -> Result<(), GgufError> {
    use std::io::Read;
    std::io::copy(&mut std::io::repeat(0).take(aligned(size, alignment)? - size), out)?;
    Ok(())
}

fn write(file: File, g: &GgufFile, tensors: &[TensorInfo], progress: &mut dyn FnMut(u64, u64)) -> Result<(), GgufError> {
    let total = g
        .tensors
        .iter()
        .try_fold(0u64, |sum, t| sum.checked_add(t.n_bytes))
        .ok_or_else(|| GgufError::Bad("GGUF input size overflow".into()))?;
    let mut out = BufWriter::new(file);
    let metadata = header(g, tensors)?;
    out.write_all(&metadata)?;
    pad(&mut out, metadata.len() as u64, g.alignment)?;
    let mut done = 0;
    for (original, target) in g.tensors.iter().zip(tensors) {
        let data = g.tensor_data(original);
        if original.ty == target.ty {
            out.write_all(data)?;
        } else {
            encode(&mut out, original, data)?;
        }
        pad(&mut out, target.n_bytes, g.alignment)?;
        done += original.n_bytes;
        progress(done, total);
    }
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}

/// Validate the completed copy before publishing. Never truncate someone else's partial file.
pub fn shrink(src: &Path, dst: &Path, progress: &mut dyn FnMut(u64, u64)) -> Result<(), GgufError> {
    let model = GgufFile::open_as_stored(src)?;
    let (tensors, saved) = layout(&model)?;
    if saved == 0 {
        return Err(GgufError::Bad("no matrix would get smaller as Q3_K".into()));
    }
    let partial = dst.with_added_extension("partial");
    if dst.try_exists()? {
        return Err(GgufError::Bad(format!("{} exists already", dst.display())));
    }
    let file = File::create_new(&partial)?;
    let result = (|| {
        write(file, &model, &tensors, progress)?;
        GgufFile::open_as_stored(&partial)?;
        // A new link publishes the verified data without replacing a competing
        // writer's destination. On volumes without hard links, reserve the name
        // exclusively before moving the finished file into place.
        if fs::hard_link(&partial, dst).is_err() {
            File::create_new(dst)?;
            if let Err(error) = fs::rename(&partial, dst) {
                let _ = fs::remove_file(dst);
                return Err(error.into());
            }
        }
        Ok(())
    })();
    let _ = fs::remove_file(partial);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_advisory_threshold() {
        for (input, stem) in [
            ("plain.gguf", "plain"),
            ("a.b-Q4_K_M.gguf", "a.b"),
            ("旅.iQ4_XS.gguf", "旅"),
            ("model-BF16-00001-of-00003.gguf", "model"),
            ("test-Qwen3.gguf", "test-Qwen3"),
            ("test-Q4.gguf", "test-Q4"),
            ("test-F16.gguf", "test"),
        ] {
            assert_eq!(output_name(Path::new(input)), PathBuf::from(format!("{stem}-Q3_K_S.gguf")));
        }
        assert_eq!(policy::estimate(200, 10), 0);
        assert_eq!(policy::estimate(200, 11), 189);
        assert_eq!(policy::estimate(200, u64::MAX), 0);
    }

    #[test]
    fn only_complete_dense_projections_shrink() {
        let mut t = TensorInfo {
            name: String::new(),
            ne: [512, 3, 1, 1],
            n_dims: 2,
            ty: GgmlType::F32,
            offset: 0,
            n_bytes: 6144,
        };
        for projection in ["attn_q", "attn_gate", "attn_output", "attn_qkv", "ffn_gate", "ffn_up", "ffn_down"] {
            t.name = format!("blk.5.{projection}.weight");
            assert_eq!(policy::target(&t), 660);
        }
        for invalid in [
            "blk.0.attn_v.weight",
            "blk.x.ffn_up.weight",
            "blk..ffn_up.weight",
            "output.weight",
            "blk.0.ffn_up.weight.bias",
        ] {
            t.name = invalid.into();
            assert_eq!(policy::target(&t), 0);
        }
        t.name = "blk.2.ffn_up.weight".into();
        t.n_dims = 3;
        assert_eq!(policy::target(&t), 0);
        t.n_dims = 2;
        t.ne[1] = u64::MAX;
        assert_eq!(policy::target(&t), 0);
        t.ne[1] = 3;
        t.ty = GgmlType::I32;
        assert_eq!(policy::target(&t), 0);
    }

    // Three dense f32 matrices with an opaque signed array in the metadata.
    fn fixture() -> Vec<u8> {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes());
        data.extend(3u64.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        put_str(&mut data, TYPE_KEY);
        data.extend(4u32.to_le_bytes());
        data.extend(0u32.to_le_bytes());
        put_str(&mut data, "x.shorts");
        data.extend(9u32.to_le_bytes());
        data.extend(3u32.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        data.extend([1, 0, 255, 255]);
        let mut offset = 0u64;
        for (name, width) in [("ffn_up", 512u64), ("attn_k", 256), ("ffn_down", 96)] {
            put_str(&mut data, &format!("blk.1.{name}.weight"));
            data.extend(2u32.to_le_bytes());
            data.extend(width.to_le_bytes());
            data.extend(7u64.to_le_bytes());
            data.extend(0u32.to_le_bytes());
            data.extend(offset.to_le_bytes());
            offset += 7 * width * 4;
        }
        data.resize(data.len().next_multiple_of(32), 0);
        data.extend((0..offset / 4).flat_map(|i| ((i as f32 * 0.125).sin()).to_le_bytes()));
        data
    }

    #[test]
    fn validate_copy_preservation_progress_and_failure_cleanup() {
        let dir = std::env::temp_dir().join(format!("raptor-q3-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let src = dir.join("source.gguf");
        let dst = dir.join("result.gguf");
        let partial = dst.with_added_extension("partial");
        fs::write(&src, fixture()).unwrap();
        fs::write(&partial, b"in use").unwrap();
        assert!(shrink(&src, &dst, &mut |_, _| {}).is_err());
        assert_eq!(fs::read(&partial).unwrap(), b"in use");
        fs::remove_file(&partial).unwrap();
        assert!(shrink(&src, &dst, &mut |n, total| {
            if n == total {
                fs::write(&dst, b"competing writer").unwrap();
            }
        })
        .is_err());
        assert_eq!(fs::read(&dst).unwrap(), b"competing writer");
        fs::remove_file(&dst).unwrap();
        let mut progress = Vec::new();
        shrink(&src, &dst, &mut |n, total| progress.push((n, total))).unwrap();
        assert_eq!(progress, [(14336, 24192), (21504, 24192), (24192, 24192)]);
        assert!(!partial.exists());
        let original = GgufFile::open(&src).unwrap();
        let copy = GgufFile::open(&dst).unwrap();
        assert_eq!(copy.get_u64(TYPE_KEY), Some(11));
        assert_eq!(copy.ints("x.shorts"), Some(&vec![1, -1]));
        let preview = shrunk_header(&original).unwrap();
        for (a, b) in preview.tensors.iter().zip(&copy.tensors) {
            assert_eq!((a.ty, a.n_bytes, a.offset), (b.ty, b.n_bytes, b.offset));
        }
        assert_eq!(copy.tensors[0].ty, GgmlType::Q3K);
        let values = original.tensor_to_f32(&original.tensors[0]);
        let mut expected = vec![0; 14 * 110];
        quantize_q3_k(&values, &mut expected);
        assert_eq!(copy.tensor_data(&copy.tensors[0]), expected);
        let decoded = copy.tensor_to_f32(&copy.tensors[0]);
        let error: f32 = values.iter().zip(decoded).map(|(a, b)| (a - b).powi(2)).sum();
        assert!(error < values.iter().map(|x| x * x).sum::<f32>() * 0.05);
        for i in [1, 2] {
            assert_eq!(original.tensor_data(&original.tensors[i]), copy.tensor_data(&copy.tensors[i]));
        }
        assert!(shrunk_header(&copy).is_none());
        assert!(shrink(&dst, &dir.join("repeat.gguf"), &mut |_, _| {}).is_err());
        assert!(shrink(&src, &dst, &mut |_, _| {}).is_err());
        let mut broken = fixture();
        let at = original.data_offset as usize;
        broken[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        drop((original, copy));
        fs::write(&src, broken).unwrap();
        fs::remove_file(&dst).unwrap();
        assert!(shrink(&src, &dst, &mut |_, _| {}).is_err());
        assert!(!partial.exists() && !dst.exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
