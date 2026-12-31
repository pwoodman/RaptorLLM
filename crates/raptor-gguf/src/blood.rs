//! Materialize the checked descriptor spans returned by the Blood reader.
//! The mmap, strings and public GGUF values remain owned by this crate.
use super::*;

#[derive(Default)]
#[repr(C)]
struct Header {
    version: u64,
    tensors: usize,
    entries: usize,
    cursor: usize,
    data: u64,
    detail: usize,
}
#[derive(Default, Clone)]
#[repr(C)]
struct Attribute {
    begin: usize,
    end: usize,
    kind: u64,
    value: usize,
    limit: usize,
    element: u64,
    payload: u64,
}
#[derive(Default, Clone)]
#[repr(C)]
struct Tensor {
    begin: usize,
    end: usize,
    dims: u64,
    ne: [u64; 4],
    kind: u64,
    offset: u64,
    bytes: u64,
}

unsafe extern "C" {
    fn raptor_shard(b: *const u8, len: usize, part: &mut u32, count: &mut u32) -> usize;
    fn raptor_integer_array(b: *const u8, len: usize, kind: u64, out: *mut i64, n: usize) -> bool;
    fn raptor_float_array(b: *const u8, len: usize, kind: u64, out: *mut f64, n: usize) -> bool;
    fn raptor_string_ends(b: *const u8, len: usize, out: *mut usize, n: usize) -> bool;
    fn raptor_header(b: *const u8, len: usize, size: u64, h: &mut Header) -> u32;
    fn raptor_attributes(b: *const u8, len: usize, h: &mut Header, attrs: *mut Attribute, n: usize) -> u32;
    fn raptor_tensor_descriptors(b: *const u8, len: usize, size: u64, alignment: u64, h: &mut Header, table: *mut Tensor, n: usize) -> u32;
}

pub(super) fn split_name(path: &Path) -> Option<(String, u32, u32)> {
    let s = path.file_name()?.to_str()?;
    let (mut part, mut count) = (0, 0);
    let end = raptor_blood::checked(unsafe { raptor_shard(s.as_ptr(), s.len(), &mut part, &mut count) });
    (end != 0).then(|| (s[..end].to_owned(), part, count))
}

fn check(b: &[u8], code: u32, h: &Header, table: &[Tensor]) -> R<()> {
    let name = |start: usize, end: usize| String::from_utf8_lossy(&b[start..end]).into_owned();

    let tensor = || table.get(h.detail).map_or_else(String::new, |t| name(t.begin, t.end));
    Err(GgufError::Bad(match raptor_blood::checked(code) {
        0 => return Ok(()),
        1 => return Err(GgufError::Truncated),
        2 => "magic".into(),
        3 => format!("version {}", h.version),
        4 => "counts".into(),
        5 => "string too long".into(),
        6 => "array too large".into(),
        7 => "nested arrays".into(),
        8 => "metadata arrays too large".into(),
        9 => format!("unknown value type {}", h.detail),
        10 => "general.alignment is not a power of two".into(),
        11 => format!("n_dims {}", table[h.detail].dims),
        12 => format!("tensor {} has a zero dimension", tensor()),
        13 => format!("tensor {} dims overflow", tensor()),
        14 => format!("tensor {} offset not aligned", tensor()),
        15 => format!("tensor {} row length is not a multiple of its block size", tensor()),
        16 => format!("tensor {} byte size overflow", tensor()),
        17 => "data_offset overflow".into(),
        18 => format!("tensor {} offset overflow", tensor()),
        19 => format!("tensor {} out of bounds", tensor()),
        _ => "invalid GGUF descriptor".into(),
    }))
}

fn attributes(b: &[u8], file_len: u64) -> R<(Header, Vec<Attribute>)> {
    let mut h = Header::default();
    check(b, unsafe { raptor_header(b.as_ptr(), b.len(), file_len, &mut h) }, &h, &[])?;
    // Cap scratch by bytes already available, including during incremental reads.
    let mut attrs = vec![Attribute::default(); h.entries.min(b.len() / 12)];
    check(
        b,
        unsafe { raptor_attributes(b.as_ptr(), b.len(), &mut h, attrs.as_mut_ptr(), attrs.len()) },
        &h,
        &[],
    )?;
    Ok((h, attrs))
}

// Preserve every stored payload byte, including noncanonical bools and NaNs.
pub(crate) fn raw_metadata(path: &Path) -> R<Vec<(String, Vec<u8>)>> {
    let b = unsafe { Mmap::map(&File::open(path)?)? };
    let (_, attrs) = attributes(&b, b.len() as u64)?;
    Ok(attrs
        .into_iter()
        .map(|a| {
            let key = String::from_utf8_lossy(&b[a.begin..a.end]).into_owned();
            (key, b[a.end..a.limit].to_vec())
        })
        .collect())
}

impl Attribute {
    // Blood has checked every span and capped both the element count and
    // cumulative array storage before any allocation here.
    fn materialize(&self, b: &[u8]) -> R<Value> {
        let bits = self.payload;
        Ok(match self.kind {
            0 => Value::U8(bits as u8),
            1 => Value::I8(bits as i8),
            2 => Value::U16(bits as u16),
            3 => Value::I16(bits as i16),
            4 => Value::U32(bits as u32),
            5 => Value::I32(bits as i32),
            6 => Value::F32(f32::from_bits(bits as u32)),
            7 => Value::Bool(bits != 0),
            8 => Value::Str(String::from_utf8_lossy(&b[self.value + 8..self.limit]).into_owned()),
            9 => Value::Array(self.array(&b[self.value + 12..self.limit])?),
            10 => Value::U64(bits),
            11 => Value::I64(bits as i64),
            12 => Value::F64(f64::from_bits(bits)),
            _ => return Err(GgufError::Bad("invalid GGUF metadata descriptor".into())),
        })
    }

    fn array(&self, b: &[u8]) -> R<ArrayValue> {
        let n = self.payload as usize;
        match self.element {
            8 => {
                let mut out = Vec::with_capacity(n);
                let mut ends = [0usize; 1024];
                let mut cursor = 0;
                while out.len() < n {
                    let bytes = &b[cursor..];
                    let count = ends.len().min(n - out.len());
                    if !raptor_blood::checked(unsafe { raptor_string_ends(bytes.as_ptr(), bytes.len(), ends.as_mut_ptr(), count) }) {
                        return Err(GgufError::Truncated);
                    }
                    let mut start = 0;
                    for &end in &ends[..count] {
                        out.push(String::from_utf8_lossy(&bytes[start + 8..end]).into_owned());
                        start = end;
                    }
                    cursor += start;
                }
                Ok(ArrayValue::Strings(out))
            }
            6 | 12 => {
                let mut out = vec![0.; n];
                if !raptor_blood::checked(unsafe { raptor_float_array(b.as_ptr(), b.len(), self.element, out.as_mut_ptr(), n) }) {
                    return Err(GgufError::Truncated);
                }
                Ok(ArrayValue::Floats(out))
            }
            _ => {
                let mut out = vec![0; n];
                if !raptor_blood::checked(unsafe { raptor_integer_array(b.as_ptr(), b.len(), self.element, out.as_mut_ptr(), n) }) {
                    return Err(GgufError::Truncated);
                }
                Ok(ArrayValue::Ints(out))
            }
        }
    }
}

pub(super) fn parse_header(b: &[u8], file_len: u64) -> R<Parsed> {
    let (mut h, attrs) = attributes(b, file_len)?;
    let mut table = Vec::<Tensor>::new();
    let name = |start: usize, end: usize| String::from_utf8_lossy(&b[start..end]).into_owned();
    let mut kv = HashMap::new();
    let mut kv_order = Vec::new();
    for attr in attrs {
        let key = name(attr.begin, attr.end);
        let v = attr.materialize(b)?;
        kv_order.push(key.clone());
        if kv.insert(key.clone(), v).is_some() {
            return Err(GgufError::Bad(format!("duplicate metadata key {key}")));
        }
    }
    let alignment = kv.get("general.alignment").and_then(Value::as_u64).unwrap_or(32);
    table.resize(h.tensors.min((b.len() - h.cursor) / 12), Tensor::default());
    check(
        b,
        unsafe { raptor_tensor_descriptors(b.as_ptr(), b.len(), file_len, alignment, &mut h, table.as_mut_ptr(), table.len()) },
        &h,
        &table,
    )?;
    let tensors = table
        .into_iter()
        .map(|t| TensorInfo {
            name: name(t.begin, t.end),
            ne: t.ne,
            n_dims: t.dims as u32,
            ty: GgmlType::from_u32(t.kind as u32),
            offset: t.offset,
            n_bytes: t.bytes,
        })
        .collect();
    Ok(Parsed {
        mmap: no_data()?,
        file_len,
        version: h.version as u32,
        alignment,
        data_offset: h.data,
        kv,
        kv_order,
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Use actual GGUF descriptors rather than an extra per-type FFI entry.
    // Two rows make a half-block row have an integral total block count,
    // so checking only the total element count cannot pass this fixture.
    fn descriptor(kind: u32, columns: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.push(b't');
        b.extend(2u32.to_le_bytes());
        b.extend(columns.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(kind.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b
    }

    #[test]
    fn all_ggml_block_layouts_match_the_cpu_reader() {
        // Includes retired codes, gaps, PTQ1_0 and values that would alias
        // valid formats if the GGUF tag were truncated to eight or 16 bits.
        for kind in (0u32..=255).chain([256, 256 + 18, 65536 + 143, u32::MAX]) {
            let ty = GgmlType::from_u32(kind);
            let (elements, width) = ty.block().unwrap_or((1, 0));
            let b = descriptor(kind, elements as u64);
            let file_len = b.len().next_multiple_of(32) as u64 + 2 * width as u64;
            let reference = reference_header(&b, file_len).unwrap();
            let actual = parse_header(&b, file_len).unwrap();
            assert_eq!(actual.data_offset, reference.data_offset, "{ty:?}");
            let expected = &reference.tensors[0];
            let tensor = &actual.tensors[0];
            assert_eq!(tensor.ty, ty);
            assert_eq!(tensor.ne, expected.ne, "{ty:?}");
            assert_eq!(tensor.n_bytes, expected.n_bytes, "{ty:?}");
            assert_eq!(tensor.n_bytes, 2 * width as u64, "{ty:?}");
            if elements > 1 {
                let partial = descriptor(kind, (elements / 2) as u64);
                assert!(reference_header(&partial, file_len).is_err(), "{ty:?}");
                assert!(parse_header(&partial, file_len).is_err(), "{ty:?}");
            }
            if width != 0 {
                assert!(reference_header(&b, file_len - 1).is_err(), "{ty:?}");
                assert!(parse_header(&b, file_len - 1).is_err(), "{ty:?}");
            }
        }
    }

    #[test]
    fn shard_suffix_matches_reference() {
        for name in [
            "a-00001-of-00001.gguf",
            "dir/x-y-12345-of-99999.gguf",
            "q-00001-of-00002.gguf",
            "q-00003-of-00002.gguf",
            "q-00000-of-00002.gguf",
            "x-00001-of-00002.GGUF",
            "x-00001-of-00002.gguf.part",
            "x-00001-of-00x02.gguf",
            "-00001-of-00002.gguf",
            "model.gguf",
            "x-00001-OF-00002.gguf",
        ] {
            let path = Path::new(name);
            assert_eq!(split_name(path), reference_split_name(path), "{name}");
        }
    }

    #[test]
    fn typed_metadata_matches_reference_even_across_partial_headers() {
        fn string(buf: &mut Vec<u8>, text: &[u8]) {
            buf.extend((text.len() as u64).to_le_bytes());
            buf.extend(text);
        }
        let mut buf = b"GGUF".to_vec();
        buf.extend(3u32.to_le_bytes());
        buf.extend(0u64.to_le_bytes());
        buf.extend(24u64.to_le_bytes());
        for array in [false, true] {
            for (tag, width) in [
                (0u32, 1),
                (1, 1),
                (2, 2),
                (3, 2),
                (4, 4),
                (5, 4),
                (6, 4),
                (7, 1),
                (8, 0),
                (10, 8),
                (11, 8),
                (12, 8),
            ] {
                string(&mut buf, format!("{tag}.{array}").as_bytes());
                if array {
                    buf.extend(9u32.to_le_bytes());
                }
                buf.extend(tag.to_le_bytes());
                if array {
                    buf.extend(3u64.to_le_bytes());
                }
                for &byte in &[255, 0, 128] {
                    if tag == 8 {
                        string(&mut buf, &[byte, 65]);
                    } else {
                        buf.extend(vec![byte; width]);
                    }
                    if !array {
                        break;
                    }
                }
            }
        }
        let size = buf.len() as u64;
        for end in 0..buf.len() {
            let prefix = &buf[..end];
            assert!(matches!(parse_header(prefix, size), Err(GgufError::Truncated)), "prefix {end}");
            assert!(matches!(reference_header(prefix, size), Err(GgufError::Truncated)));
        }
        let a = reference_header(&buf, size).unwrap();
        let b = parse_header(&buf, size).unwrap();
        assert_eq!(a.kv_order, b.kv_order);
        for k in &a.kv_order {
            assert_eq!(format!("{:?}", a.kv[k]), format!("{:?}", b.kv[k]), "{k}");
        }
    }
}
