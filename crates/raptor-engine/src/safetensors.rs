//! Indexed reads of SafeTensors matrices for LoRA and draft heads.
//! https://github.com/safetensors/safetensors#format
use serde_json::value::RawValue;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

pub(crate) struct Safetensors {
    stream: std::sync::Mutex<File>,
    directory: BTreeMap<String, Box<RawValue>>,
    data_start: u64,
    available: u64,
}

#[repr(C)]
#[derive(Default)]
struct Region {
    rows: u64,
    columns: u64,
    start: u64,
    end: u64,
    stride: u64,
}

impl Region {
    #[cfg(feature = "blood")]
    fn parse(record: &RawValue, bytes: u64) -> Option<Self> {
        unsafe extern "C" {
            fn raptor_matrix_range(json: *const u8, len: usize, available: u64, region: &mut Region) -> bool;
        }
        let json = record.get();
        let mut region = Self::default();
        // SAFETY: JSON is borrowed for this call only. Region contains five C-layout u64 fields.
        raptor_blood::checked(unsafe { raptor_matrix_range(json.as_ptr(), json.len(), bytes, &mut region) }).then_some(region)
    }

    #[cfg(not(feature = "blood"))]
    fn parse(record: &RawValue, bytes: u64) -> Option<Self> {
        #[derive(serde::Deserialize)]
        struct Entry {
            shape: [u32; 2],
            data_offsets: [u64; 2],
            dtype: String,
        }
        let Entry {
            shape: [r, c],
            data_offsets: [start, end],
            dtype,
        } = serde_json::from_str(record.get()).ok()?;
        let (rows, columns) = (u64::from(r), u64::from(c));
        let stride = match dtype.as_str() {
            "BF16" => 2,
            "F32" => 4,
            _ => return None,
        };
        let len = (rows * columns).checked_mul(stride)?;
        (len != 0 && end <= bytes && start.checked_add(len)? == end).then_some(Self {
            rows,
            columns,
            start,
            end,
            stride,
        })
    }
}

pub(crate) struct Matrix {
    pub rows: usize,
    pub cols: usize,
    elements: Storage,
}
enum Storage {
    Short(Vec<u16>),
    Full(Vec<f32>),
}

impl Matrix {
    pub fn at(&self, row: usize, col: usize) -> f32 {
        debug_assert!(row < self.rows && col < self.cols);
        let index = row * self.cols + col;
        match &self.elements {
            Storage::Short(v) => half::bf16::from_bits(u16::from_le(v[index])).to_f32(),
            Storage::Full(v) => f32::from_le_bytes(v[index].to_ne_bytes()),
        }
    }
}

fn read_array<T: bytemuck::Pod>(mut source: impl Read, count: usize) -> io::Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(count).map_err(io::Error::other)?;
    data.resize(count, T::zeroed());
    source.read_exact(bytemuck::cast_slice_mut(&mut data))?;
    Ok(data)
}

impl Safetensors {
    pub fn open(path: &Path) -> Option<Result<Self, String>> {
        let stream = match File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
            Err(e) => return Some(Err(format!("{}: {e}", path.display()))),
        };
        Some(Self::index(stream).map_err(|error| format!("{}: {error}", path.display())))
    }

    fn index(mut stream: File) -> io::Result<Self> {
        let mut prefix = [0; 8];
        stream.read_exact(&mut prefix)?;
        let size = u64::from_le_bytes(prefix);
        let remaining = stream.metadata()?.len().saturating_sub(8);
        if !(2..=16 * 1024 * 1024).contains(&size) || size > remaining {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let directory = serde_json::from_slice(&read_array::<u8>(&mut stream, size as usize)?)?;
        Ok(Self {
            stream: std::sync::Mutex::new(stream),
            directory,
            data_start: 8 + size,
            available: remaining - size,
        })
    }

    fn region(&self, name: &str) -> Result<Region, String> {
        let entry = self.directory.get(name).ok_or_else(|| format!("Missing tensor {name}"))?;
        Region::parse(entry, self.available.min((1 << 40) - 1)).ok_or_else(|| format!("Invalid BF16 or F32 matrix {name}"))
    }

    pub fn shape(&self, name: &str) -> Result<(usize, usize), String> {
        let span = self.region(name)?;
        Ok((span.rows as usize, span.columns as usize))
    }

    /// Only read the vocabulary used by the target, even when the adapter has padding.
    pub fn matrix_prefix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        let span = self.region(name)?;
        if rows == 0 || cols == 0 || rows > span.rows as usize || cols > span.columns as usize {
            return Err(format!("Unexpected shape for {name}"));
        }
        debug_assert_eq!(span.end - span.start, span.rows * span.columns * span.stride);
        let count = rows.checked_mul(cols).ok_or_else(|| format!("Matrix too large: {name}"))?;
        // Keep seek and read together even for concurrent adapter requests.
        let mut cursor = self.stream.lock().map_err(|e| e.to_string())?;
        let input = &mut *cursor;
        input
            .seek(SeekFrom::Start(self.data_start + span.start))
            .map_err(|e| e.to_string())?;
        fn read_prefix<T: bytemuck::Pod>(file: &mut File, count: usize, cols: usize, pitch: usize) -> io::Result<Vec<T>> {
            if cols == pitch {
                return read_array(file, count);
            }
            let mut data = Vec::<T>::new();
            data.try_reserve_exact(count).map_err(io::Error::other)?;
            data.resize(count, T::zeroed());
            let skip = ((pitch - cols) * size_of::<T>()) as i64;
            for (i, row) in data.chunks_exact_mut(cols).enumerate() {
                if i != 0 {
                    file.seek_relative(skip)?;
                }
                file.read_exact(bytemuck::cast_slice_mut(row))?;
            }
            Ok(data)
        }
        let pitch = span.columns as usize;
        let elements = match span.stride {
            2 => read_prefix(input, count, cols, pitch).map(Storage::Short),
            4 => read_prefix(input, count, cols, pitch).map(Storage::Full),
            _ => unreachable!(),
        }
        .map_err(|e| format!("{name}: {e}"))?;
        Ok(Matrix { rows, cols, elements })
    }

    #[cfg(any(feature = "vulkan", test))]
    pub fn matrix(&self, name: &str) -> Result<Matrix, String> {
        let (rows, cols) = self.shape(name)?;
        self.matrix_prefix(name, rows, cols)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_order_mixed_width_and_invalid_shapes() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("raptor-matrix-{}-{stamp}.test", std::process::id()));
        let header = br#"{
            "padded":{"shape":[2,2],"data_offsets":[0,8],"dtype":"BF16"},
            "single":{"shape":[1,1],"data_offsets":[4,8],"dtype":"F32"},
            "pair":{"shape":[2,1],"data_offsets":[0,4],"dtype":"BF16"},
            "rank3":{"shape":[1,1,1],"data_offsets":[0,4],"dtype":"F32"},
            "huge":{"shape":[4294967295,4294967295],"data_offsets":[0,4],"dtype":"F32"},
            "past":{"shape":[1,1],"data_offsets":[6,10],"dtype":"F32"},
            "tag":{"shape":[1,1],"data_offsets":[4,8],"dtype":{"F32":null}},
            "short":{"shape":[1,2],"data_offsets":[0,4],"dtype":"F32"}
        }"#;
        let bytes = [
            (header.len() as u64).to_le_bytes().as_slice(),
            header,
            &[0, 0x3f, 0x80, 0xbf],
            &3.25f32.to_le_bytes(),
        ]
        .concat();
        use std::io::Write;
        File::create_new(&path).unwrap().write_all(&bytes).unwrap();
        {
            let reader = Safetensors::open(&path).unwrap().unwrap();
            assert_eq!(reader.matrix("single").unwrap().at(0, 0), 3.25);
            assert!(reader.matrix_prefix("single", 2, 1).is_err());
            let slice = reader.matrix_prefix("padded", 2, 1).unwrap();
            assert_eq!((slice.at(0, 0), slice.at(1, 0)), (0.5, 0.0));
            let v = reader.matrix("pair").unwrap();
            assert_eq!((v.rows, v.cols, v.at(0, 0), v.at(1, 0)), (2, 1, 0.5, -1.0));
            std::thread::scope(|scope| {
                for (name, expected) in [("pair", 0.5), ("single", 3.25)] {
                    let shared = &reader;
                    scope.spawn(move || {
                        for _ in 0..32 {
                            assert_eq!(shared.matrix(name).unwrap().at(0, 0), expected);
                        }
                    });
                }
            });
            for name in ["missing", "rank3", "huge", "past", "short", "tag"] {
                assert!(reader.matrix(name).is_err(), "{name}");
            }
        }
        for n in [0, 7, 8, 9, header.len()] {
            std::fs::write(&path, &bytes[..n]).unwrap();
            assert!(Safetensors::open(&path).unwrap().is_err());
        }
        std::fs::remove_file(&path).unwrap();
        assert!(Safetensors::open(&path).is_none());
    }
}
