//! In-memory package parts for Office, OpenDocument and EPUB attachments.
//! The ZIP library owns format parsing, compression and checksum verification.
//! Relationship names are lookup keys only. Nothing is extracted to disk.
use ::zip::{CompressionMethod, ZipArchive};
use std::cell::{Cell, RefCell};
use std::io::{Cursor, Read};

pub(crate) struct Zip<'a> {
    package: RefCell<ZipArchive<Cursor<&'a [u8]>>>,
    expanded: Cell<u64>,
}

fn claim(expanded: &mut u64, size: u64) -> Result<(), String> {
    #[cfg(feature = "blood")]
    let status = {
        unsafe extern "C" {
            fn raptor_document_claim(expanded: *mut u64, size: u64) -> u8;
        }
        raptor_blood::checked(unsafe { raptor_document_claim(expanded, size) })
    };
    #[cfg(not(feature = "blood"))]
    let status = if size > 64 << 20 {
        1
    } else if *expanded > (256 << 20) - size {
        2
    } else {
        *expanded += size;
        0
    };
    match status {
        0 => Ok(()),
        1 => Err("Document part exceeds 64 MiB".into()),
        _ => Err("Document parts add up to more than 256 MiB".into()),
    }
}

impl<'a> Zip<'a> {
    pub(crate) fn open(bytes: &'a [u8]) -> Result<Self, String> {
        let mut package = ZipArchive::new(Cursor::new(bytes)).map_err(|_| "Invalid ZIP directory")?;
        if package.len() > u16::MAX as usize || package.has_overlapping_entries().map_err(|_| "Invalid ZIP offsets")? {
            return Err("Invalid ZIP part table".into());
        }
        Ok(Self {
            package: RefCell::new(package),
            expanded: Cell::new(0),
        })
    }

    pub(crate) fn has(&self, name: &str) -> bool {
        self.package.borrow().index_for_name(name).is_some()
    }

    pub(crate) fn read(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        let mut archive = self.package.borrow_mut();
        let Some(index) = archive.index_for_name(name) else {
            return Ok(None);
        };
        let entry = archive.by_index(index).map_err(|_| "Unreadable ZIP part")?;
        if !entry.is_file() || entry.encrypted() || !matches!(entry.compression(), CompressionMethod::Stored | CompressionMethod::Deflated)
        {
            return Err("Unsupported ZIP part".into());
        }
        let declared = entry.size();
        let mut total = self.expanded.get();
        claim(&mut total, declared)?;
        self.expanded.set(total);
        // The size field is untrusted. Allow one extra byte to detect an
        // understated length and force the reader's EOF checksum check.
        let mut bytes = Vec::new();
        entry.take(declared + 1).read_to_end(&mut bytes).map_err(|_| "Corrupt ZIP part")?;
        if bytes.len() as u64 != declared {
            return Err("ZIP part length mismatch".into());
        }
        Ok(Some(bytes))
    }

    pub(crate) fn text(&self, name: &str) -> Result<Option<String>, String> {
        self.read(name)
            .map(|part| part.map(|bytes| String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())))
    }
}

// Fragments refer to locations within an EPUB chapter. Split before decoding
// so an encoded '#' in an actual filename survives.
pub(crate) fn resolve(base: &str, target: &str) -> String {
    let path = target.split_once('#').map_or(target, |(part, _)| part);
    let decoded = percent_encoding::percent_decode_str(path).decode_utf8_lossy();
    if decoded.contains('\0') || decoded.contains("://") || decoded.starts_with("//") {
        return String::new();
    }
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_document_target(base: *const u8, n: usize, target: *const u8, m: usize, output: *mut u8, capacity: usize) -> usize;
        }
        let mut output = vec![0; base.len() + decoded.len() + 1];
        let size = raptor_blood::checked(unsafe {
            raptor_document_target(
                base.as_ptr(),
                base.len(),
                decoded.as_ptr(),
                decoded.len(),
                output.as_mut_ptr(),
                output.len(),
            )
        });
        output.truncate(size);
        String::from_utf8(output).expect("Blood returned an invalid package key")
    }
    #[cfg(not(feature = "blood"))]
    {
        let folder = base.rsplit_once('/').map_or("", |(dir, _)| dir);
        let prefix = if decoded.starts_with('/') { "" } else { folder };
        let mut key = Vec::new();
        for component in prefix.split('/').chain(decoded.split('/')) {
            if component == ".." {
                key.pop();
            } else if !matches!(component, "" | ".") {
                key.push(component);
            }
        }
        key.join("/")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::zip::{write::SimpleFileOptions, ZipWriter};
    use std::io::Write;

    fn archive(method: CompressionMethod) -> Vec<u8> {
        let mut w = ZipWriter::new(Cursor::new(Vec::new()));
        w.start_file("part.txt", SimpleFileOptions::default().compression_method(method))
            .unwrap();
        w.write_all(b"abcdef").unwrap();
        w.finish().unwrap().into_inner()
    }

    #[test]
    fn stored_and_deflated_parts_share_one_read_limit() {
        for method in [CompressionMethod::Stored, CompressionMethod::Deflated] {
            let data = archive(method);
            let parts = Zip::open(&data).unwrap();
            assert!(parts.has("part.txt"));
            assert_eq!(parts.read("absent").unwrap(), None);
            parts.expanded.set((256 << 20) - 6);
            assert_eq!(parts.text("part.txt").unwrap().as_deref(), Some("abcdef"));
            assert!(parts.read("part.txt").unwrap_err().contains("add up"));
            assert_eq!(parts.expanded.get(), 256 << 20);
        }
        let mut bytes = 0;
        assert!(claim(&mut bytes, (64 << 20) + 1).is_err());
        assert_eq!(bytes, 0);
        for _ in 0..4 {
            claim(&mut bytes, 64 << 20).unwrap();
        }
        assert!(claim(&mut bytes, 1).is_err());
    }

    #[test]
    fn checksum_and_directory_damage_are_errors() {
        let mut bytes = archive(CompressionMethod::Stored);
        let offset = bytes.windows(6).position(|s| s == b"abcdef").unwrap();
        bytes[offset] ^= 1;
        assert!(Zip::open(&bytes).unwrap().read("part.txt").is_err());
        assert!(Zip::open(&bytes[..offset]).is_err());
    }

    #[test]
    fn links_use_package_paths_even_on_windows() {
        let base = "book/sections/chapter.opf";
        assert_eq!(resolve(base, "../text/a%20b.xhtml#first"), "book/text/a b.xhtml");
        assert_eq!(resolve(base, "/text/a%23b.xhtml"), "text/a#b.xhtml");
        assert_eq!(resolve(base, "../../../root.xml"), "root.xml");
        assert_eq!(resolve(base, "./x.xml"), "book/sections/x.xml");
        assert_eq!(resolve("book.opf", "word.xml"), "word.xml");
        assert_eq!(resolve(base, "https://example.org/x.xml"), "");
    }
}
