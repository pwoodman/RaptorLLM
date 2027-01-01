//! The distribution ABI borrows buffers for a single synchronous call.
//! Load only the embedded image, never a DLL next to an uninstalled setup.
#![cfg(feature = "blood")]
use anyhow::{ensure, Result};
use libloading::Library;
use std::{fs, io::Write};

#[derive(serde::Deserialize)]
pub struct Entry {
    pub source: String,
    pub name: String,
    pub value: String,
    pub mode: u32,
}

#[derive(serde::Deserialize)]
pub struct Plan {
    pub first: String,
    pub second: String,
    pub entries: Vec<Entry>,
    pub menu: String,
    pub shortcuts: Vec<String>,
}

// Fields drop in order. Unload before removing the private directory.
pub struct Distribution {
    library: Library,
    _dir: tempfile::TempDir,
}

impl Distribution {
    /// Blood installs thread-local cleanup handlers. Keep the module mapped
    /// until the worker has exited and run all its destructors. The loader
    /// thread must never enter a Blood export.
    pub fn run<T: Send>(task: impl FnOnce(&Self) -> Result<T> + Send) -> Result<T> {
        let dist = Self::load()?;
        std::thread::scope(|scope| scope.spawn(|| task(&dist)).join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
    }

    fn load() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let path = dir
            .path()
            .canonicalize()?
            .join(if cfg!(windows) { "distribution.dll" } else { "libdistribution.so" });
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 1);
        let mut file = options.open(&path)?;
        let image = include_bytes!(env!("RAPTOR_DISTRIBUTION"));
        file.write_all(image)?;
        file.flush()?;
        drop(file);
        // Windows cannot map an executable while an open handle allows writing.
        // Hold a read-only handle denying replacement from verification through load.
        #[cfg(windows)]
        let _guard = std::os::windows::fs::OpenOptionsExt::share_mode(fs::OpenOptions::new().read(true), 1).open(&path)?;
        ensure!(fs::read(&path)? == image.as_slice(), "Embedded distribution image changed");
        // Image is part of this executable. Restrict resolution of OS imports.
        #[cfg(windows)]
        let library = unsafe { libloading::os::windows::Library::load_with_flags(&path, 0x800)? }.into();
        #[cfg(not(windows))]
        let library = unsafe { Library::new(&path)? };
        Ok(Self { library, _dir: dir })
    }
    fn checked<T>(&self, value: T) -> Result<T> {
        let trap = unsafe { self.library.get::<unsafe extern "C" fn() -> i32>(b"blood_last_trap_code")?() };
        ensure!(trap == 0, "Blood distribution operation trapped ({trap})");
        Ok(value)
    }
    pub fn plan(&self, platform: u32, version: &str, size: u64) -> Result<Plan> {
        let mut bytes = vec![0u8; 16384];
        let n = self.checked(unsafe {
            self.library
                .get::<unsafe extern "C" fn(u32, *const u8, usize, u64, *mut u8, usize) -> usize>(b"raptor_distribution")?(
                platform,
                version.as_ptr(),
                version.len(),
                size,
                bytes.as_mut_ptr(),
                bytes.len(),
            )
        })?;
        ensure!(n > 0 && n <= bytes.len(), "Invalid platform or package version");
        Ok(serde_json::from_slice(&bytes[..n])?)
    }
    pub fn check_image(&self, platform: u32, bytes: &[u8], library: bool) -> Result<()> {
        let ok = self.checked(unsafe {
            self.library
                .get::<unsafe extern "C" fn(u32, *const u8, usize, bool) -> bool>(b"raptor_image")?(
                platform,
                bytes.as_ptr(),
                bytes.len(),
                library,
            )
        })?;
        ensure!(ok, "Unexpected executable format or architecture");
        Ok(())
    }
    pub fn archive(&self, kind: u32, files: &[(String, Vec<u8>, u32)]) -> Result<Vec<u8>> {
        let mut fields = Vec::with_capacity(files.len() * 3);
        let size = files.iter().map(|(path, data, _)| path.len() + data.len()).sum();
        let mut input = Vec::with_capacity(size);
        for (path, data, mode) in files {
            fields.extend([path.len(), data.len(), *mode as usize]);
            input.extend_from_slice(path.as_bytes());
            input.extend_from_slice(data);
        }
        // Allow for incompressible input, headers and per-file tar padding.
        let mut out = vec![0; size + size / 8 + files.len() * 2048 + 65536];
        let version = include_str!("../../../drive/version.txt").trim();
        type Pack = unsafe extern "C" fn(u32, *const u8, usize, *const usize, usize, *const u8, usize, *mut u8, usize) -> usize;
        let n = self.checked(unsafe {
            self.library.get::<Pack>(b"raptor_archive")?(
                kind,
                input.as_ptr(),
                input.len(),
                fields.as_ptr(),
                fields.len(),
                version.as_ptr(),
                version.len(),
                out.as_mut_ptr(),
                out.len(),
            )
        })?;
        ensure!(n != 0 && n <= out.len(), "Blood archive creation failed");
        out.truncate(n);
        Ok(out)
    }

    pub fn unpack(&self, payload: &[u8], files: &[std::path::PathBuf], stage: &std::path::Path) -> Result<()> {
        struct Stage<'a> {
            files: &'a [std::path::PathBuf],
            root: &'a std::path::Path,
            next: usize,
            error: Option<std::io::Error>,
        }
        // The callback borrows a verified, decompressed entry only during this call.
        unsafe extern "C" fn store(ptr: *mut Stage<'_>, index: usize, data: *const u8, len: usize) -> bool {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let target = unsafe { &mut *ptr };
                if index != target.next || index >= target.files.len() || data.is_null() || len == 0 {
                    return false;
                }
                let path = target.root.join(&target.files[index]);
                let bytes = unsafe { std::slice::from_raw_parts(data, len) };
                if let Err(e) = fs::create_dir_all(path.parent().unwrap())
                    .and_then(|_| fs::OpenOptions::new().write(true).create_new(true).open(path)?.write_all(bytes))
                {
                    target.error = Some(e);
                    return false;
                }
                target.next += 1;
                true
            }))
            .unwrap_or(false)
        }
        let mut ctx = Stage {
            files,
            root: stage,
            next: 0,
            error: None,
        };
        let ok = self.checked(unsafe {
            self.library
                .get::<unsafe extern "C" fn(*const u8, usize, usize, *mut Stage<'_>) -> bool>(b"raptor_unpack")?(
                payload.as_ptr(),
                payload.len(),
                store as *const () as usize,
                &mut ctx,
            )
        })?;
        if let Some(e) = ctx.error {
            return Err(e.into());
        }
        ensure!(ok && ctx.next == files.len(), "Invalid or incomplete setup archive");
        Ok(())
    }
    pub fn footer(&self, size: usize) -> Result<[u8; 16]> {
        let mut out = [0; 16];
        ensure!(
            self.checked(unsafe {
                self.library
                    .get::<unsafe extern "C" fn(usize, *mut u8, usize) -> bool>(b"raptor_footer")?(
                    size, out.as_mut_ptr(), 16
                )
            })?,
            "Invalid archive size"
        );
        Ok(out)
    }
    pub fn payload<'a>(&self, exe: &'a [u8]) -> Result<&'a [u8]> {
        let len = self.checked(unsafe {
            self.library
                .get::<unsafe extern "C" fn(*const u8, usize) -> usize>(b"raptor_payload")?(exe.as_ptr(), exe.len())
        })?;
        ensure!(len > 0 && len < exe.len().saturating_sub(16), "Invalid setup payload");
        Ok(&exe[exe.len() - 16 - len..exe.len() - 16])
    }
    pub fn setup_next(&self, previous: u32, quiet: bool, accepted: bool) -> Result<u32> {
        let flags = u32::from(quiet) | (u32::from(accepted) << 1);
        self.checked(unsafe { self.library.get::<unsafe extern "C" fn(u32, u32) -> u32>(b"raptor_setup_next")?(previous, flags) })
    }
    pub fn newer(&self, current: &str, next: &str) -> Result<bool> {
        match self.checked(unsafe {
            self.library
                .get::<unsafe extern "C" fn(*const u8, usize, *const u8, usize) -> u32>(b"raptor_upgrade")?(
                current.as_ptr(),
                current.len(),
                next.as_ptr(),
                next.len(),
            )
        })? {
            2 => Ok(true),
            1 => Ok(false),
            _ => anyhow::bail!("Invalid release version"),
        }
    }
    pub fn install<F: FnMut(u32, usize) -> bool>(&self, count: usize, apply: F) -> Result<u32> {
        self.transaction(b"raptor_install", count, apply)
    }
    pub fn uninstall<F: FnMut(u32, usize) -> bool>(&self, count: usize, apply: F) -> Result<u32> {
        self.transaction(b"raptor_uninstall", count, apply)
    }
    fn transaction<F: FnMut(u32, usize) -> bool>(&self, export: &[u8], count: usize, mut apply: F) -> Result<u32> {
        unsafe extern "C" fn entry<F: FnMut(u32, usize) -> bool>(state: *mut F, kind: u32, index: usize) -> bool {
            // The transaction is synchronous and serial. Do not unwind into Blood.
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (&mut *state)(kind, index) })).unwrap_or(false)
        }
        let callback = entry::<F> as *const () as usize;
        self.checked(unsafe { self.library.get::<unsafe extern "C" fn(usize, *mut F, usize) -> u32>(export)?(callback, &mut apply, count) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn read_tar(compressed: &[u8]) -> Result<Vec<(String, Vec<u8>, u32)>> {
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(compressed));
        let mut files = Vec::new();
        for entry in archive.entries()? {
            let mut entry = entry?;
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes)?;
            files.push((entry.path()?.to_str().unwrap().to_owned(), bytes, entry.header().mode()?));
        }
        Ok(files)
    }

    #[test]
    fn linux_packages_round_trip_with_independent_readers() -> Result<()> {
        Distribution::run(|dist| {
            let files = vec![
                ("usr/bin/raptor-cli".into(), b"example".to_vec(), 0o755),
                ("usr/share/doc/raptorllm/LICENSE".into(), vec![0xa5; 1019], 0o644),
            ];
            let deb = dist.archive(6, &files)?;
            assert_eq!(deb, dist.archive(6, &files)?);
            let mut archive = ar::Archive::new(deb.as_slice());
            let mut members = Vec::new();
            while let Some(next) = archive.next_entry() {
                let mut entry = next?;
                let mut bytes = Vec::new();
                entry.read_to_end(&mut bytes)?;
                members.push((entry.header().identifier().to_vec(), bytes));
            }
            assert_eq!(members.len(), 3);
            assert_eq!(members[0], (b"debian-binary".to_vec(), b"2.0\n".to_vec()));
            assert_eq!(members[1].0, b"control.tar.gz");
            let control = read_tar(&members[1].1)?;
            assert_eq!(control.len(), 1);
            assert_eq!(control[0].0, "control");
            let metadata = std::str::from_utf8(&control[0].1)?;
            assert!(metadata.contains("Architecture: amd64\n"));
            assert!(metadata.contains("Installed-Size: 2\n"));
            assert_eq!(members[2].0, b"data.tar.gz");
            assert_eq!(read_tar(&members[2].1)?, files);
            let arch = read_tar(&dist.archive(7, &files)?)?;
            assert_eq!(arch[0].0, ".PKGINFO");
            assert_eq!(arch[0].2, 0o644);
            let info = std::str::from_utf8(&arch[0].1)?;
            assert!(info.contains("size = 1026\n"));
            assert!(info.contains("arch = x86_64\n"));
            assert_eq!(arch[1..], files);
            Ok(())
        })
    }

    #[cfg(windows)]
    #[test]
    fn distinguish_executables_from_libraries() -> Result<()> {
        Distribution::run(|dist| {
            let exe = fs::read(std::env::current_exe()?)?;
            let dll = include_bytes!(env!("RAPTOR_DISTRIBUTION"));
            dist.check_image(1, &exe, false)?;
            dist.check_image(5, dll, true)?;
            assert!(dist.check_image(5, &exe, true).is_err());
            assert!(dist.check_image(1, dll, false).is_err());
            assert!(dist.check_image(5, &dll[..dll.len() / 2], true).is_err());
            Ok(())
        })
    }

    #[test]
    fn transport_and_recovery() -> Result<()> {
        Distribution::run(|dist| {
            assert!(dist.newer("1.11.9", "2.0.0")?);
            assert!(dist.newer("1.0.0", "2.0.0+bad").is_err());
            let mut image = b"hostpayload".to_vec();
            image.extend_from_slice(&dist.footer(7)?);
            assert_eq!(dist.payload(&image)?, b"payload");
            let mut calls = Vec::new();
            assert_eq!(
                dist.install(5, |action, i| {
                    calls.push((action, i));
                    (action, i) != (2, 1)
                })?,
                2
            );
            assert_eq!(calls, [(1, 0), (2, 0), (1, 1), (2, 1), (3, 1), (3, 0)]);
            calls.clear();
            assert_eq!(
                dist.install(3, |action, i| {
                    calls.push((action, i));
                    (action, i) != (1, 2) && (action, i) != (3, 1)
                })?,
                3
            );
            assert_eq!(calls.last(), Some(&(3, 0)));
            assert_eq!(dist.plan(3, "1.2.3", 2049)?.first, "raptorllm_1.2.3-1_amd64.deb");
            assert!(dist.check_image(1, b"MZ", false).is_err());
            assert!(dist.plan(2, "1.2.3", 0).is_err());
            assert_eq!(dist.setup_next(0, true, false)?, 2);
            assert_eq!(dist.setup_next(2, true, false)?, 0);
            let plan = dist.plan(1, "1.2.3", 0)?;
            let entries: Vec<_> = plan.entries.iter().map(|e| (e.name.clone(), vec![42; 64], e.mode)).collect();
            let paths: Vec<_> = entries.iter().map(|e| std::path::PathBuf::from(&e.0)).collect();
            let stage = tempfile::tempdir()?;
            dist.unpack(&dist.archive(1, &entries)?, &paths, stage.path())?;
            for path in &paths {
                assert_eq!(fs::read(stage.path().join(path))?, [42; 64]);
            }
            let invalid = tempfile::tempdir()?;
            let mut wrong = entries;
            wrong[1].0 = "unexpected".to_string();
            assert!(dist
                .archive(1, &wrong)
                .and_then(|zip| dist.unpack(&zip, &paths, invalid.path()))
                .is_err());
            assert_eq!(fs::read_dir(invalid.path())?.count(), 0);
            Ok(())
        })
    }
}
