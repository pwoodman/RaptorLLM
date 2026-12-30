use std::{fs, io::Read, path::Path};

const MAX_BYTES: usize = 64 * 1024;
const MAX_FILES: usize = 32;
const MAX_ENTRIES: usize = 256;

#[cfg(windows)]
fn windows_final_path_matches(expanded: &str, final_path: &str) -> bool {
    let Some(resolved) = final_path.strip_prefix(r"\\?\") else {
        return false;
    };
    let local_absolute = |s: &str| {
        let b = s.as_bytes();
        s.is_ascii() && b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\'
    };
    local_absolute(expanded)
        && local_absolute(resolved)
        && resolved
            .trim_end_matches('\\')
            .eq_ignore_ascii_case(expanded.trim_end_matches('\\'))
}

#[cfg(windows)]
fn windows_open_checked(path: &Path, directory: bool) -> Result<fs::File, String> {
    use std::os::windows::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    };

    #[repr(C)]
    struct HandleInfo {
        attributes: u32,
        creation: [u32; 2],
        access: [u32; 2],
        write: [u32; 2],
        volume: u32,
        size_high: u32,
        size_low: u32,
        links: u32,
        index_high: u32,
        index_low: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFinalPathNameByHandleW(handle: *mut std::ffi::c_void, path: *mut u16, size: u32, flags: u32) -> u32;
        fn GetLongPathNameW(short_path: *const u16, long_path: *mut u16, size: u32) -> u32;
        fn GetFileInformationByHandle(handle: *mut std::ffi::c_void, info: *mut HandleInfo) -> i32;
    }
    path.to_str()
        .filter(|s| s.is_ascii())
        .ok_or("Only ASCII local paths are supported for safe import")?;
    let mut options = fs::OpenOptions::new();
    options
        .read(true)
        .share_mode(if directory { 0x1 | 0x2 } else { 0x1 })
        .custom_flags(0x0020_0000 | 0x0200_0000);
    let file = options.open(path).map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if meta.file_attributes() & 0x400 != 0 || (directory && !meta.is_dir()) || (!directory && !meta.is_file()) {
        return Err("Reparse points and non-regular files cannot be imported".into());
    }
    let input: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut expanded = vec![0u16; 32768];
    let expanded_len = unsafe { GetLongPathNameW(input.as_ptr(), expanded.as_mut_ptr(), expanded.len() as u32) } as usize;
    if expanded_len == 0 || expanded_len >= expanded.len() {
        return Err("Cannot expand selected path safely".into());
    }
    let expanded = String::from_utf16(&expanded[..expanded_len]).map_err(|_| "Invalid expanded path")?;
    let expanded_file = options.open(&expanded).map_err(|e| e.to_string())?;
    let expanded_meta = expanded_file.metadata().map_err(|e| e.to_string())?;
    if expanded_meta.file_attributes() & 0x400 != 0 || (directory && !expanded_meta.is_dir()) || (!directory && !expanded_meta.is_file()) {
        return Err("Expanded path is not a regular entry".into());
    }
    let mut original_info = std::mem::MaybeUninit::<HandleInfo>::uninit();
    let mut expanded_info = std::mem::MaybeUninit::<HandleInfo>::uninit();
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), original_info.as_mut_ptr()) } == 0
        || unsafe { GetFileInformationByHandle(expanded_file.as_raw_handle(), expanded_info.as_mut_ptr()) } == 0
    {
        return Err("Cannot confirm opened path identity".into());
    }
    let original_info = unsafe { original_info.assume_init() };
    let expanded_info = unsafe { expanded_info.assume_init() };
    if (original_info.volume, original_info.index_high, original_info.index_low)
        != (expanded_info.volume, expanded_info.index_high, expanded_info.index_low)
    {
        return Err("Expanded path points to a different entry".into());
    }
    let mut buffer = vec![0u16; 32768];
    let len = unsafe { GetFinalPathNameByHandleW(file.as_raw_handle(), buffer.as_mut_ptr(), buffer.len() as u32, 0) } as usize;
    if len == 0 || len >= buffer.len() {
        return Err("Cannot resolve opened path safely".into());
    }
    let final_path = String::from_utf16(&buffer[..len]).map_err(|_| "Invalid opened path")?;
    if !windows_final_path_matches(&expanded, &final_path) {
        return Err("Opened path does not match the selected tree".into());
    }
    Ok(file)
}

#[cfg(windows)]
pub(super) fn import(folder: &Path) -> Result<Vec<(String, String)>, String> {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Component, Prefix};
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDriveTypeW(root: *const u16) -> u32;
    }
    let mut components = folder.components();
    let drive = match components.next() {
        Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::Disk(_)) => prefix.as_os_str(),
        _ => return Err("Select a local drive folder".into()),
    };
    if !matches!(components.next(), Some(Component::RootDir)) {
        return Err("Select an absolute local folder".into());
    }
    let mut path = std::path::PathBuf::from(drive);
    path.push(r"\");
    let root: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    if !matches!(unsafe { GetDriveTypeW(root.as_ptr()) }, 2 | 3) {
        return Err("Only fixed or removable local drives are supported".into());
    }
    let mut directories = vec![windows_open_checked(&path, true)?];
    for component in components {
        match component {
            Component::Normal(name) => {
                path.push(name);
                directories.push(windows_open_checked(&path, true)?);
            }
            _ => return Err("Folder path must not contain parent components".into()),
        }
    }
    let mut paths = Vec::new();
    for entry in fs::read_dir(&path).map_err(|e| e.to_string())? {
        if paths.len() == MAX_ENTRIES {
            return Err("Folder has more than 256 entries".into());
        }
        paths.push(entry.map_err(|e| e.to_string())?.path());
    }
    paths.sort();
    let mut files = Vec::new();
    let mut total = 0usize;
    for child in paths {
        let meta = fs::symlink_metadata(&child).map_err(|e| e.to_string())?;
        if meta.is_dir() && !meta.file_type().is_symlink() {
            continue;
        }
        if files.len() == MAX_FILES {
            return Err("Folder contains more than 32 regular files".into());
        }
        let remaining = MAX_BYTES - total;
        let mut bytes = Vec::new();
        let file = windows_open_checked(&child, false)?;
        file.take(remaining as u64 + 1).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        if bytes.len() > remaining {
            return Err("Files exceed the 64 KiB total limit; no files imported".into());
        }
        let text = String::from_utf8(bytes).map_err(|_| "All selected files must be UTF-8 text".to_owned())?;
        if text.trim().is_empty() {
            return Err("Empty files cannot be used as examples".into());
        }
        total += text.len();
        let name = child.file_name().unwrap_or_default().to_string_lossy().into_owned();
        files.push((name, text));
    }
    if files.is_empty() {
        return Err("No regular files found in this folder".into());
    }
    drop(directories);
    Ok(files)
}

#[cfg(target_os = "linux")]
pub(super) fn import(folder: &Path) -> Result<Vec<(String, String)>, String> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Component;

    if !folder.is_absolute() {
        return Err("Select an absolute folder path".into());
    }
    let mut dir = fs::File::open("/").map_err(|e| e.to_string())?;
    for component in folder.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(name) => {
                let name = CString::new(name.as_bytes()).map_err(|_| "Invalid folder name")?;
                let fd = unsafe {
                    libc::openat(
                        dir.as_raw_fd(),
                        name.as_ptr(),
                        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    )
                };
                if fd < 0 {
                    return Err("Cannot open folder without following links".into());
                }
                dir = unsafe { fs::File::from_raw_fd(fd) };
            }
            _ => return Err("Folder path must not contain parent components".into()),
        }
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(format!("/proc/self/fd/{}", dir.as_raw_fd())).map_err(|e| e.to_string())? {
        if names.len() == MAX_ENTRIES {
            return Err("Folder has more than 256 entries".into());
        }
        names.push(entry.map_err(|e| e.to_string())?.file_name());
    }
    names.sort();
    let mut files = Vec::new();
    let mut total = 0usize;
    for name in names {
        let c_name = CString::new(name.as_bytes()).map_err(|_| "Invalid file name")?;
        let fd = unsafe {
            libc::openat(
                dir.as_raw_fd(),
                c_name.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err("Cannot open an entry without following links".into());
        }
        let file = unsafe { fs::File::from_raw_fd(fd) };
        if !file.metadata().map_err(|e| e.to_string())?.is_file() {
            continue;
        }
        if files.len() == MAX_FILES {
            return Err("Folder contains more than 32 regular files".into());
        }
        let mut bytes = Vec::new();
        file.take((MAX_BYTES - total) as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > MAX_BYTES - total {
            return Err("Files exceed the 64 KiB total limit; no files imported".into());
        }
        let text = String::from_utf8(bytes).map_err(|_| "All selected files must be UTF-8 text".to_owned())?;
        if text.trim().is_empty() {
            return Err("Empty files cannot be used as examples".into());
        }
        total += text.len();
        files.push((name.to_string_lossy().into_owned(), text));
    }
    if files.is_empty() {
        return Err("No regular files found in this folder".into());
    }
    Ok(files)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(super) fn import(_: &Path) -> Result<Vec<(String, String)>, String> {
    Err("Folder import is not supported on this platform".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_whole_files_and_rejects_over_limit() {
        let dir = std::env::temp_dir().join(format!("drive-import-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("a.rs"), "fn x() {\n    x();\n}\n").unwrap();
        fs::write(dir.join("b.rs"), "second\n").unwrap();
        let files = import(&dir).unwrap();
        assert_eq!(files[0].1, "fn x() {\n    x();\n}\n");
        assert_eq!(files[1].1, "second\n");
        fs::write(dir.join("b.rs"), vec![b'x'; MAX_BYTES]).unwrap();
        assert!(import(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rejects_links_in_ancestors_and_children() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("drive-links-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("real")).unwrap();
        fs::write(dir.join("real/a"), "safe").unwrap();
        symlink(dir.join("real"), dir.join("alias")).unwrap();
        assert!(import(&dir.join("alias")).is_err());
        symlink(dir.join("real/a"), dir.join("real/link")).unwrap();
        assert!(import(&dir.join("real")).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn opened_path_comparison_is_full_and_local() {
        assert!(windows_final_path_matches(
            r"C:\Users\Runner Name\Temp",
            r"\\?\C:\Users\Runner Name\Temp"
        ));
        assert!(windows_final_path_matches("C:\\", "\\\\?\\C:\\"));
        assert!(!windows_final_path_matches(
            r"C:\Users\Runner Name\Temp",
            r"\\?\C:\Users\Runner Name\Temp2"
        ));
        assert!(!windows_final_path_matches(
            r"C:\Users\Runner Name\Temp",
            r"\\?\D:\Users\Runner Name\Temp"
        ));
        assert!(!windows_final_path_matches(
            r"C:\Users\Runner Name\Temp",
            r"\\?\UNC\server\share\Temp"
        ));
        assert!(!windows_final_path_matches(
            r"C:\Users\Runner Name\Temp",
            r"C:\Users\Runner Name\Temp"
        ));
    }

    #[cfg(windows)]
    #[test]
    fn imports_using_short_directory_alias_when_available() {
        use std::os::windows::ffi::{OsStrExt, OsStringExt};
        #[link(name = "kernel32")]
        extern "system" {
            fn GetShortPathNameW(path: *const u16, short_path: *mut u16, size: u32) -> u32;
        }
        let dir = std::env::temp_dir().join(format!("drive-import-long-name-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("a.txt"), "first\n    second\n").unwrap();
        let input: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut buf = vec![0u16; 32768];
        let len = unsafe { GetShortPathNameW(input.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if len > 0 && len < buf.len() {
            let short = std::path::PathBuf::from(std::ffi::OsString::from_wide(&buf[..len]));
            if short.to_string_lossy().eq_ignore_ascii_case(&dir.to_string_lossy()) {
                eprintln!("Short directory alias unavailable: Windows returned the same path spelling");
            } else {
                let files = import(&short).unwrap();
                assert_eq!(files[0].1, "first\n    second\n");
            }
        } else {
            eprintln!("Short directory alias unavailable: GetShortPathNameW failed or exceeded the buffer");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn rejects_windows_links_when_link_creation_is_permitted() {
        use std::os::windows::fs::{symlink_dir, symlink_file};
        let dir = std::env::temp_dir().join(format!("drive-links-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        fs::create_dir(dir.join("real")).unwrap();
        fs::write(dir.join("real/a.txt"), "safe").unwrap();
        if symlink_dir(dir.join("real"), dir.join("alias")).is_ok() {
            assert!(import(&dir.join("alias")).is_err());
            fs::remove_dir(dir.join("alias")).unwrap();
        }
        if symlink_file(dir.join("real/a.txt"), dir.join("real/link.txt")).is_ok() {
            assert!(import(&dir.join("real")).is_err());
            fs::remove_file(dir.join("real/link.txt")).unwrap();
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
