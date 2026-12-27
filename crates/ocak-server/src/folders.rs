//! Download destinations are local server paths. Keep the original config directory stable
//! so switching drives never moves chat history or changes where settings are read.
use crate::AppState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};

#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct Folders {
    // Newest selections first. The default is always included separately.
    custom: Vec<PathBuf>,
    use_default: bool,
    #[serde(default)]
    pub(crate) library: Vec<PathBuf>,
}

const FILE: &str = ".raptorllm-folders.json";

fn valid(path: &Path) -> bool {
    local(path) && path.parent().is_some()
}

fn local(path: &Path) -> bool {
    #[cfg(windows)]
    if !matches!(path.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(), std::path::Prefix::Disk(_))) {
        return false;
    }
    path.is_absolute() && !path.components().any(|c| c == Component::ParentDir)
}

impl Folders {
    pub fn read(defaults: &[PathBuf]) -> Self {
        let mut folders: Self = defaults
            .first()
            .and_then(|d| std::fs::read(d.join(FILE)).ok())
            .and_then(|data| serde_json::from_slice(&data).ok())
            .unwrap_or_default();
        folders.custom.retain(|p| valid(p));
        folders.library.retain(|p| valid(p));
        folders
    }

    pub fn dirs(&self, defaults: &[PathBuf]) -> Vec<PathBuf> {
        let mut dirs = defaults.to_vec();
        for p in self.custom.iter().chain(&self.library) {
            if !dirs.contains(p) {
                dirs.push(p.clone());
            }
        }
        dirs
    }

    fn destination(&self, defaults: &[PathBuf]) -> Option<PathBuf> {
        if self.use_default {
            defaults.first()
        } else {
            self.custom.first().or(defaults.first())
        }
        .cloned()
    }

    fn save(&mut self, defaults: &[PathBuf], input: &str) -> Result<(), String> {
        let base = defaults.first().ok_or("No default model directory configured")?;
        let path = PathBuf::from(input.trim());
        let mut next = self.clone();
        next.use_default = input.trim().is_empty() || path == *base;
        if !next.use_default {
            if !valid(&path) {
                return Err("Choose a local folder using its full path, without '..' or a drive root.".into());
            }
            next.custom.retain(|p| *p != path);
            next.library.retain(|p| *p != path);
            next.custom.insert(0, path);
        }
        let target = next.destination(defaults).unwrap();
        std::fs::create_dir_all(&target).map_err(|e| format!("Cannot create {}: {e}", target.display()))?;
        let probe = target.join(format!(".raptorllm-write-test-{}", uuid::Uuid::new_v4()));
        std::fs::File::create_new(&probe).map_err(|e| format!("Cannot write to {}: {e}", target.display()))?;
        std::fs::remove_file(probe).map_err(|e| e.to_string())?;
        self.persist(base, next)
    }

    fn register(&mut self, defaults: &[PathBuf], path: PathBuf, remove: bool) -> Result<(), String> {
        let base = defaults.first().ok_or("No default model directory configured")?;
        if !valid(&path) {
            return Err("Choose a local folder below the drive root.".into());
        }
        let mut next = self.clone();
        if remove {
            next.library.retain(|p| *p != path);
        } else {
            std::fs::read_dir(&path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
            if self.dirs(defaults).contains(&path) {
                return Ok(());
            }
            next.library.push(path);
        }
        self.persist(base, next)
    }

    fn persist(&mut self, base: &Path, next: Self) -> Result<(), String> {
        std::fs::create_dir_all(base).map_err(|e| e.to_string())?;
        let tmp = base.join(format!(".raptorllm-{}.tmp", uuid::Uuid::new_v4()));
        let data = serde_json::to_vec(&next).map_err(|e| e.to_string())?;
        if let Err(e) = std::fs::write(&tmp, data).and_then(|_| std::fs::rename(&tmp, base.join(FILE))) {
            let _ = std::fs::remove_file(tmp);
            return Err(format!("Cannot save folder settings: {e}"));
        }
        *self = next;
        Ok(())
    }
}

/// The CLI and the web server share one destination unless the user specifies a CLI override.
pub fn model_destination(base: PathBuf) -> PathBuf {
    let dirs = std::slice::from_ref(&base);
    Folders::read(dirs).destination(dirs).unwrap_or(base)
}

impl AppState {
    pub(crate) fn model_dirs(&self) -> Vec<PathBuf> {
        self.folders.read().unwrap_or_else(|e| e.into_inner()).dirs(&self.cfg.models_dirs)
    }

    pub(crate) fn download_dir(&self) -> Option<PathBuf> {
        self.folders
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .destination(&self.cfg.models_dirs)
    }

    pub(crate) fn update_library(&self, path: Option<PathBuf>, remove: bool) -> Result<Value, String> {
        if self.cfg.allow_remote_host {
            return Err("Folder changes require a local-only server.".into());
        }
        if let Some(dir) = path {
            self.folders
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .register(&self.cfg.models_dirs, dir, remove)?;
        }
        self.rescan();
        let count = self.catalog().iter().filter(|e| !e.is_mmproj).count();
        Ok(json!({ "count": count }))
    }

    /// Never return unrelated files or file contents. Drive roots are navigation only.
    pub(crate) fn browse_folder(&self, path: Option<PathBuf>) -> Result<Value, String> {
        if self.cfg.allow_remote_host {
            return Err("Browsing requires a local-only server.".into());
        }
        let dir = path
            .or_else(|| self.download_dir().filter(|d| d.is_dir()))
            .or_else(std::env::home_dir)
            .ok_or("Enter a full local path.")?;
        if !local(&dir) {
            return Err("Enter a full local path without '..'.".into());
        }
        let mut dirs = Vec::new();
        let mut files = Vec::new();
        for entry in std::fs::read_dir(&dir)
            .map_err(|e| format!("Cannot open {}: {e}", dir.display()))?
            .flatten()
        {
            let Ok(kind) = entry.file_type() else { continue };
            let Ok(name) = entry.file_name().into_string() else { continue };
            if kind.is_dir() {
                dirs.push(name);
            } else if kind.is_file() && name.to_ascii_lowercase().ends_with(".gguf") {
                files.push(name);
            }
        }
        dirs.sort_by_cached_key(|s| s.to_lowercase());
        files.sort_by_cached_key(|s| s.to_lowercase());
        let mut roots = Vec::<PathBuf>::new();
        #[cfg(windows)]
        {
            // SAFETY: this Win32 call takes no arguments and returns a bit mask.
            let mask = unsafe { windows_sys::Win32::Storage::FileSystem::GetLogicalDrives() };
            for i in 0..26 {
                if mask & (1 << i) != 0 {
                    roots.push(format!("{}:\\", (b'A' + i) as char).into());
                }
            }
        }
        #[cfg(not(windows))]
        roots.push("/".into());
        if let Some(home) = std::env::home_dir().filter(|p| local(p)) {
            roots.push(home);
        }
        Ok(json!({"path": dir, "parent":dir.parent(), "dirs":dirs,"files":files,"roots":roots}))
    }

    pub(crate) fn change_folder(&self, path: &str) -> Result<Value, String> {
        if self.cfg.allow_remote_host {
            return Err("Folder changes require a local-only server.".into());
        }
        self.folders
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .save(&self.cfg.models_dirs, path)?;
        self.rescan();
        let count = self.catalog().iter().filter(|e| !e.is_mmproj).count();
        Ok(json!({ "models_dir": self.download_dir(), "count":count }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persists_pointer_and_keeps_previous_downloads_visible() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let defaults = [root.join("default")];
        let other = root.join("another drive");
        let mut folders = Folders::read(&defaults);
        assert_eq!(folders.destination(&defaults).as_ref(), defaults.first());
        folders.save(&defaults, other.to_str().unwrap()).unwrap();
        let mut loaded = Folders::read(&defaults);
        assert_eq!(loaded.destination(&defaults), Some(other.clone()));
        assert_eq!(loaded.dirs(&defaults), vec![defaults[0].clone(), other.clone()]);
        assert!(other.is_dir());
        assert!(loaded.save(&defaults, "relative").is_err());
        assert!(loaded.save(&defaults, other.join("..").to_str().unwrap()).is_err());
        let bad = other.join("file");
        std::fs::write(&bad, b"test").unwrap();
        assert!(loaded.save(&defaults, bad.to_str().unwrap()).is_err());
        assert_eq!(Folders::read(&defaults).destination(&defaults), Some(other.clone()));
        loaded.save(&defaults, "").unwrap();
        assert_eq!(Folders::read(&defaults).destination(&defaults).as_ref(), defaults.first());
        assert!(loaded.dirs(&defaults).contains(&other));
        assert_eq!(std::fs::read(&bad).unwrap(), b"test");
        std::fs::remove_dir_all(root).unwrap();
    }
}
