//! Single-volume publication. Until journal removal, the old generation wins.
use super::{part_path, safe_file_name, split_part, JobFile};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};
const JOURNAL: &str = ".raptor-publication.json";

#[derive(serde::Serialize, serde::Deserialize)]
struct Part {
    name: String,
    old: bool,
    size: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Plan {
    id: String,
    parts: Vec<Part>,
}

fn backup(dest: &Path, id: &str) -> PathBuf {
    dest.with_extension(format!("{id}.previous"))
}

fn lock(dir: &Path) -> io::Result<File> {
    let f = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(".raptor-publish.lock"))?;
    f.try_lock().map_err(io::Error::from)?;
    Ok(f)
}

pub(super) fn recover(dir: &Path) -> io::Result<()> {
    if !dir.join(JOURNAL).try_exists()? {
        return Ok(());
    }
    let _lock = lock(dir)?;
    rollback(dir)
}

pub(crate) fn recover_library(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else { return };
    for e in entries.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())) {
        if let Err(err) = recover(&e.path()) {
            tracing::warn!("Model publication needs recovery in {}: {err}", e.path().display());
        }
    }
}

fn rollback(dir: &Path) -> io::Result<()> {
    let path = dir.join(JOURNAL);
    if !path.try_exists()? {
        return Ok(());
    }
    if path.symlink_metadata()?.len() > 128 * 1024 {
        return Err(io::Error::other("Oversized download journal"));
    }
    let plan: Plan = serde_json::from_slice(&fs::read(&path)?)?;
    let mut names = std::collections::HashSet::new();
    if uuid::Uuid::parse_str(&plan.id).is_err()
        || plan.parts.is_empty()
        || plan.parts.len() > 64
        || plan
            .parts
            .iter()
            .any(|p| !safe_file_name(&p.name) || !p.name.to_ascii_lowercase().ends_with(".gguf") || !names.insert(p.name.to_lowercase()))
    {
        return Err(io::Error::other("Invalid download journal"));
    }
    // Undo new files first, in reverse publication order. Never overwrite a partial.
    for part in &plan.parts {
        let dest = dir.join(&part.name);
        if part.old && !backup(&dest, &plan.id).try_exists()? {
            continue;
        }
        if dest.try_exists()? {
            let staged = part_path(&dest);
            let meta = dest.symlink_metadata()?;
            if staged.try_exists()? || !meta.is_file() || meta.len() != part.size {
                return Err(io::Error::other("Download destination changed during recovery"));
            }
            fs::rename(dest, staged)?;
        }
    }
    for part in plan.parts.iter().rev().filter(|p| p.old) {
        let dest = dir.join(&part.name);
        let old = backup(&dest, &plan.id);
        if old.try_exists()? {
            if dest.try_exists()? || !old.symlink_metadata()?.is_file() {
                return Err(io::Error::other("Conflicting backup"));
            }
            fs::rename(old, dest)?;
        } else if !dest.is_file() {
            return Err(io::Error::other("Missing original file"));
        }
    }
    fs::remove_file(path)
}

fn prepare(dir: &Path, files: &[&JobFile]) -> io::Result<Plan> {
    let id = uuid::Uuid::new_v4().to_string();
    let mut parts = Vec::new();
    for f in files {
        if !safe_file_name(&f.name) || dir.join(&f.name) != f.dest || !f.name.to_ascii_lowercase().ends_with(".gguf") {
            return Err(io::Error::other("Invalid publication destination"));
        }
        let old = f.dest.try_exists()?;
        if old && !f.dest.symlink_metadata()?.is_file() {
            return Err(io::Error::other("Expected a regular file"));
        }
        parts.push(Part {
            name: f.name.clone(),
            old,
            size: f.size,
        });
    }
    parts.sort_by_key(|f| split_part(&f.name).map_or(0, |p| p.0));
    let plan = Plan { id, parts };
    let tmp = dir.join(format!(".{}.tmp", plan.id));
    let mut out = File::create_new(&tmp)?;
    out.write_all(&serde_json::to_vec(&plan)?)?;
    out.sync_all()?;
    drop(out);
    fs::rename(tmp, dir.join(JOURNAL))?;
    Ok(plan)
}

pub(super) fn publish_files(files: &[&JobFile], cancel: &AtomicBool) -> Result<(), String> {
    let Some(dir) = files.first().and_then(|f| f.dest.parent()) else {
        return Ok(());
    };
    let _guard = lock(dir).map_err(|e| e.to_string())?;
    if dir.join(JOURNAL).exists() {
        return Err("Recover the interrupted model first".into());
    }
    let plan = prepare(dir, files).map_err(|e| e.to_string())?;
    let ensure_running = || {
        if cancel.load(Ordering::Relaxed) {
            Err(io::Error::other("cancelled"))
        } else {
            Ok(())
        }
    };
    let result = (|| -> io::Result<()> {
        for p in plan.parts.iter().filter(|p| p.old) {
            ensure_running()?;
            let dst = dir.join(&p.name);
            fs::rename(&dst, backup(&dst, &plan.id))?;
        }
        for p in plan.parts.iter().rev() {
            ensure_running()?;
            let dst = dir.join(&p.name);
            let staged = part_path(&dst);
            if dst.try_exists()? || staged.symlink_metadata()?.len() != p.size || !staged.symlink_metadata()?.is_file() {
                return Err(io::Error::other("Staging file changed"));
            }
            fs::rename(staged, dst)?;
        }
        ensure_running()?;
        fs::remove_file(dir.join(JOURNAL))
    })();
    if let Err(err) = result {
        rollback(dir).map_err(|e| format!("{err}. Recovery pending: {e}"))?;
        return Err(err.to_string());
    }
    for p in plan.parts.iter().filter(|p| p.old) {
        if let Err(e) = fs::remove_file(backup(&dir.join(&p.name), &plan.id)) {
            tracing::warn!("Retained model backup: {e}")
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restart_at_each_rename() {
        for stop in 0..=4 {
            let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
            let dir = root.join("vendor_model");
            fs::create_dir_all(&dir).unwrap();
            let parts: Vec<_> = (1..=2)
                .map(|i| {
                    let name = format!("test-{i:05}-of-00002.gguf");
                    let dest = dir.join(&name);
                    fs::write(&dest, b"old").unwrap();
                    fs::write(part_path(&dest), b"new").unwrap();
                    JobFile {
                        path: name.clone(),
                        name,
                        dest,
                        size: 3,
                        sha256: None,
                    }
                })
                .collect();
            let plan = prepare(&dir, &parts.iter().collect::<Vec<_>>()).unwrap();
            for p in parts.iter().take(stop) {
                fs::rename(&p.dest, backup(&p.dest, &plan.id)).unwrap()
            }
            for p in parts.iter().rev().take(stop.saturating_sub(2)) {
                fs::rename(part_path(&p.dest), &p.dest).unwrap()
            }
            recover_library(&root);
            recover_library(&root);
            for p in &parts {
                assert_eq!(fs::read(&p.dest).unwrap(), b"old");
                assert_eq!(fs::read(part_path(&p.dest)).unwrap(), b"new");
            }
            assert!(!dir.join(JOURNAL).exists());
            fs::remove_dir_all(root).unwrap();
        }
    }
}
