//! Model discovery across model directories.
use crate::digest::cached_sha256;
use crate::gguf::GgufFile;
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct CatalogEntry {
    pub id: String,
    pub revision: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub arch: String,
    pub quant_summary: String,
    pub n_layers: u64,
    pub n_ctx_train: u64,
    pub embedding_length: Option<u64>,
    pub embedded_mtp: bool,
    pub sha256: Option<String>,
    /// A companion file, not a model to load or chat with: a vision / audio projector (`mmproj-*`, arch `clip`), a
    /// DFlash drafter (arch `dflash`) or a speculative-decoding head (`mtp-*.gguf`), both loaded next to their model. Only files whose name starts with `mtp-`
    /// count as heads: models with "mtp" elsewhere in the name carry their own NextN layer and are full models.
    pub is_mmproj: bool,
}

/// Architectures that only turn speech into text. They run from one file and cannot chat.
pub fn is_speech_arch(arch: &str) -> bool {
    matches!(arch, "whisper" | "parakeet" | "cohere_v2")
}

/// Whether a model is for speech to text: by its architecture, or by the word `asr` in its name (Qwen3-ASR's decoder has
/// a chat model's architecture).
pub fn is_speech_model(id: &str, arch: &str) -> bool {
    is_speech_arch(arch) || id.split(|c: char| !c.is_alphanumeric()).any(|w| w.eq_ignore_ascii_case("asr"))
}

impl CatalogEntry {
    pub fn is_speech(&self) -> bool {
        !self.is_mmproj && is_speech_model(&self.id, &self.arch)
    }
}

fn quant_summary(g: &GgufFile) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for t in &g.tensors {
        if t.n_dims < 2 {
            continue;
        }
        let n = t.ty.name();
        match counts.iter_mut().find(|(k, _)| *k == n) {
            Some(c) => c.1 += 1,
            None => counts.push((n, 1)),
        }
    }
    counts.sort_by_key(|c| std::cmp::Reverse(c.1));
    counts.iter().map(|(k, c)| format!("{k}x{c}")).collect::<Vec<_>>().join(",")
}

pub fn describe(path: &Path) -> Option<CatalogEntry> {
    try_describe(path).ok()
}

/// Catalog name for a model path, without opening its weights or listing sibling shards.
pub fn model_id(path: &Path) -> Option<String> {
    match crate::gguf::split_name(path) {
        Some((prefix, 1, count)) if count > 1 => Some(prefix),
        _ => Some(path.file_stem()?.to_string_lossy().into_owned()),
    }
}

fn try_describe(path: &Path) -> Result<CatalogEntry, String> {
    let id = model_id(path).ok_or("Missing file name")?;
    let g = GgufFile::open(path).map_err(|e| e.to_string())?;
    let lower = id.to_ascii_lowercase();
    let is_mmproj = lower.starts_with("mmproj") || lower.starts_with("mtp-") || matches!(g.architecture(), Some("clip" | "dflash"));
    Ok(CatalogEntry {
        id,
        revision: crate::digest::model_revision(path).map_err(|e| e.to_string())?,
        path: path.to_path_buf(),
        size_bytes: g.file_len(),
        arch: g.architecture().unwrap_or("?").to_string(),
        quant_summary: quant_summary(&g),
        n_layers: g.arch_u64("block_count").unwrap_or(0),
        n_ctx_train: g.arch_u64("context_length").unwrap_or(0),
        embedding_length: g.arch_u64("embedding_length"),
        embedded_mtp: !is_mmproj
            && g.arch_u64("nextn_predict_layers").is_some_and(|n| n > 0)
            && g.tensors.iter().any(|t| t.name.ends_with(".nextn.eh_proj.weight")),
        sha256: cached_sha256(path),
        is_mmproj,
    })
}

#[derive(Debug, Serialize)]
pub struct ScanIssue {
    pub path: PathBuf,
    pub reason: String,
}

/// Scan nested repository, owner and quantization directories, including HF snapshots.
/// Do not descend into linked directories or Windows junctions. GGUF file links are
/// common in Hugging Face caches and are safe to inspect as regular files.
pub fn scan_with_issues(dirs: &[PathBuf]) -> (Vec<CatalogEntry>, Vec<ScanIssue>) {
    use std::collections::HashSet;
    let mut visited = HashSet::new();
    let mut files = HashSet::new();
    let mut todo: Vec<_> = dirs.iter().rev().cloned().collect();
    let mut models = Vec::new();
    let mut issues = Vec::new();
    while let Some(dir) = todo.pop() {
        if !visited.insert(std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone())) {
            continue;
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) => {
                issues.push(ScanIssue {
                    path: dir,
                    reason: e.to_string(),
                });
                continue;
            }
        };
        let mut subdirs = Vec::new();
        let mut candidates = Vec::new();
        for entry in entries {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    issues.push(ScanIssue {
                        path: dir.clone(),
                        reason: e.to_string(),
                    });
                    continue;
                }
            };
            let path = entry.path();
            let kind = match entry.file_type() {
                Ok(k) => k,
                Err(e) => {
                    issues.push(ScanIssue {
                        path,
                        reason: e.to_string(),
                    });
                    continue;
                }
            };
            if kind.is_dir() {
                #[cfg(windows)]
                {
                    use std::os::windows::fs::MetadataExt;
                    if entry.metadata().is_ok_and(|m| m.file_attributes() & 0x400 != 0) {
                        continue;
                    }
                }
                subdirs.push(path);
            } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) && (kind.is_file() || kind.is_symlink()) {
                candidates.push(path);
            }
        }
        subdirs.sort();
        todo.extend(subdirs.into_iter().rev());
        candidates.sort();
        for path in candidates {
            if let Some((prefix, no, count)) = crate::gguf::split_name(&path) {
                if no > 1 {
                    if !path.with_file_name(format!("{prefix}-00001-of-{count:05}.gguf")).is_file() {
                        issues.push(ScanIssue {
                            path,
                            reason: "Missing the first part of this split GGUF.".into(),
                        });
                    }
                    continue;
                }
            }
            if !path.is_file() {
                issues.push(ScanIssue {
                    path,
                    reason: "Cannot access the GGUF file or link target.".into(),
                });
                continue;
            }
            if !files.insert(std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone())) {
                continue;
            }
            match try_describe(&path) {
                Ok(model) => models.push(model),
                Err(reason) => issues.push(ScanIssue { path, reason }),
            }
        }
    }
    (models, issues)
}

pub fn scan(dirs: &[PathBuf]) -> Vec<CatalogEntry> {
    scan_with_issues(dirs).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_id_matches_single_and_sharded_library_entries() {
        assert_eq!(model_id(Path::new("models/dense.gguf")).as_deref(), Some("dense"));
        assert_eq!(model_id(Path::new("models/moe-00001-of-00002.gguf")).as_deref(), Some("moe"));
    }
}
