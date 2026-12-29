//! Hugging Face model downloads for the web UI's Download page: search GGUF repositories, list a repository's GGUF
//! files, and download them into the selected models directory (one folder per repository, so a vision projector sits
//! next to its model) with resume (`.part` files), a SHA-256 check against the published LFS digest, progress and
//! cancel. A finished download rescans the catalog, so the model shows up without a restart.
//!
//! The server talks to huggingface.co only for these requests. Gated or private repositories need a token:
//! `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`), else `~/.cache/huggingface/token` (what `huggingface-cli login` writes).
use crate::state::AppState;
use serde_json::{json, Value};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const HF: &str = "https://huggingface.co";
/// A download that receives nothing for this long is given up (it resumes from the `.part` file).
const STALL: Duration = Duration::from_secs(60);

fn agent(timeout: Option<Duration>) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_global(timeout)
        .user_agent("RaptorLLM")
        .build()
        .new_agent()
}

fn token() -> Option<String> {
    for k in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(t) = std::env::var(k) {
            if !t.trim().is_empty() {
                return Some(t.trim().to_string());
            }
        }
    }
    let home = std::env::var_os("HOME")?;
    let t = std::fs::read_to_string(Path::new(&home).join(".cache/huggingface/token")).ok()?;
    let t = t.trim();
    (!t.is_empty() && t.len() < 512).then(|| t.to_string())
}

fn get(url: &str, timeout: Option<Duration>) -> Result<ureq::http::Response<ureq::Body>, String> {
    let mut r = agent(timeout).get(url);
    if let Some(t) = token() {
        r = r.header("Authorization", &format!("Bearer {t}"));
    }
    r.call().map_err(|e| match e {
        ureq::Error::StatusCode(401 | 403) => {
            "this repository is gated or private: accept its terms on huggingface.co and start RaptorLLM with HF_TOKEN set".into()
        }
        ureq::Error::StatusCode(404) => "not found on Hugging Face".into(),
        ureq::Error::StatusCode(429) => "Hugging Face rate limit reached: wait a minute and try again".into(),
        e => format!("Hugging Face request failed: {e}"),
    })
}

/// `owner/name` with the characters Hugging Face allows.
pub(crate) fn valid_repo(repo: &str) -> bool {
    let ok = |s: &str| {
        !s.is_empty() && s.len() <= 96 && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) && !s.starts_with('.')
    };
    matches!(repo.split_once('/'), Some((o, n)) if ok(o) && ok(n))
}

fn enc(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// GGUF repositories matching `q` (all GGUF repositories when empty), most downloaded first by default.
pub(crate) fn search(q: &str, sort: &str) -> Result<Value, String> {
    let sort = match sort {
        "likes" | "lastModified" | "trendingScore" | "createdAt" => sort,
        _ => "downloads",
    };
    let url = format!(
        "{HF}/api/models?filter=gguf&sort={sort}&direction=-1&limit=40&search={}",
        enc(q.trim())
    );
    let mut resp = get(&url, Some(Duration::from_secs(20)))?;
    let v: Value = resp.body_mut().read_json().map_err(|e| e.to_string())?;
    let items: Vec<Value> = v
        .as_array()
        .map(|a| a.as_slice())
        .unwrap_or(&[])
        .iter()
        .filter(|m| m.get("private").and_then(|p| p.as_bool()) != Some(true))
        .map(|m| {
            let tags: Vec<&str> = m
                .get("tags")
                .and_then(|t| t.as_array())
                .map_or(Vec::new(), |t| t.iter().filter_map(|x| x.as_str()).collect());
            let vision = tags.iter().any(|t| matches!(*t, "image-text-to-text" | "vision" | "multimodal"));
            let audio = tags
                .iter()
                .any(|t| matches!(*t, "audio-text-to-text" | "automatic-speech-recognition" | "any-to-any"));
            json!({
                "id": m.get("id"),
                "downloads": m.get("downloads"),
                "likes": m.get("likes"),
                "created": m.get("createdAt"),
                "gated": m.get("gated").is_some_and(|g| g != &Value::Bool(false)),
                "vision": vision,
                "audio": audio,
            })
        })
        .collect();
    Ok(json!({ "models": items }))
}

/// `split` index and count of a `name-00001-of-00003.gguf` part.
fn split_part(name: &str) -> Option<(u32, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (_, idx) = rest.rsplit_once('-')?;
    Some((idx.parse().ok()?, total.parse().ok()?))
}

/// The quantization named in a GGUF file name (`Q4_K_M`, `IQ2_XXS`, `UD-Q4_K_XL`, `BF16`...).
fn quant_of(name: &str) -> String {
    let stem = name.trim_end_matches(".gguf");
    let stem = match split_part(name) {
        Some(_) => stem
            .rsplit_once("-of-")
            .map_or(stem, |(r, _)| r.rsplit_once('-').map_or(r, |(a, _)| a)),
        None => stem,
    };
    let up = stem.to_ascii_uppercase();
    // Find the token that starts a quant name, then take it with its suffixes (Q4_K_M -> "Q4", "K", "M").
    let parts: Vec<&str> = up.split(['-', '.']).collect();
    for (i, p) in parts.iter().enumerate().rev() {
        let first = p.split('_').next().unwrap_or("");
        let is_q = (first.starts_with('Q') || first.starts_with("IQ") || first.starts_with("TQ"))
            && first
                .trim_start_matches(['I', 'T', 'Q'])
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit());
        if is_q || matches!(first, "F16" | "BF16" | "F32" | "FP16" | "MXFP4") {
            let ud = i > 0 && parts[i - 1] == "UD";
            return if ud { format!("UD-{p}") } else { p.to_string() };
        }
    }
    String::new()
}

/// Where a repository's files go: `<selected models dir>/<owner>_<name>`.
fn repo_dir(st: &AppState, repo: &str) -> Option<PathBuf> {
    let base = st.download_dir()?;
    Some(base.join(repo.replace('/', "_")))
}

/// Projectors are saved with the model's name in theirs (`mmproj-F16.gguf` -> `mmproj-<repo name>-F16.gguf`), so the
/// catalog does not fill with identical `mmproj-F16` entries.
fn dest_name(repo: &str, path: &str) -> String {
    let base = path.rsplit('/').next().unwrap_or(path).to_string();
    let model = repo
        .split('/')
        .nth(1)
        .unwrap_or(repo)
        .trim_end_matches("-GGUF")
        .trim_end_matches("-gguf");
    let name = match base.strip_prefix("mmproj") {
        Some(rest) if !base.to_lowercase().contains(&model.to_lowercase()) => format!("mmproj-{model}{rest}"),
        _ => base,
    };
    // Preserve split suffixes and projector prefixes, while keeping distinct
    // remote folders distinct even when downloaded in separate jobs.
    if let Some((dir, _)) = path.rsplit_once('/') {
        use sha2::{Digest, Sha256};
        if safe_file_name(&name) {
            let key = format!("{:x}", Sha256::digest(dir.as_bytes()));
            let (prefix, rest) = ["mmproj-", "mtp-", "dflash-"]
                .into_iter()
                .find_map(|p| name.strip_prefix(p).map(|rest| (p, rest)))
                .unwrap_or(("", name.as_str()));
            return format!("{prefix}{}-{rest}", &key[..12]);
        }
    }
    name
}

/// A file name that is safe to create in the models directory on every platform: no separators or drive prefixes
/// (`\evil.gguf`, `C:\evil.gguf`), no control characters, not `.` / `..` or hidden, and not a Windows device name.
fn safe_file_name(name: &str) -> bool {
    if name.is_empty()
        || name.len() > 200
        || name.starts_with('.')
        || name.ends_with([' ', '.'])
        || name
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return false;
    }
    let stem = name.split('.').next().unwrap_or(name).to_ascii_uppercase();
    !matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        && !((stem.starts_with("COM") || stem.starts_with("LPT")) && stem.len() == 4 && stem.as_bytes()[3].is_ascii_digit())
}

/// The GGUF files of a repository: name, size, quant, kind (`model`, `mmproj`, `split`), already on disk or not.
pub(crate) fn files(st: &AppState, repo: &str) -> Result<Value, String> {
    if !valid_repo(repo) {
        return Err("invalid repository name".into());
    }
    let tree = tree(repo)?;
    let dir = repo_dir(st, repo);
    let mut out = Vec::new();
    let mut seen_groups: Vec<(String, String, u32)> = Vec::new();
    for (path, size, _) in &tree {
        let name = path.rsplit('/').next().unwrap_or(path);
        if let Some((prefix, _, count)) = raptor_gguf::split_name(Path::new(name)) {
            // A split model is one entry, offered through its first part; the download takes every part.
            let key = (path.rsplit_once('/').map_or("", |(d, _)| d).to_string(), prefix.clone(), count);
            if seen_groups.contains(&key) {
                continue;
            }
            seen_groups.push(key);
            let Some(parts) = split_group(&tree, path) else {
                // Parts missing from the listing: nothing to download.
                out.push(json!({ "path": null, "name": format!("{prefix} (incomplete: {count} parts expected)"), "size": size, "quant": quant_of(name), "kind": "split", "downloaded": false }));
                continue;
            };
            let on_disk = dir.as_ref().is_some_and(|d| {
                parts
                    .iter()
                    .all(|(p, sz, _)| std::fs::metadata(d.join(dest_name(repo, p))).ok().is_some_and(|m| m.len() == *sz))
            });
            out.push(json!({
                "path": parts[0].0, "name": format!("{prefix} ({count} parts)"), "size": parts.iter().map(|p| p.1).sum::<u64>(),
                "quant": quant_of(name), "kind": "model", "parts": count, "downloaded": on_disk,
            }));
            continue;
        }
        let lower = name.to_lowercase();
        let kind = if lower.starts_with("mmproj") {
            "mmproj"
        } else if lower.starts_with("mtp-") {
            "mtp"
        } else if lower.contains("dflash") {
            "dflash"
        } else {
            "model"
        };
        let dest = dir.as_ref().map(|d| d.join(dest_name(repo, path)));
        let on_disk = dest
            .as_ref()
            .and_then(|d| std::fs::metadata(d).ok())
            .is_some_and(|m| m.len() == *size);
        out.push(json!({ "path": path, "name": name, "size": size, "quant": quant_of(name), "kind": kind, "downloaded": on_disk }));
    }
    Ok(json!({ "repo": repo, "files": out, "dir": dir.map(|d| d.display().to_string()) }))
}

/// The parts (path, size, sha256), in order, of the split model that `path` is a part of: `None` when the listing
/// lacks one of them.
fn split_group(tree: &[(String, u64, Option<String>)], path: &str) -> Option<Vec<(String, u64, Option<String>)>> {
    let dir = path.rsplit_once('/').map_or("", |(d, _)| d);
    let (prefix, _, count) = raptor_gguf::split_name(Path::new(path.rsplit('/').next()?))?;
    let name = |i: u32| format!("{prefix}-{i:05}-of-{count:05}.gguf");
    (1..=count)
        .map(|i| {
            let full = if dir.is_empty() { name(i) } else { format!("{dir}/{}", name(i)) };
            tree.iter().find(|t| t.0 == full).cloned()
        })
        .collect()
}

/// (path, size, sha256) of every GGUF file of a repository.
fn tree(repo: &str) -> Result<Vec<(String, u64, Option<String>)>, String> {
    let mut resp = get(
        &format!("{HF}/api/models/{repo}/tree/main?recursive=true"),
        Some(Duration::from_secs(30)),
    )?;
    let v: Value = resp.body_mut().read_json().map_err(|e| e.to_string())?;
    Ok(v.as_array()
        .map(|a| a.as_slice())
        .unwrap_or(&[])
        .iter()
        .filter(|f| f.get("type").and_then(|t| t.as_str()) == Some("file"))
        .filter_map(|f| {
            let path = f.get("path")?.as_str()?.to_string();
            if !path.to_lowercase().ends_with(".gguf") || path.contains("..") || path.starts_with('/') {
                return None;
            }
            let size = f.pointer("/lfs/size").or_else(|| f.get("size"))?.as_u64()?;
            let sha = f
                .pointer("/lfs/oid")
                .and_then(|o| o.as_str())
                .filter(|o| o.len() == 64)
                .map(str::to_string);
            Some((path, size, sha))
        })
        .collect())
}

#[derive(Clone)]
struct JobFile {
    path: String,
    name: String,
    size: u64,
    sha256: Option<String>,
    dest: PathBuf,
}

#[derive(Clone, PartialEq)]
enum JobState {
    Queued,
    Running,
    Verifying,
    Done,
    Failed(String),
    Cancelled,
    /// Was queued or running when the server stopped; resuming continues from the partial files.
    Interrupted,
}

pub(crate) struct Job {
    id: u64,
    repo: String,
    files: Vec<JobFile>,
    total: u64,
    done: AtomicU64,
    speed: AtomicU64,
    state: Mutex<JobState>,
    cancel: AtomicBool,
    current: Mutex<String>,
}

#[derive(Default)]
pub(crate) struct Downloads {
    jobs: Mutex<Vec<Arc<Job>>>,
    journal: Mutex<()>,
    next: AtomicU64,
    /// One download at a time: the others wait here.
    slot: Mutex<()>,
    /// Model headers read for `fit`, newest last: (repository, file and its digest) -> header.
    headers: Mutex<Vec<(String, Arc<raptor_gguf::GgufFile>)>>,
}

/// Headers kept in memory (a parsed tokenizer takes tens of MB).
const HEADER_CACHE: usize = 3;

/// The file name without its quantization, to tell quantizations of one model from different models in a repository.
fn model_stem(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let stem = match raptor_gguf::split_name(Path::new(name)) {
        Some((prefix, _, _)) => prefix,
        None => name.trim_end_matches(".gguf").to_string(),
    };
    let up = stem.to_ascii_uppercase();
    match quant_of(name) {
        q if q.is_empty() => up,
        q => up.replace(&q, "").trim_matches(['-', '.', '_']).to_string(),
    }
}

/// Reads the header of a model from Hugging Face, all its parts, without the weights.
fn header(parts: &[(String, u64, Option<String>)], repo: &str) -> Result<raptor_gguf::GgufFile, String> {
    let mut out = Vec::new();
    for (path, size, _) in parts {
        let url = format!(
            "{HF}/{repo}/resolve/main/{}",
            path.split('/').map(enc).collect::<Vec<_>>().join("/")
        );
        let mut resp = get(&url, Some(Duration::from_secs(60)))?;
        let name = path.rsplit('/').next().unwrap_or(path);
        // Dropping the response closes the connection: only the header is transferred.
        out.push(raptor_gguf::read_header(name, *size, &mut resp.body_mut().as_reader()).map_err(|e| format!("{name}: {e}"))?);
    }
    raptor_gguf::GgufFile::from_headers(out).map_err(|e| e.to_string())
}

/// How each model file of a repository would load here with `ctx` tokens of context. One file's header is read
/// (`exact`); the other quantizations of the same model are estimated from it by size. Files of other models are left
/// out.
pub(crate) fn fit(st: &AppState, repo: &str, ctx: usize, free: raptor_engine::fit::FreeMem) -> Result<Value, String> {
    if !valid_repo(repo) {
        return Err("invalid repository name".into());
    }
    type Parts = Vec<(String, u64, Option<String>)>;
    let tree = tree(repo)?;
    let models: Vec<Parts> = tree
        .iter()
        .filter_map(|f| {
            let name = f.0.rsplit('/').next().unwrap_or(&f.0);
            let lower = name.to_lowercase();
            if lower.contains("dflash") || ["mmproj", "mtp-"].iter().any(|p| lower.starts_with(p)) {
                return None;
            }
            match raptor_gguf::split_name(Path::new(name)) {
                Some((_, 1, _)) => split_group(&tree, &f.0),
                Some(_) => None,
                None => Some(vec![f.clone()]),
            }
        })
        .collect();
    let size = |p: &Parts| p.iter().map(|x| x.1).sum::<u64>();
    // The most used quantization, else the middle size: the estimates for the others start from it.
    let mut by_size: Vec<&Parts> = models.iter().collect();
    by_size.sort_by_key(|p| size(p));
    let Some(reference) = by_size
        .iter()
        .find(|p| quant_of(&p[0].0) == "Q4_K_M")
        .or_else(|| by_size.get(by_size.len() / 2))
        .copied()
    else {
        return Ok(json!({ "repo": repo, "files": [] }));
    };
    let key = format!("{repo}/{}@{}", reference[0].0, reference[0].2.as_deref().unwrap_or(""));
    let cached = st
        .downloads
        .headers
        .lock()
        .unwrap()
        .iter()
        .find(|h| h.0 == key)
        .map(|h| h.1.clone());
    let head = match cached {
        Some(h) => h,
        None => {
            let h = Arc::new(header(reference, repo)?);
            let mut c = st.downloads.headers.lock().unwrap();
            c.retain(|x| x.0 != key);
            c.push((key, h.clone()));
            let extra = c.len().saturating_sub(HEADER_CACHE);
            c.drain(..extra);
            h
        }
    };
    let stem = model_stem(&reference[0].0);
    let mut out = Vec::new();
    for m in models.iter().filter(|m| model_stem(&m[0].0) == stem) {
        let exact = m[0].0 == reference[0].0;
        let report = if exact {
            raptor_engine::fit::assess(&head, st.cfg.backend, ctx, free)
        } else {
            let g = head.scaled(size(m)).map_err(|e| e.to_string())?;
            raptor_engine::fit::assess(&g, st.cfg.backend, ctx, free)
        };
        out.push(match report {
            Ok(r) => json!({ "path": m[0].0, "exact": exact, "fit": r }),
            Err(e) => json!({ "path": m[0].0, "exact": exact, "error": e.to_string() }),
        });
    }
    Ok(json!({ "repo": repo, "ctx": ctx, "files": out }))
}

#[cfg(windows)]
pub(crate) fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let existing = dir.ancestors().find(|p| p.is_dir())?;
    let wide: Vec<_> = existing.as_os_str().encode_wide().chain([0]).collect();
    let mut available = 0;
    // SAFETY: the terminated path and writable output live through the call.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut available, std::ptr::null_mut(), std::ptr::null_mut()) };
    (ok != 0).then_some(available)
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn free_bytes(_: &Path) -> Option<u64> {
    None
}

#[cfg(unix)]
pub(crate) fn free_bytes(dir: &Path) -> Option<u64> {
    let mut p = dir;
    while !p.exists() {
        p = p.parent()?;
    }
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a valid NUL-terminated path and `s` a properly sized out-parameter.
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
}

/// Queues the download of `paths` (GGUF files of `repo`; sizes and digests come from Hugging Face, not the client).
pub(crate) fn start(st: &Arc<AppState>, repo: &str, paths: &[String], expected_dir: Option<&Path>) -> Result<Value, String> {
    if !valid_repo(repo) {
        return Err("invalid repository name".into());
    }
    if paths.is_empty() || paths.len() > 8 {
        return Err("choose between 1 and 8 files".into());
    }
    let dir = repo_dir(st, repo).ok_or("no models directory configured")?;
    if expected_dir.is_some_and(|expected| dir.parent() != Some(expected)) {
        return Err("The download folder changed. Check the new destination and try again.".into());
    }
    let tree = tree(repo)?;
    let mut files = Vec::new();
    for p in paths {
        let (path, size, sha) = tree
            .iter()
            .find(|(tp, ..)| tp == p)
            .ok_or_else(|| format!("{p}: not a GGUF file of {repo}"))?;
        // A split model downloads as all its parts, whichever part was chosen.
        let parts = if raptor_gguf::split_name(Path::new(path.rsplit('/').next().unwrap_or(path))).is_some_and(|s| s.2 > 1) {
            split_group(&tree, path).ok_or_else(|| format!("{p}: some parts of this split model are missing from the repository"))?
        } else {
            vec![(path.clone(), *size, sha.clone())]
        };
        for (path, size, sha) in parts {
            if files.iter().any(|f: &JobFile| f.path == path) {
                continue;
            }
            let name = dest_name(repo, &path);
            if !safe_file_name(&name) {
                return Err(format!("{path}: this file name cannot be saved safely"));
            }
            // Two files of different folders (`Q4/model.gguf`, `Q8/model.gguf`) would overwrite each other.
            if files.iter().any(|f: &JobFile| f.name.eq_ignore_ascii_case(&name)) {
                return Err(format!("{path}: another chosen file would be saved under the same name ({name})"));
            }
            files.push(JobFile {
                name: name.clone(),
                dest: dir.join(&name),
                path,
                size,
                sha256: sha,
            });
        }
    }
    if files.len() > 64 {
        return Err("more than 64 files in one download".into());
    }
    launch(st, repo, files)
}

fn destination_key(path: &Path) -> PathBuf {
    // Canonicalize the existing prefix only. Newly created directories must
    // map to the same key as they did at admission time.
    let mut key = path.to_owned();
    for ancestor in path.ancestors().skip(1) {
        if let Ok(real) = std::fs::canonicalize(ancestor) {
            if let Ok(tail) = path.strip_prefix(ancestor) {
                key = real.join(tail);
            }
            break;
        }
    }
    if cfg!(windows) {
        PathBuf::from(key.to_string_lossy().to_lowercase())
    } else {
        key
    }
}

fn same_volume(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let device = |p: &Path| p.ancestors().find_map(|p| p.metadata().ok().map(|m| m.dev()));
        device(a) == device(b)
    }
    #[cfg(not(unix))]
    {
        destination_key(a).components().next() == destination_key(b).components().next()
    }
}

fn remaining(f: &JobFile) -> u64 {
    // Existing final files stay in place until every staged shard verifies.
    let part = part_path(&f.dest).metadata().map_or(0, |m| m.len());
    if part > f.size {
        f.size
    } else {
        f.size - part
    }
}

fn check_space(dir: &Path, files: &[JobFile], reserved: u64) -> Result<(), String> {
    let need = files.iter().fold(reserved, |sum, f| sum.saturating_add(remaining(f)));
    if let Some(free) = free_bytes(dir) {
        if need.saturating_add(1 << 30) > free {
            return Err(format!(
                "not enough disk space: {:.1} GB needed including queued transfers plus 1 GiB reserve, {:.1} GB free",
                need as f64 / 1e9,
                free as f64 / 1e9
            ));
        }
    } else if cfg!(windows) {
        return Err("Cannot check free space on the destination drive".into());
    }
    Ok(())
}

/// Queues a job for `files` (checked for free space and for a running download of the same file).
fn launch(st: &Arc<AppState>, repo: &str, files: Vec<JobFile>) -> Result<Value, String> {
    // A resumed transfer stays on its original drive, even after a folder switch.
    let dir = files.first().and_then(|f| f.dest.parent()).ok_or("missing destination")?;
    let dl = &st.downloads;
    let mut jobs = dl.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let mut reserved = 0u64;
    for job in jobs.iter().filter(|j| {
        !j.cancel.load(Ordering::Relaxed)
            && matches!(
                *j.state.lock().unwrap_or_else(|e| e.into_inner()),
                JobState::Queued | JobState::Running | JobState::Verifying
            )
    }) {
        for f in &job.files {
            if files.iter().any(|n| destination_key(&n.dest) == destination_key(&f.dest)) {
                return Err("already downloading".into());
            }
            if same_volume(&f.dest, dir) {
                reserved = reserved.saturating_add(remaining(f));
            }
        }
    }
    check_space(dir, &files, reserved)?;
    let total = files.iter().map(|f| f.size).sum();
    let job = Arc::new(Job {
        id: dl.next.fetch_add(1, Ordering::Relaxed) + 1,
        repo: repo.to_string(),
        files,
        total,
        done: AtomicU64::new(0),
        speed: AtomicU64::new(0),
        state: Mutex::new(JobState::Queued),
        cancel: AtomicBool::new(false),
        current: Mutex::new(String::new()),
    });
    jobs.push(Arc::clone(&job));
    drop(jobs);
    persist(st);
    let st2 = Arc::clone(st);
    let j2 = Arc::clone(&job);
    if let Err(e) = std::thread::Builder::new().name("hf-download".into()).spawn(move || run(&st2, &j2)) {
        *job.state.lock().unwrap() = JobState::Failed(e.to_string());
        persist(st);
        return Err(e.to_string());
    }
    Ok(job_json(&job))
}

/// The catalog id a downloaded file will have: its name without `.gguf`, and for a part of a split model the name
/// without the `-00001-of-0000N` suffix.
pub(crate) fn model_id(name: &str) -> String {
    match raptor_gguf::split_name(Path::new(name)) {
        Some((prefix, _, count)) if count > 1 => prefix,
        _ => name.trim_end_matches(".gguf").to_string(),
    }
}

fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_owned();
    p.push(".part");
    PathBuf::from(p)
}

fn run(st: &Arc<AppState>, job: &Arc<Job>) {
    let _slot = st.downloads.slot.lock().unwrap_or_else(|e| e.into_inner());
    if job.cancel.load(Ordering::Relaxed) {
        *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Cancelled;
        persist(st);
        return;
    }
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Running;
    let result = stage_job(job).and_then(|files| {
        let _load = st.load_lock.blocking_lock();
        let _scan = st.scan_lock.lock().unwrap_or_else(|e| e.into_inner());
        publish_files(&files, &job.cancel)
    });
    // A completed job must not be visible before its published files are indexed.
    st.rescan();
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = match result {
        Ok(()) => JobState::Done,
        Err(_) if job.cancel.load(Ordering::Relaxed) => JobState::Cancelled,
        Err(e) => JobState::Failed(e),
    };
    persist(st);
}

fn stage_job(job: &Job) -> Result<Vec<&JobFile>, String> {
    let mut base = 0;
    let mut staged = Vec::new();
    let dir = job.files.first().and_then(|f| f.dest.parent()).ok_or("missing destination")?;
    publication::recover(dir).map_err(|e| e.to_string())?;
    check_space(dir, &job.files, 0)?;
    for f in &job.files {
        if job.cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        *job.current.lock().unwrap_or_else(|e| e.into_inner()) = f.name.clone();
        if fetch(job, f, base)? {
            staged.push(f);
        }
        base += f.size;
        job.done.store(base, Ordering::Relaxed);
    }
    Ok(staged)
}

mod publication;
use publication::publish_files;
pub(crate) use publication::recover_library;

fn file_sha256(path: &Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut r = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = r.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Some(format!("{:x}", h.finalize()))
}

/// Return true for a newly verified staging file. Never unlink the live model here.
fn fetch(job: &Job, f: &JobFile, base: u64) -> Result<bool, String> {
    use sha2::{Digest, Sha256};
    if f.dest.try_exists().map_err(|e| e.to_string())? {
        let want = f
            .sha256
            .as_ref()
            .ok_or("Cannot replace an existing file without a published checksum")?;
        if f.dest.metadata().map_err(|e| e.to_string())?.len() == f.size {
            let found = file_sha256(&f.dest).ok_or("Cannot verify existing model. Original retained")?;
            if &found == want {
                return Ok(false);
            }
        }
    }
    if let Some(d) = f.dest.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let part = part_path(&f.dest);
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if have > f.size {
        have = 0;
    }
    let mut hasher = Sha256::new();
    if have > 0 {
        // Resume: the digest covers the whole file, so hash what is already there.
        let mut r = std::fs::File::open(&part).map_err(|e| e.to_string())?.take(have);
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = r.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }
    job.done.store(base + have, Ordering::Relaxed);
    let url = format!(
        "{HF}/{}/resolve/main/{}",
        job.repo,
        f.path.split('/').map(enc).collect::<Vec<_>>().join("/")
    );
    if have < f.size {
        let mut req = agent(None).get(&url);
        if let Some(t) = token() {
            req = req.header("Authorization", &format!("Bearer {t}"));
        }
        if have > 0 {
            req = req.header("Range", &format!("bytes={have}-"));
        }
        let resp = req.call().map_err(|e| match e {
            ureq::Error::StatusCode(401 | 403) => "gated or private repository: set HF_TOKEN".to_string(),
            e => format!("download failed: {e}"),
        })?;
        let resumed = resp.status().as_u16() == 206;
        if resumed {
            // `bytes START-END/TOTAL`: appending anywhere but at `have` would corrupt the file.
            let start = resp
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("bytes "))
                .and_then(|v| v.split(['-', '/']).next())
                .and_then(|v| v.trim().parse::<u64>().ok());
            if start != Some(have) {
                let _ = std::fs::remove_file(&part);
                return Err("the server resumed at a different offset: start the download again".into());
            }
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(!resumed)
            .open(&part)
            .map_err(|e| format!("{}: {e}", part.display()))?;
        if resumed {
            file.seek(std::io::SeekFrom::Start(have)).map_err(|e| e.to_string())?;
        } else {
            have = 0;
            hasher = Sha256::new();
        }
        // The body is read on a worker thread so a stalled connection fails after `STALL` instead of hanging this
        // thread (and the single download slot) in a read that cannot be interrupted.
        let (tx, rx) = std::sync::mpsc::sync_channel::<std::io::Result<Vec<u8>>>(2);
        let mut reader = resp.into_body().into_reader();
        std::thread::spawn(move || loop {
            let mut buf = vec![0u8; 1 << 20];
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    buf.truncate(n);
                    if tx.send(Ok(buf)).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    break;
                }
            }
        });
        let mut stalled = 0u64;
        let mut tick = (Instant::now(), have);
        loop {
            if job.cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            let buf = match rx.recv_timeout(Duration::from_secs(2)) {
                Ok(chunk) => chunk.map_err(|e| format!("download interrupted: {e}"))?,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    stalled += 2;
                    if stalled >= STALL.as_secs() {
                        return Err("the connection stalled: start the download again to resume".into());
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            };
            stalled = 0;
            let n = buf.len();
            file.write_all(&buf[..n]).map_err(|e| format!("write failed: {e}"))?;
            hasher.update(&buf[..n]);
            have += n as u64;
            if have > f.size {
                return Err("the server sent more data than the file size".into());
            }
            job.done.store(base + have, Ordering::Relaxed);
            let dt = tick.0.elapsed();
            if dt >= Duration::from_millis(800) {
                job.speed
                    .store(((have - tick.1) as f64 / dt.as_secs_f64()) as u64, Ordering::Relaxed);
                tick = (Instant::now(), have);
            }
        }
        file.flush().map_err(|e| e.to_string())?;
    }
    if have != f.size {
        return Err(format!(
            "incomplete download ({have} of {} bytes): start it again to resume",
            f.size
        ));
    }
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Verifying;
    if let Some(want) = &f.sha256 {
        let got = format!("{:x}", hasher.finalize());
        if &got != want {
            let _ = std::fs::remove_file(&part);
            return Err(format!("{}: checksum mismatch, the file was discarded", f.name));
        }
    }
    std::fs::OpenOptions::new()
        .write(true)
        .open(&part)
        .and_then(|file| file.sync_all())
        .map_err(|e| format!("Cannot sync staging file: {e}"))?;
    *job.state.lock().unwrap_or_else(|e| e.into_inner()) = JobState::Running;
    Ok(true)
}

fn job_json(j: &Job) -> Value {
    let state = j.state.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (state, error) = match state {
        JobState::Queued => ("queued", None),
        JobState::Running => ("running", None),
        JobState::Verifying => ("verifying", None),
        JobState::Done => ("done", None),
        JobState::Failed(e) => ("failed", Some(e)),
        JobState::Cancelled => ("cancelled", None),
        JobState::Interrupted => ("interrupted", None),
    };
    json!({
        "id": j.id,
        "repo": j.repo,
        "models_dir": j.files.first().and_then(|f| f.dest.parent()?.parent()),
        "files": j.files.iter().map(|f| json!({ "name": f.name, "path": f.path, "size": f.size, "model": model_id(&f.name) })).collect::<Vec<_>>(),
        "current": *j.current.lock().unwrap_or_else(|e| e.into_inner()),
        "total": j.total,
        "done": j.done.load(Ordering::Relaxed),
        "speed": if state == "running" { j.speed.load(Ordering::Relaxed) } else { 0 },
        "state": state,
        "error": error,
    })
}

pub(crate) fn list(st: &AppState) -> Value {
    let jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let dir = st.download_dir();
    json!({
        "downloads": jobs.iter().rev().map(|j| job_json(j)).collect::<Vec<_>>(),
        "models_dir": dir,
        "default_dir": st.cfg.models_dirs.first(),
        "folders": st.model_dirs(),
        "can_change_folder": !st.cfg.allow_remote_host,
        "can_browse": !st.cfg.allow_remote_host,
        "library": st.folders.read().unwrap_or_else(|e| e.into_inner()).library,
        "free_bytes": dir.as_deref().and_then(free_bytes),
        "token": token().is_some(),
    })
}

pub(crate) fn cancel(st: &AppState, id: u64) -> bool {
    let jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
    match jobs.iter().find(|j| j.id == id) {
        Some(j) => {
            j.cancel.store(true, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

/// Forgets finished, failed, cancelled and interrupted jobs.
pub(crate) fn clear(st: &AppState) {
    st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner()).retain(|j| {
        matches!(
            *j.state.lock().unwrap_or_else(|e| e.into_inner()),
            JobState::Queued | JobState::Running | JobState::Verifying
        )
    });
    persist(st);
}

/// Starts a new job for the files of a stopped one (failed, cancelled or interrupted), from the partial files on disk.
/// The old job is replaced by the new one.
pub(crate) fn resume(st: &Arc<AppState>, id: u64) -> Result<Value, String> {
    let (repo, files) = {
        let jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let j = jobs.iter().find(|j| j.id == id).ok_or("unknown download")?;
        let stopped = matches!(
            *j.state.lock().unwrap_or_else(|e| e.into_inner()),
            JobState::Failed(_) | JobState::Cancelled | JobState::Interrupted
        );
        if !stopped {
            return Err("the download is not stopped".into());
        }
        (j.repo.clone(), j.files.clone())
    };
    let r = launch(st, &repo, files)?;
    st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner()).retain(|j| j.id != id);
    persist(st);
    Ok(r)
}

const JOBS_FILE: &str = ".raptor-downloads.json";

fn jobs_file(st: &AppState) -> Option<PathBuf> {
    st.cfg.models_dirs.first().map(|d| crate::legacy::profile_path(d, JOBS_FILE))
}

/// Writes the job list next to the models (atomically), so a restart does not forget what was downloading.
fn persist(st: &AppState) {
    let _writer = st.downloads.journal.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = jobs_file(st) else { return };
    let jobs: Vec<Value> = st
        .downloads
        .jobs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|j| {
            let mut v = job_json(j);
            v["files"] = j
                .files
                .iter()
                .map(|f| json!({ "path": f.path, "name": f.name, "size": f.size, "sha256": f.sha256 }))
                .collect();
            v
        })
        .collect();
    let body = json!({ "jobs": jobs }).to_string();
    let tmp = path.with_extension("json.tmp");
    if std::fs::create_dir_all(path.parent().unwrap_or(Path::new("."))).is_ok()
        && std::fs::write(&tmp, body).is_ok()
        && std::fs::rename(&tmp, &path).is_err()
    {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Loads the jobs a previous run left behind. Jobs that were still going are marked interrupted: nothing resumes by
/// itself, the Downloads page offers Resume. Destination paths are rebuilt from the repo and file name, never read from
/// the file.
pub(crate) fn restore(st: &AppState) {
    let Some(path) = jobs_file(st) else { return };
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return };
    let mut jobs = st.downloads.jobs.lock().unwrap_or_else(|e| e.into_inner());
    let mut newest = 0;
    // Stored newest first (the list endpoint reverses); push oldest first.
    for jv in v["jobs"].as_array().into_iter().flatten().rev().take(100) {
        let (Some(id), Some(repo)) = (jv["id"].as_u64(), jv["repo"].as_str()) else {
            continue;
        };
        if !valid_repo(repo) {
            continue;
        }
        // Resolve only a configured root. Older queues always targeted the first directory.
        let roots = st.model_dirs();
        let root = match jv["models_dir"].as_str() {
            Some(saved) => roots.iter().find(|p| p.as_path() == Path::new(saved)),
            None => roots.first(),
        };
        let Some(base) = root else { continue };
        let dir = base.join(repo.replace('/', "_"));
        let mut files = Vec::new();
        for f in jv["files"].as_array().into_iter().flatten() {
            let (Some(name), Some(size)) = (f["name"].as_str(), f["size"].as_u64()) else {
                continue;
            };
            if !safe_file_name(name) {
                continue;
            }
            files.push(JobFile {
                path: f["path"].as_str().unwrap_or(name).to_string(),
                name: name.to_string(),
                size,
                sha256: f["sha256"].as_str().filter(|h| h.len() == 64).map(str::to_string),
                dest: dir.join(name),
            });
        }
        if files.is_empty() {
            continue;
        }
        let state = match jv["state"].as_str() {
            Some("done") => JobState::Done,
            Some("failed") => JobState::Failed(jv["error"].as_str().unwrap_or("failed").to_string()),
            Some("cancelled") => JobState::Cancelled,
            _ => JobState::Interrupted,
        };
        // Bytes on disk: finished files and the partial one.
        let on_disk: u64 = files
            .iter()
            .map(|f| match std::fs::metadata(&f.dest) {
                Ok(m) if m.len() == f.size => f.size,
                _ => std::fs::metadata(part_path(&f.dest)).map(|m| m.len().min(f.size)).unwrap_or(0),
            })
            .sum();
        newest = newest.max(id);
        jobs.push(Arc::new(Job {
            id,
            repo: repo.to_string(),
            total: files.iter().map(|f| f.size).sum(),
            done: AtomicU64::new(if state == JobState::Done {
                files.iter().map(|f| f.size).sum()
            } else {
                on_disk
            }),
            files,
            speed: AtomicU64::new(0),
            state: Mutex::new(state),
            cancel: AtomicBool::new(false),
            current: Mutex::new(String::new()),
        }));
    }
    st.downloads.next.store(newest, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_stem_groups_quantizations_of_one_model() {
        let s = super::model_stem;
        assert_eq!(s("Qwen3-4B-Q4_K_M.gguf"), s("sub/Qwen3-4B-UD-IQ2_XXS.gguf"));
        assert_eq!(s("Qwen3-4B-Q4_K_M.gguf"), s("BF16/Qwen3-4B-BF16-00001-of-00002.gguf"));
        assert_ne!(s("Qwen3-4B-Q4_K_M.gguf"), s("Qwen3-8B-Q4_K_M.gguf"));
    }

    use super::*;

    #[test]
    fn file_names_cannot_leave_the_models_directory() {
        for ok in ["model-Q4_K_M.gguf", "mmproj-F16.gguf", "gemma-3-4b-it-UD-Q4_K_XL.gguf", "a b.gguf"] {
            assert!(safe_file_name(ok), "{ok}");
        }
        for bad in [
            "",
            ".",
            "..",
            ".hidden.gguf",
            "\\evil.gguf",
            "C:\\evil.gguf",
            "C:evil.gguf",
            "a/b.gguf",
            "x\u{0}y.gguf",
            "nul.gguf",
            "COM1.gguf",
            "lpt9.txt",
            "trailing.",
            "bad|name.gguf",
            "q?.gguf",
        ] {
            assert!(!safe_file_name(bad), "{bad:?}");
        }
        // A remote path's last segment is what is checked: `dir/..` and backslash names are refused.
        assert!(!safe_file_name(&dest_name("o/r", "dir/..")));
        assert!(!safe_file_name(&dest_name("o/r", "dir/\\evil.gguf")));
    }

    #[test]
    fn names_quants_and_repos() {
        assert_eq!(quant_of("gemma-3-4b-it-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(quant_of("gemma-3-4b-it-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL");
        assert_eq!(quant_of("Qwen3-8B-IQ2_XXS.gguf"), "IQ2_XXS");
        assert_eq!(quant_of("gemma-3-4b-it-BF16.gguf"), "BF16");
        assert_eq!(quant_of("mmproj-F16.gguf"), "F16");
        assert_eq!(quant_of("big-model-Q4_K_M-00001-of-00003.gguf"), "Q4_K_M");
        assert_eq!(split_part("big-model-Q4_K_M-00002-of-00003.gguf"), Some((2, 3)));
        assert_eq!(split_part("gemma-3-4b-it-Q4_K_M.gguf"), None);
        assert!(valid_repo("unsloth/gemma-3-4b-it-GGUF"));
        assert!(!valid_repo("../etc"));
        assert!(!valid_repo("a/b/c"));
        assert!(!valid_repo("owner/.hidden"));
        assert_eq!(
            dest_name("unsloth/gemma-3-4b-it-GGUF", "mmproj-F16.gguf"),
            "mmproj-gemma-3-4b-it-F16.gguf"
        );
        assert_ne!(dest_name("o/r", "Q4/test.gguf"), dest_name("o/r", "Q8/test.gguf"));
        for prefix in ["mtp-", "dflash-"] {
            let head = dest_name("o/r", &format!("Q4/{prefix}test.gguf"));
            assert_eq!(head, format!("{prefix}{}", dest_name("o/r", "Q4/test.gguf")));
        }
        assert_eq!(split_part(&dest_name("o/r", "Q4/test-00001-of-00002.gguf")), Some((1, 2)));
        assert_eq!(dest_name("x/Foo-GGUF", "mmproj-Foo-f16.gguf"), "mmproj-Foo-f16.gguf");
        assert_eq!(enc("a b/ç"), "a%20b%2F%C3%A7");
    }

    fn state_in(dir: &Path) -> Arc<AppState> {
        AppState::new(crate::ServerConfig {
            models_dirs: vec![dir.to_path_buf()],
            ..Default::default()
        })
    }

    #[test]
    fn checksum_failure_keeps_existing_model() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("test.gguf");
        std::fs::write(&dest, b"old").unwrap();
        std::fs::write(part_path(&dest), b"bad").unwrap();
        let file = JobFile {
            path: "test.gguf".into(),
            name: "test.gguf".into(),
            size: 3,
            sha256: Some("0".repeat(64)),
            dest: dest.clone(),
        };
        let job = Job {
            id: 0,
            repo: "test/model".into(),
            files: vec![file],
            total: 3,
            done: 0.into(),
            speed: 0.into(),
            state: Mutex::new(JobState::Running),
            cancel: false.into(),
            current: Mutex::new(String::new()),
        };
        assert!(stage_job(&job).err().unwrap().contains("checksum mismatch"));
        assert_eq!(std::fs::read(dest).unwrap(), b"old");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn replacement_rolls_back_and_cancel_preserves_originals() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        std::fs::create_dir_all(&dir).unwrap();
        let files: Vec<_> = (1..=2)
            .map(|i| {
                let name = format!("test-{i:05}-of-00002.gguf");
                let dest = dir.join(&name);
                std::fs::write(&dest, b"old").unwrap();
                JobFile {
                    path: name.clone(),
                    name,
                    dest,
                    size: 3,
                    sha256: None,
                }
            })
            .collect();
        let all = files.iter().collect::<Vec<_>>();
        std::fs::write(part_path(&files[1].dest), b"new").unwrap();
        let cancel = AtomicBool::new(false);
        assert!(publish_files(&all, &cancel).is_err());
        for f in &files {
            assert_eq!(std::fs::read(&f.dest).unwrap(), b"old");
        }
        assert_eq!(remaining(&files[1]), 0);
        assert!(check_space(&dir, &files, u64::MAX).is_err());
        std::fs::write(part_path(&files[0].dest), b"new").unwrap();
        assert!(publish_files(&all, &AtomicBool::new(true)).is_err());
        for f in &files {
            assert_eq!(std::fs::read(&f.dest).unwrap(), b"old");
        }
        publish_files(&all, &cancel).unwrap();
        for f in &files {
            assert_eq!(std::fs::read(&f.dest).unwrap(), b"new");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn background_progress_outlives_the_queue_response() {
        // A complete .part exercises the real worker, verification and rename without network access.
        let dir = std::env::temp_dir().join(format!("raptor-hf-progress-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("o_r")).unwrap();
        let st = state_in(&dir);
        let dest = dir.join("o_r").join("test.gguf");
        std::fs::write(part_path(&dest), b"abc").unwrap();
        let file = JobFile {
            path: "Q4/test.gguf".into(),
            name: "test.gguf".into(),
            dest: dest.clone(),
            size: 3,
            sha256: file_sha256(&part_path(&dest)),
        };
        {
            let _slot = st.downloads.slot.lock().unwrap();
            let response = launch(&st, "o/r", vec![file.clone()]).unwrap();
            assert_eq!(launch(&st, "o/r", vec![file]).unwrap_err(), "already downloading");
            assert_eq!(response["state"], "queued");
            assert_eq!(response["files"][0]["path"], "Q4/test.gguf");
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let job = &list(&st)["downloads"][0];
            if job["state"] == "done" {
                assert_eq!(job["done"], 3);
                assert_eq!(job["total"], 3);
                assert!(st.scan_issues.read().unwrap().iter().any(|issue| issue.path == dest));
                break;
            }
            assert!(Instant::now() < deadline && job["state"] != "failed", "{job}");
            std::thread::sleep(Duration::from_millis(10));
        }
        let _finished = st.downloads.slot.lock().unwrap();
        assert_eq!(std::fs::read(dest).unwrap(), b"abc");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn jobs_survive_a_restart_as_interrupted() {
        let dir = std::env::temp_dir().join(format!("raptor-hf-restore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("o_r")).unwrap();
        // A partial download on disk: 3 of 10 bytes.
        std::fs::write(dir.join("o_r").join("m-Q4.gguf.part"), b"abc").unwrap();
        let file = |name: &str| JobFile {
            path: name.into(),
            name: name.into(),
            size: 10,
            sha256: Some("a".repeat(64)),
            dest: dir.join("o_r").join(name),
        };
        let job = |id: u64, state: JobState, files: Vec<JobFile>| {
            Arc::new(Job {
                id,
                repo: "o/r".into(),
                total: files.iter().map(|f| f.size).sum(),
                files,
                done: AtomicU64::new(0),
                speed: AtomicU64::new(0),
                state: Mutex::new(state),
                cancel: AtomicBool::new(false),
                current: Mutex::new(String::new()),
            })
        };
        let st = state_in(&dir);
        {
            let mut jobs = st.downloads.jobs.lock().unwrap();
            jobs.push(job(4, JobState::Running, vec![file("m-Q4.gguf")]));
            jobs.push(job(5, JobState::Failed("boom".into()), vec![file("n.gguf")]));
        }
        persist(&st);
        // A hand-edited entry with a path in its file name is dropped.
        let path = dir.join(JOBS_FILE);
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v["jobs"].as_array_mut().unwrap().push(json!({
            "id": 9, "repo": "o/r", "state": "running", "files": [ { "name": "../../evil.gguf", "size": 1 } ]
        }));
        std::fs::write(&path, v.to_string()).unwrap();

        let st2 = state_in(&dir);
        let l = list(&st2);
        let jobs = l["downloads"].as_array().unwrap();
        assert_eq!(jobs.len(), 2, "{l}");
        let by_id = |id: u64| jobs.iter().find(|j| j["id"] == id).unwrap();
        assert_eq!(by_id(4)["state"], "interrupted");
        assert_eq!(by_id(4)["done"], 3);
        assert_eq!(by_id(4)["files"][0]["name"], "m-Q4.gguf");
        assert_eq!(
            (by_id(5)["state"].as_str(), by_id(5)["error"].as_str()),
            (Some("failed"), Some("boom"))
        );
        assert_eq!(st2.downloads.next.load(Ordering::Relaxed), 5);
        // Only stopped jobs can be resumed.
        assert!(resume(&st2, 99).is_err());
        clear(&st2);
        assert!(
            list(&st2)["downloads"].as_array().unwrap().is_empty(),
            "stopped jobs are cleared, running ones are not"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_models_are_grouped_by_directory_prefix_and_count() {
        let t = |p: &str| (p.to_string(), 10u64, None);
        let tree = vec![
            t("Q4/m-Q4-00001-of-00002.gguf"),
            t("Q4/m-Q4-00002-of-00002.gguf"),
            t("Q8/m-Q8-00001-of-00003.gguf"),
            t("Q8/m-Q8-00003-of-00003.gguf"),
            t("m-F16.gguf"),
        ];
        let g = split_group(&tree, "Q4/m-Q4-00002-of-00002.gguf").unwrap();
        assert_eq!(
            g.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(),
            ["Q4/m-Q4-00001-of-00002.gguf", "Q4/m-Q4-00002-of-00002.gguf"]
        );
        // The 8-bit model lacks its second part.
        assert!(split_group(&tree, "Q8/m-Q8-00001-of-00003.gguf").is_none());
        assert!(split_group(&tree, "m-F16.gguf").is_none());
        assert_eq!(model_id("m-Q4-00001-of-00002.gguf"), "m-Q4");
        assert_eq!(model_id("m-F16.gguf"), "m-F16");
    }
}
