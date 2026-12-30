//! Local-only Raptor Drive management. No user-provided paths, repositories or URLs.
use crate::{oai_error, AppState};
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use raptor_engine::{
    raptor::{self, Pack, Target, Trace},
    NativeEngine,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

mod catalog;

#[derive(Deserialize, PartialEq, Eq, Copy, Clone)]
#[serde(rename_all = "lowercase")]
enum Action {
    Inspect,
    Check,
    Build,
    Stagev2,
    Discardcandidate,
    Applycandidate,
    Revertcandidate,
    Prunecandidate,
    Replay,
    Download,
    Off,
    Auto,
    ResetPrior,
}

#[derive(Deserialize)]
pub(crate) struct Request {
    model: String,
    action: Action,
    #[serde(default)]
    examples: String,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    remove_rules: Vec<u32>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    reference: String,
    #[serde(default)]
    sha256: Option<String>,
}

fn location(base: &Path, id: &str) -> PathBuf {
    base.join(".raptor-drive").join(format!("{:x}.pack", Sha256::digest(id.as_bytes())))
}

fn read(path: &Path) -> Result<(&'static str, Vec<u8>), String> {
    let (source, data, _) = read_record(path)?;
    Ok((source, data))
}

fn read_record(path: &Path) -> Result<(&'static str, Vec<u8>, Option<catalog::Identity>), String> {
    let f = match fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(("automatic", vec![], None)),
        Err(e) => return Err(e.to_string()),
    };
    let mut data = Vec::new();
    f.take(raptor::MAX_BYTES as u64 + 4102)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.first() == Some(&b'H') {
        if data.len() < 5 {
            return Err("Invalid saved Drive release record".into());
        }
        let len = u32::from_le_bytes(data[1..5].try_into().map_err(|_| "Invalid Drive release header")?) as usize;
        if len == 0 || len > 4096 || data.len() < 5 + len || data.len() - 5 - len > raptor::MAX_BYTES {
            return Err("Invalid saved Drive release record".into());
        }
        let identity = serde_json::from_slice(&data[5..5 + len]).map_err(|_| "Invalid saved Drive release identity")?;
        return Ok(("github", data[5 + len..].to_vec(), Some(identity)));
    }
    if data.len() > raptor::MAX_BYTES + 1 {
        return Err("Saved drafter is too large".into());
    }
    let source = match data.first() {
        Some(b'L') => "local",
        Some(b'G') => "github",
        Some(b'0') if data.len() == 1 => "off",
        _ => return Err("Unrecognized saved drafter".into()),
    };
    data.remove(0);
    Ok((source, data, None))
}

pub(crate) fn apply(engine: &mut NativeEngine, base: &Path, id: &str) -> Result<(), String> {
    engine.set_drive_prior_directory(&base.join(".raptor-drive"));
    let (source, data, identity) = read_record(&location(base, id))?;
    let saved_version = match identity.as_ref() {
        Some(identity) => {
            let target = engine.drive_target().ok_or("Drive target unavailable")?;
            Some(identity.validate(&data, target)?.to_owned())
        }
        None if source == "github" => raptor::pack_version(&format!("{:x}", Sha256::digest(&data))).map(str::to_owned),
        None => None,
    };
    match source {
        "automatic" => Ok(()),
        "off" => engine.configure_raptor(None, source),
        _ => engine.configure_raptor(Some(&data), source),
    }?;
    engine.set_drive_pack_version(saved_version);
    engine.set_drive_prior_directory(&base.join(".raptor-drive"));
    Ok(())
}

fn persist(path: &Path, action: Action, bytes: &[u8]) -> Result<(), String> {
    persist_record(path, action, bytes, None)
}

fn persist_record(path: &Path, action: Action, bytes: &[u8], identity: Option<&catalog::Identity>) -> Result<(), String> {
    if action == Action::Auto {
        return match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.to_string()),
        };
    }
    let mut data = vec![match (action, identity) {
        (Action::Download, Some(_)) => b'H',
        (Action::Build, None) => b'L',
        (Action::Download, None) => b'G',
        (Action::Off, None) => b'0',
        _ => return Err("Invalid operation".into()),
    }];
    if let Some(identity) = identity {
        let header = serde_json::to_vec(identity).map_err(|e| e.to_string())?;
        if header.len() > 4096 {
            return Err("Drive release identity is too large".into());
        }
        data.extend_from_slice(&(header.len() as u32).to_le_bytes());
        data.extend_from_slice(&header);
    }
    data.extend_from_slice(bytes);
    fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| e.to_string())?;
    let result = (|| -> std::io::Result<()> {
        use std::io::Write;
        file.write_all(&data)?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    let result = result.and_then(|_| fs::rename(&tmp, path));
    if let Err(e) = result {
        let _ = fs::remove_file(tmp);
        return Err(e.to_string());
    }
    Ok(())
}

struct Prepared {
    target: Target,
    template_hash: Option<String>,
    offers: Vec<catalog::Offer>,
    data: Vec<u8>,
    identity: Option<catalog::Identity>,
    automatic_key: Option<String>,
    replay: Option<serde_json::Value>,
}

fn validate_examples(files: &[String]) -> Result<(), String> {
    if files.len() > 32
        || files
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.len()))
            .filter(|n| *n <= 65536)
            .is_none()
    {
        return Err("Use at most 32 whole examples and 64 KiB total".into());
    }
    if files.iter().any(|s| s.trim().is_empty()) {
        return Err("Examples must not be empty".into());
    }
    Ok(())
}

fn stage_candidate(path: &Path, data: &[u8]) -> Result<(), String> {
    use std::io::Write;
    fs::create_dir_all(path.parent().ok_or("Missing candidate directory")?).map_err(|e| e.to_string())?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    if let Err(error) = file.write_all(data).and_then(|_| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(error.to_string());
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct CandidateBackup {
    source: String,
    data: Vec<u8>,
    applied_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    identity: Option<catalog::Identity>,
}

fn template_status(pack: &Pack, actual: Option<&str>) -> &'static str {
    match (pack.template_sha256.as_deref(), actual) {
        (None, _) => "unknown",
        (Some(expected), Some(actual)) if expected == actual => "match",
        _ => "mismatch",
    }
}

fn prune_candidate(path: &Path, target: &Target, template: Option<&str>, remove: &[u32]) -> Result<(), String> {
    let candidate = path.with_extension("candidate");
    let mut data = Vec::new();
    fs::File::open(&candidate)
        .map_err(|e| e.to_string())?
        .take(raptor::MAX_BYTES as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    let pack = Pack::decode(&data, target)?;
    if template_status(&pack, template) == "mismatch" {
        return Err("Drive candidate chat template mismatch".into());
    }
    let pruned = pack.prune(remove)?;
    let bytes = serde_json::to_vec(&pruned).map_err(|e| e.to_string())?;
    Pack::decode(&bytes, target)?;
    let temp = candidate.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    stage_candidate(&temp, &bytes)?;
    if let Err(e) = fs::rename(&temp, &candidate) {
        let _ = fs::remove_file(temp);
        return Err(e.to_string());
    }
    Ok(())
}

fn apply_candidate(path: &Path, target: &Target, template: Option<&str>) -> Result<(), String> {
    let candidate_path = path.with_extension("candidate");
    let mut candidate = Vec::new();
    fs::File::open(candidate_path)
        .map_err(|e| e.to_string())?
        .take(raptor::MAX_BYTES as u64 + 1)
        .read_to_end(&mut candidate)
        .map_err(|e| e.to_string())?;
    let pack = Pack::decode(&candidate, target)?;
    if template_status(&pack, template) == "mismatch" {
        return Err("Drive candidate chat template mismatch".into());
    }
    let (source, data, identity) = read_record(path)?;
    if matches!(source, "local" | "github") {
        let previous = Pack::decode(&data, target)?;
        if let Some(identity) = identity.as_ref() {
            identity.validate(&data, target)?;
        }
        if template_status(&previous, template) == "mismatch" {
            return Err("Previous pack chat template mismatch; it cannot be safely restored".into());
        }
    }
    let backup = CandidateBackup {
        source: source.into(),
        data,
        applied_sha256: format!("{:x}", Sha256::digest(&candidate)),
        identity,
    };
    let backup_path = path.with_extension("previous");
    stage_candidate(&backup_path, &serde_json::to_vec(&backup).map_err(|e| e.to_string())?)?;
    if let Err(error) = persist(path, Action::Build, &candidate) {
        let _ = fs::remove_file(backup_path);
        return Err(error);
    }
    Ok(())
}

fn revert_candidate(path: &Path, target: &Target, template: Option<&str>) -> Result<(), String> {
    let backup_path = path.with_extension("previous");
    let mut bytes = Vec::new();
    fs::File::open(&backup_path)
        .map_err(|e| e.to_string())?
        .take((raptor::MAX_BYTES as u64 * 4) + 1024)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let backup: CandidateBackup = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let (source, current) = read(path)?;
    if source != "local" || format!("{:x}", Sha256::digest(&current)) != backup.applied_sha256 {
        return Err("The active pack changed after apply; rollback was not performed".into());
    }
    let action = match backup.source.as_str() {
        "automatic" if backup.data.is_empty() => Action::Auto,
        "off" if backup.data.is_empty() => Action::Off,
        "local" | "github" => {
            let pack = Pack::decode(&backup.data, target)?;
            if let Some(identity) = backup.identity.as_ref() {
                if backup.source != "github" {
                    return Err("Invalid saved previous Drive release identity".into());
                }
                identity.validate(&backup.data, target)?;
            }
            if template_status(&pack, template) == "mismatch" {
                return Err("Previous pack chat template mismatch".into());
            }
            if backup.source == "local" {
                Action::Build
            } else {
                Action::Download
            }
        }
        _ => return Err("Invalid saved previous Drive state".into()),
    };
    if backup.identity.is_some() && action != Action::Download {
        return Err("Invalid saved previous Drive release identity".into());
    }
    persist_record(path, action, &backup.data, backup.identity.as_ref())?;
    fs::remove_file(backup_path).map_err(|e| format!("Previous state restored, but backup removal failed: {e}"))
}

fn prepare(
    file: &Path,
    path: &Path,
    action: Action,
    examples: &str,
    files: &[String],
    requested: Option<&str>,
    automatic_reset: bool,
    prompt: &str,
    reference: &str,
) -> Result<Prepared, String> {
    let g = raptor_gguf::GgufFile::open(file).map_err(|e| e.to_string())?;
    let cfg = raptor_engine::ModelConfig::from_gguf(&g).map_err(|e| e.to_string())?;
    if cfg.canvas.is_some() || (cfg.is_hybrid && cfg.arch != "qwen4exp") {
        return Err("This architecture does not support Raptor Drive verification yet".into());
    }
    let tok = raptor_tok::Tokenizer::from_gguf(&g).map_err(|e| e.to_string())?;
    let template_hash = Pack::template_hash(&tok);
    let target = Target::identify(&g, &tok);
    let offers = match action {
        Action::Download | Action::Check => catalog::check(&target)?,
        _ => vec![],
    };
    let mut identity = None;
    let data = match action {
        Action::Build => serde_json::to_vec(&Pack::train(target.clone(), &tok, examples)?).map_err(|e| e.to_string())?,
        Action::Stagev2 => {
            validate_examples(files)?;
            if files.is_empty() {
                return Err("Select at least one whole example".into());
            }
            let traces: Vec<Trace> = files
                .iter()
                .enumerate()
                .map(|(i, text)| Trace {
                    family: format!("local-file-{i}"),
                    domain: "code".into(),
                    prompt: text.clone(),
                    tokens: tok.encode(text, false, false),
                    prompt_tokens: vec![],
                })
                .collect();
            let (pack, _) = Pack::learn(target.clone(), &tok, &traces, &[])?;
            serde_json::to_vec(&pack).map_err(|e| e.to_string())?
        }
        Action::Download => {
            let (bytes, release) = catalog::download(&offers, requested, &target)?;
            identity = Some(release);
            bytes
        }
        _ => vec![],
    };
    if matches!(action, Action::Build | Action::Stagev2 | Action::Download) {
        let pack = Pack::decode(&data, &target)?;
        if template_status(&pack, template_hash.as_deref()) == "mismatch" {
            return Err("Drive pack chat template mismatch".into());
        }
    }
    let automatic_key = if automatic_reset {
        let pack = Pack::automatic(target.clone(), &tok)?;
        let bytes = serde_json::to_vec(&pack).map_err(|e| e.to_string())?;
        Some(format!("{:x}", Sha256::digest(&bytes)))
    } else {
        None
    };
    let replay = if action == Action::Replay {
        if prompt.trim().is_empty() || reference.trim().is_empty() || prompt.len().saturating_add(reference.len()) > 65536 {
            return Err("Provide a prompt and held-out reference, at most 64 KiB combined".into());
        }
        let (source, current) = read(path)?;
        let baseline = match source {
            "automatic" => Pack::automatic(target.clone(), &tok)?,
            "local" | "github" => Pack::decode(&current, &target)?,
            _ => return Err("Select an active Drive pack before replay".into()),
        };
        let mut candidate_data = Vec::new();
        fs::File::open(path.with_extension("candidate"))
            .map_err(|e| e.to_string())?
            .take(raptor::MAX_BYTES as u64 + 1)
            .read_to_end(&mut candidate_data)
            .map_err(|e| e.to_string())?;
        let candidate = Pack::decode(&candidate_data, &target)?;
        if [&baseline, &candidate]
            .iter()
            .any(|pack| template_status(pack, template_hash.as_deref()) == "mismatch")
        {
            return Err("Drive pack chat template mismatch".into());
        }
        Some(json!({
            "baseline": baseline.offline_replay(&tok, prompt, reference)?,
            "candidate": candidate.offline_replay(&tok, prompt, reference)?,
            "baseline_source": source,
        }))
    } else {
        None
    };
    Ok(Prepared {
        target,
        template_hash,
        offers,
        data,
        identity,
        automatic_key,
        replay,
    })
}

pub(crate) async fn manage(State(st): State<Arc<AppState>>, Json(req): Json<Request>) -> Response {
    if !raptor::available() || st.cfg.backend != raptor_engine::BackendKind::Vulkan || st.cfg.allow_remote_host {
        return oai_error(StatusCode::BAD_REQUEST, "Raptor Drive requires local Windows Vulkan administration");
    }
    // A preference write must never resolve a partial or empty name to another model.
    let Some(entry) = st
        .catalog()
        .iter()
        .find(|entry| entry.id == req.model && !req.model.trim().is_empty())
        .cloned()
        .filter(|e| !e.is_mmproj && !raptor_gguf::catalog::is_speech_arch(&e.arch) && st.engine_kind(e) == "native-vulkan")
    else {
        return oai_error(StatusCode::NOT_FOUND, "Choose a downloaded native text model");
    };
    let Some(base) = st.cfg.models_dirs.first() else {
        return oai_error(StatusCode::BAD_REQUEST, "Missing base models folder");
    };
    let path = location(base, &entry.id);
    let action = req.action;
    let remove_rules = req.remove_rules.clone();
    let file = entry.path.clone();
    let _job = st.drive_lock.lock().await;
    let automatic_reset = if action == Action::ResetPrior {
        match read(&path) {
            Ok((source, _)) => source == "automatic",
            Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
        }
    } else {
        false
    };
    let prepare_path = path.clone();
    let job = tokio::task::spawn_blocking(move || {
        prepare(
            &file,
            &prepare_path,
            action,
            &req.examples,
            &req.files,
            req.sha256.as_deref(),
            automatic_reset,
            &req.prompt,
            &req.reference,
        )
    })
    .await;
    let prepared = match job {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return oai_error(StatusCode::BAD_REQUEST, e),
        Err(_) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, "Drafter worker stopped"),
    };
    let _load = st.load_lock.lock().await;
    if !st.current_entry(&entry) {
        return oai_error(StatusCode::CONFLICT, "Model changed. Refresh and retry");
    }
    let mut unloaded = false;
    if action == Action::ResetPrior {
        let (source, bytes) = match read(&path) {
            Ok(value) => value,
            Err(e) => return oai_error(StatusCode::BAD_REQUEST, e),
        };
        let key = if source == "automatic" {
            match prepared.automatic_key.as_ref() {
                Some(key) => key.clone(),
                None => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, "Automatic pack identity unavailable"),
            }
        } else {
            let pack = match Pack::decode(&bytes, &prepared.target) {
                Ok(pack) => pack,
                Err(_) => return oai_error(StatusCode::BAD_REQUEST, "Select a valid Drive pack to reset its prior"),
            };
            let canonical = match serde_json::to_vec(&pack) {
                Ok(bytes) => bytes,
                Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            };
            format!("{:x}", Sha256::digest(&canonical))
        };
        let store = raptor::policy::PriorStore::new(base.join(".raptor-drive"));
        if let Err(e) = store.reset(&prepared.target.fingerprint, &key) {
            return oai_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Could not reset Drive prior: {e}"));
        }
    } else if action == Action::Stagev2 {
        let candidate = path.with_extension("candidate");
        if let Err(e) = stage_candidate(&candidate, &prepared.data) {
            return oai_error(
                StatusCode::CONFLICT,
                format!("Could not stage candidate without overwriting an existing one: {e}"),
            );
        }
    } else if action == Action::Discardcandidate {
        match fs::remove_file(path.with_extension("candidate")) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else if action == Action::Prunecandidate {
        if let Err(e) = prune_candidate(&path, &prepared.target, prepared.template_hash.as_deref(), &remove_rules) {
            return oai_error(StatusCode::CONFLICT, e);
        }
    } else if matches!(action, Action::Applycandidate | Action::Revertcandidate) {
        let result = if action == Action::Applycandidate {
            apply_candidate(&path, &prepared.target, prepared.template_hash.as_deref())
        } else {
            revert_candidate(&path, &prepared.target, prepared.template_hash.as_deref())
        };
        if let Err(e) = result {
            return oai_error(StatusCode::CONFLICT, e);
        }
        unloaded = st.resident(&entry.id).await;
        if unloaded {
            st.sleep_model_locked(&entry.id).await;
        }
    } else if !matches!(action, Action::Inspect | Action::Check | Action::Replay) {
        if let Err(e) = persist_record(&path, action, &prepared.data, prepared.identity.as_ref()) {
            return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
        unloaded = st.resident(&entry.id).await;
        if unloaded {
            st.sleep_model_locked(&entry.id).await;
        }
    }
    let (mut source, data, identity, mut compatibility_error) = match read_record(&path) {
        Ok((source, data, identity)) => (source, data, identity, None),
        Err(error) => ("invalid", vec![], None, Some(error)),
    };
    let pack = if matches!(source, "local" | "github") {
        match Pack::decode(&data, &prepared.target) {
            Ok(p) if template_status(&p, prepared.template_hash.as_deref()) != "mismatch" => {
                if let Some(identity) = identity.as_ref() {
                    if let Err(error) = identity.validate(&data, &prepared.target) {
                        source = "invalid";
                        compatibility_error = Some(error);
                        None
                    } else {
                        Some(p)
                    }
                } else {
                    Some(p)
                }
            }
            Ok(_) => {
                source = "invalid";
                compatibility_error = Some("Drive pack chat template mismatch".into());
                None
            }
            Err(error) => {
                source = "invalid";
                compatibility_error = Some(error);
                None
            }
        }
    } else {
        None
    };
    let digest = pack.as_ref().map(|_| format!("{:x}", Sha256::digest(&data)));
    let pack_version = if source == "github" {
        identity
            .as_ref()
            .and_then(|identity| identity.validate(&data, &prepared.target).ok())
            .map(str::to_owned)
            .or_else(|| digest.as_deref().and_then(raptor::pack_version).map(str::to_owned))
    } else {
        None
    };
    let candidate_result = fs::File::open(path.with_extension("candidate"))
        .map_err(|e| e.to_string())
        .and_then(|file| {
            let mut bytes = Vec::new();
            file.take(raptor::MAX_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
                .map_err(|e| e.to_string())?;
            let pack = Pack::decode(&bytes, &prepared.target)?;
            if template_status(&pack, prepared.template_hash.as_deref()) == "mismatch" {
                return Err("Drive candidate chat template mismatch".into());
            }
            Ok(pack)
        });
    let candidate_exists = path.with_extension("candidate").exists();
    let candidate_error = if candidate_exists {
        candidate_result.as_ref().err().cloned()
    } else {
        None
    };
    let candidate = candidate_result.ok();
    Json(json!({
        "model": entry.id, "family": prepared.target.family(), "source": source,
        "offers": prepared.offers, "rules": pack.as_ref().map(|p| p.rules.len()), "unloaded": unloaded,
        "pack_format": pack.as_ref().map(|p| p.version), "compatibility_error": compatibility_error,
        "template_compatibility": pack.as_ref().map(|p| template_status(p, prepared.template_hash.as_deref())).or_else(|| {
            compatibility_error.as_deref().filter(|e| e.contains("template mismatch")).map(|_| "mismatch")
        }),
        "version": raptor_engine::release_version(),
        "pack_version": pack_version,
        "installed_sha256": digest.filter(|_| source == "github"),
        "candidate_staged": candidate_exists,
        "candidate_error": candidate_error,
        "candidate_rules": candidate.as_ref().map(|p| p.rules.len()),
        "candidate_preview": candidate.as_ref().map(|p| p.rules.iter().take(128).enumerate().map(|(id, (prefix, suffix))| json!({"id": id, "prefix": prefix, "suffix": suffix})).collect::<Vec<_>>()),
        "candidate_revert_available": path.with_extension("previous").exists(),
        "offline_replay": prepared.replay,
    }))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v2_examples_are_bounded_and_preserve_separate_files() {
        let files = vec!["fn main() {\n    x();\n}\n".into(), "second\n".into()];
        assert!(validate_examples(&files).is_ok());
        assert_eq!(files[0], "fn main() {\n    x();\n}\n");
        assert!(validate_examples(&vec!["x".into(); 33]).is_err());
        assert!(validate_examples(&["x".repeat(65537)]).is_err());
        assert!(validate_examples(&["  \n".into()]).is_err());
    }

    #[test]
    fn staging_does_not_replace_an_existing_candidate() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let candidate = dir.join("model.candidate");
        stage_candidate(&candidate, b"first").unwrap();
        assert!(stage_candidate(&candidate, b"second").is_err());
        assert_eq!(fs::read(&candidate).unwrap(), b"first");
        fs::remove_file(candidate).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn apply_and_revert_preserve_previous_mode_and_guard_changes() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let path = location(&dir, "fixture");
        let target = Target {
            arch: "fixture".into(),
            moe: false,
            vocab: 16,
            fingerprint: "fixture".into(),
        };
        let candidate = json!({"version":2,"target":target.clone(),"rules":[[[1,2],[3]]],"profiles":[1],"caps":[5,5,5,5]});
        stage_candidate(&path.with_extension("candidate"), &serde_json::to_vec(&candidate).unwrap()).unwrap();
        apply_candidate(&path, &target, None).unwrap();
        assert_eq!(read(&path).unwrap().0, "local");
        assert!(apply_candidate(&path, &target, None).is_err());
        persist(&path, Action::Off, &[]).unwrap();
        assert!(revert_candidate(&path, &target, None).is_err());
        assert_eq!(read(&path).unwrap().0, "off");
        persist(&path, Action::Build, &serde_json::to_vec(&candidate).unwrap()).unwrap();
        revert_candidate(&path, &target, None).unwrap();
        assert_eq!(read(&path).unwrap().0, "automatic");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn prune_preserves_candidate_on_invalid_selection() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let path = location(&dir, "fixture");
        let target = Target {
            arch: "fixture".into(),
            moe: false,
            vocab: 16,
            fingerprint: "fixture".into(),
        };
        let candidate = json!({"version":2,"target":target.clone(),"rules":[[[1,2],[3]],[[4,5],[6]]],"profiles":[1,1],"caps":[5,5,5,5]});
        let bytes = serde_json::to_vec(&candidate).unwrap();
        let file = path.with_extension("candidate");
        stage_candidate(&file, &bytes).unwrap();
        assert!(prune_candidate(&path, &target, None, &[99]).is_err());
        assert_eq!(fs::read(&file).unwrap(), bytes);
        prune_candidate(&path, &target, None, &[0]).unwrap();
        assert_eq!(Pack::decode(&fs::read(file).unwrap(), &target).unwrap().rules.len(), 1);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn state_round_trip_and_reset() {
        let tmp = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let path = location(&tmp, "../../odd");
        assert!(path.starts_with(tmp.join(".raptor-drive")));
        assert_eq!(read(&path).unwrap().0, "automatic");
        persist(&path, Action::Build, b"data").unwrap();
        assert_eq!(read(&path).unwrap(), ("local", b"data".to_vec()));
        persist(&path, Action::Off, &[]).unwrap();
        assert_eq!(read(&path).unwrap().0, "off");
        persist(&path, Action::Auto, &[]).unwrap();
        assert_eq!(read(&path).unwrap().0, "automatic");
        fs::remove_dir(tmp.join(".raptor-drive")).unwrap();
        fs::remove_dir(tmp).unwrap();
    }
}
