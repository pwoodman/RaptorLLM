//! Local-only Raptor Drive management. No user-provided paths, repositories or URLs.
use crate::{oai_error, AppState};
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use ocak_engine::{
    raptor::{self, Pack, Target, ASSETS},
    NativeEngine,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

const RELEASE: &str = include_str!("../../../drive/version.txt");

#[derive(Deserialize, PartialEq, Eq, Copy, Clone)]
#[serde(rename_all = "lowercase")]
enum Action {
    Inspect,
    Build,
    Download,
    Off,
    Auto,
}

#[derive(Deserialize)]
pub(crate) struct Request {
    model: String,
    action: Action,
    #[serde(default)]
    examples: String,
}

fn location(base: &Path, id: &str) -> PathBuf {
    base.join(".raptor-drive").join(format!("{:x}.pack", Sha256::digest(id.as_bytes())))
}

fn read(path: &Path) -> Result<(&'static str, Vec<u8>), String> {
    let f = match fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(("automatic", vec![])),
        Err(e) => return Err(e.to_string()),
    };
    let mut data = Vec::new();
    f.take(raptor::MAX_BYTES as u64 + 2)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    let source = match data.first() {
        Some(b'L') => "local",
        Some(b'G') => "github",
        Some(b'0') if data.len() == 1 => "off",
        _ => return Err("Unrecognized saved drafter".into()),
    };
    data.remove(0);
    Ok((source, data))
}

pub(crate) fn apply(engine: &mut NativeEngine, base: &Path, id: &str) -> Result<(), String> {
    let (source, data) = read(&location(base, id))?;
    match source {
        "automatic" => Ok(()),
        "off" => engine.configure_raptor(None, source),
        _ => engine.configure_raptor(Some(&data), source),
    }
}

fn persist(path: &Path, action: Action, bytes: &[u8]) -> Result<(), String> {
    if action == Action::Auto {
        return match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.to_string()),
        };
    }
    let mut data = vec![match action {
        Action::Build => b'L',
        Action::Download => b'G',
        Action::Off => b'0',
        _ => return Err("Invalid operation".into()),
    }];
    data.extend_from_slice(bytes);
    fs::create_dir_all(path.parent().unwrap()).map_err(|e| e.to_string())?;
    let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    if let Err(e) = fs::write(&tmp, data).and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(tmp);
        return Err(e.to_string());
    }
    Ok(())
}

fn download(name: &str, expected: &[u8]) -> Result<Vec<u8>, String> {
    let url = format!("https://github.com/pwoodman/RaptorLLM/releases/download/v{}/{name}", RELEASE.trim());
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(45)))
        .user_agent("RaptorLLM-Drive")
        .https_only(true)
        .build()
        .new_agent();
    let mut bytes = Vec::new();
    agent
        .get(&url)
        .call()
        .map_err(|e| format!("GitHub download failed ({e}). Build locally instead."))?
        .into_body()
        .into_reader()
        .take(expected.len() as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes != expected {
        return Err("GitHub file differs from the verified release pack".into());
    }
    Ok(bytes)
}

struct Prepared {
    target: Target,
    name: Option<&'static str>,
    data: Vec<u8>,
}

fn prepare(file: &Path, action: Action, examples: &str) -> Result<Prepared, String> {
    let g = ocak_gguf::GgufFile::open(file).map_err(|e| e.to_string())?;
    let cfg = ocak_engine::ModelConfig::from_gguf(&g).map_err(|e| e.to_string())?;
    if cfg.canvas.is_some() || (cfg.is_hybrid && cfg.arch != "qwen4exp") {
        return Err("This architecture does not support Raptor Drive verification yet".into());
    }
    let tok = ocak_tok::Tokenizer::from_gguf(&g).map_err(|e| e.to_string())?;
    let target = Target::identify(&g, &tok);
    let asset = ASSETS.iter().find(|(_, bytes)| Pack::decode(bytes, &target).is_ok());
    let data = match action {
        Action::Build => serde_json::to_vec(&Pack::train(target.clone(), &tok, examples)?).map_err(|e| e.to_string())?,
        Action::Download => {
            let (name, expected) = asset.ok_or("No GitHub pack matches this tokenizer. Choose Build locally.")?;
            download(name, expected)?
        }
        _ => vec![],
    };
    if matches!(action, Action::Build | Action::Download) {
        Pack::decode(&data, &target)?;
    }
    Ok(Prepared {
        target,
        name: asset.map(|a| a.0),
        data,
    })
}

pub(crate) async fn manage(State(st): State<Arc<AppState>>, Json(req): Json<Request>) -> Response {
    if !raptor::available() || st.cfg.backend != ocak_engine::BackendKind::Vulkan || st.cfg.allow_remote_host {
        return oai_error(StatusCode::BAD_REQUEST, "Raptor Drive requires local Windows Vulkan administration");
    }
    // A preference write must never resolve a partial or empty name to another model.
    let Some(entry) = st
        .catalog()
        .iter()
        .find(|entry| entry.id == req.model && !req.model.trim().is_empty())
        .cloned()
        .filter(|e| !e.is_mmproj && !ocak_gguf::catalog::is_speech_arch(&e.arch) && st.engine_kind(e) == "native-vulkan")
    else {
        return oai_error(StatusCode::NOT_FOUND, "Choose a downloaded native text model");
    };
    let Some(base) = st.cfg.models_dirs.first() else {
        return oai_error(StatusCode::BAD_REQUEST, "Missing base models folder");
    };
    let path = location(base, &entry.id);
    let action = req.action;
    let file = entry.path.clone();
    let _job = st.drive_lock.lock().await;
    let job = tokio::task::spawn_blocking(move || prepare(&file, action, &req.examples)).await;
    let prepared = match job {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return oai_error(StatusCode::BAD_REQUEST, e),
        Err(_) => return oai_error(StatusCode::INTERNAL_SERVER_ERROR, "Drafter worker stopped"),
    };
    let _load = st.load_lock.lock().await;
    let mut unloaded = false;
    if action != Action::Inspect {
        if let Err(e) = persist(&path, action, &prepared.data) {
            return oai_error(StatusCode::INTERNAL_SERVER_ERROR, e);
        }
        unloaded = st.active_meta.read().unwrap().as_ref().is_some_and(|m| m.0 == entry.id);
        if unloaded {
            st.sleep_model_locked(&entry.id).await;
        }
    }
    let (mut source, data) = read(&path).unwrap_or(("invalid", vec![]));
    let rules = if matches!(source, "local" | "github") {
        match Pack::decode(&data, &prepared.target) {
            Ok(p) => Some(p.rules.len()),
            Err(_) => {
                source = "invalid";
                None
            }
        }
    } else {
        None
    };
    Json(json!({"model":entry.id,"family":prepared.target.family(),"source":source,
        "github":prepared.name,"rules":rules,"unloaded":unloaded,"version":RELEASE.trim()}))
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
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
    #[test]
    fn release_packs_are_valid_and_distinct() {
        let mut families = Vec::new();
        for (_, bytes) in ASSETS {
            let pack: Pack = serde_json::from_slice(bytes).unwrap();
            assert!(Pack::decode(bytes, &pack.target).unwrap().rules.len() > 1000);
            families.push(pack.target.moe);
        }
        assert_eq!(families, [true, false]);
    }
}
