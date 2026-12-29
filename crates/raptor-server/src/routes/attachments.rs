//! Chat attachments kept on the server for the web UI: the browser's storage is a few MB, a PDF or a recording is more.
//! Content-addressed (`PUT` returns the SHA-256 of the body, which is the id), stored as plain files next to the
//! models. The server never interprets them; the page stores a data URL.
use crate::*;
use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Maximum size of the store. Existing attachments are never evicted automatically.
const STORE_CAP_BYTES: u64 = 4 << 30;

/// Serializes capacity checks and stores.
static STORE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn store_dir(st: &AppState) -> Option<PathBuf> {
    st.cfg
        .models_dirs
        .first()
        .map(|d| crate::legacy::profile_path(d, ".raptor-attachments"))
}

fn valid_id(id: &str) -> bool {
    id.len() == 64 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn check_capacity(dir: &Path, cap: u64, incoming: u64) -> std::io::Result<()> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        if metadata.is_file() {
            total = total.saturating_add(metadata.len());
        }
    }
    if total.saturating_add(incoming) > cap {
        return Err(std::io::Error::other("attachment storage is full; existing files were preserved"));
    }
    Ok(())
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({ "error": { "message": msg } }))).into_response()
}

pub(crate) async fn attachment_put(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Some(dir) = store_dir(&st) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "no models directory configured");
    };
    if body.is_empty() {
        return err(StatusCode::BAD_REQUEST, "empty attachment");
    }
    let r = tokio::task::spawn_blocking(move || -> std::io::Result<(String, usize)> {
        let id = format!("{:x}", Sha256::digest(&body));
        let _store = STORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(&id);
        if !path.is_file() {
            use std::io::Write;
            check_capacity(&dir, STORE_CAP_BYTES, body.len() as u64)?;
            let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
            tmp.write_all(&body)?;
            tmp.as_file().sync_all()?;
            tmp.persist_noclobber(&path).map_err(|e| e.error)?;
        }
        Ok((id, body.len()))
    })
    .await;
    match r {
        Ok(Ok((id, size))) => Json(json!({ "id": id, "size": size })).into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, &format!("could not store the attachment: {e}")),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(crate) async fn attachment_get(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let (true, Some(dir)) = (valid_id(&id), store_dir(&st)) else {
        return err(StatusCode::NOT_FOUND, "no such attachment");
    };
    let path = dir.join(&id);
    let r = tokio::task::spawn_blocking(move || {
        let data = std::fs::read(&path).ok()?;
        if let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
        Some(data)
    })
    .await;
    match r {
        Ok(Some(data)) => (
            [
                (header::CONTENT_TYPE, "application/octet-stream"),
                (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            ],
            data,
        )
            .into_response(),
        _ => err(StatusCode::NOT_FOUND, "no such attachment"),
    }
}

pub(crate) async fn attachment_delete(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    let (true, Some(dir)) = (valid_id(&id), store_dir(&st)) else {
        return err(StatusCode::NOT_FOUND, "no such attachment");
    };
    // Gone already is fine: the page deletes what its removed chats referenced.
    let path = dir.join(&id);
    let _ = tokio::task::spawn_blocking(move || std::fs::remove_file(path)).await;
    Json(json!({ "deleted": id })).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_capacity_preserves_existing_files() {
        assert!(valid_id(&"ab12".repeat(16)));
        for bad in ["", "../x", &"AB12".repeat(16), &"ab12".repeat(17), &format!("{}/", "a".repeat(63))] {
            assert!(!valid_id(bad), "{bad}");
        }
        let dir = tempfile::tempdir().unwrap();
        let ids: Vec<String> = (0..4).map(|i| format!("{i}").repeat(64)).collect();
        for id in &ids {
            let p = dir.path().join(id);
            std::fs::write(&p, vec![0u8; 10]).unwrap();
        }
        std::fs::write(dir.path().join("left.tmp"), b"x").unwrap();
        assert!(check_capacity(dir.path(), 45, 4).is_ok());
        assert!(check_capacity(dir.path(), 45, 5).is_err());
        assert!(ids.iter().all(|id| dir.path().join(id).exists()));
        assert!(dir.path().join("left.tmp").exists());
    }
}
