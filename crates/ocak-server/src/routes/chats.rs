//! Server-side chat history persistence for the web UI (`.ocak-chats/` next to the models directory,
//! matching `.ocak-attachments/`). Allows accessing the same conversations across browsers/devices.
use crate::*;
use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAX_CHAT_BYTES: usize = 4 * 1024 * 1024;
const MAX_CHATS: usize = 200;
// A compact deletion marker has a 64-byte ASCII ID, a u64 revision and
// fixed JSON keys. Larger files are live chats. Avoid rereading every body.
const MAX_MARKER_BYTES: u64 = 128;

static CHATS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn chats_dir(st: &AppState) -> Option<PathBuf> {
    st.cfg.models_dirs.first().map(|d| d.join(".ocak-chats"))
}

fn valid_chat_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({ "error": { "message": msg } }))).into_response()
}

pub(crate) async fn chats_list(State(st): State<Arc<AppState>>) -> Response {
    let Some(dir) = chats_dir(&st) else {
        return Json(json!([])).into_response();
    };
    let r = tokio::task::spawn_blocking(move || -> Vec<Value> {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut items: Vec<Value> = rd
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
            .filter_map(|e| std::fs::read(e.path()).ok())
            .filter_map(|b| serde_json::from_slice::<Value>(&b).ok())
            .filter(|v| v.is_object() && v.get("id").and_then(|x| x.as_str()).is_some_and(valid_chat_id))
            .collect();
        items.sort_by(|a, b| {
            let ta = a.get("updated").and_then(|x| x.as_u64()).unwrap_or(0);
            let tb = b.get("updated").and_then(|x| x.as_u64()).unwrap_or(0);
            tb.cmp(&ta)
        });
        // Keep tombstones outside the live-chat retention limit.
        let mut live = 0;
        items.retain(|v| {
            v["deleted"] == true || {
                live += 1;
                live <= MAX_CHATS
            }
        });
        items
    })
    .await;
    match r {
        Ok(items) => Json(items).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

// Replace the complete record, including on deletion. No message content is
// kept in a tombstone. The lock serializes the revision check with the rename.
fn store_chat(dir: &Path, id: &str, mut value: Value) -> std::io::Result<u64> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(format!("{id}.json"));
    let previous: Value = match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(&bytes)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Value::Null,
        Err(e) => return Err(e),
    };
    let revision = previous["revision"].as_u64().unwrap_or(0);
    if value["deleted"] != true && (previous["deleted"] == true || value["revision"].as_u64().unwrap_or(0) != revision) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "Chat changed or was deleted",
        ));
    }
    let next = revision
        .checked_add(1)
        .ok_or_else(|| std::io::Error::other("Chat revision exhausted"))?;
    value["revision"] = next.into();
    value["id"] = id.into();
    let tmp = dir.join(format!("{}.tmp", uuid::Uuid::new_v4()));
    if let Err(e) = std::fs::write(&tmp, serde_json::to_vec(&value)?).and_then(|_| std::fs::rename(&tmp, &path)) {
        let _ = std::fs::remove_file(tmp);
        return Err(e);
    }
    Ok(next)
}

fn tombstone(dir: &Path, id: &str) -> std::io::Result<u64> {
    store_chat(dir, id, json!({"deleted":true}))
}

pub(crate) async fn chat_put(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>, body: Bytes) -> Response {
    if !valid_chat_id(&id) {
        return err(StatusCode::BAD_REQUEST, "invalid chat id");
    }
    if body.is_empty() || body.len() > MAX_CHAT_BYTES {
        return err(StatusCode::BAD_REQUEST, "chat payload empty or too large");
    }
    let Some(dir) = chats_dir(&st) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "no models directory configured");
    };
    let parsed: Value = match serde_json::from_slice::<Value>(&body) {
        Ok(v) if v.is_object() => v,
        _ => return err(StatusCode::BAD_REQUEST, "invalid JSON chat object"),
    };
    if parsed["id"] != id || parsed["deleted"] == true {
        return err(StatusCode::BAD_REQUEST, "chat id mismatch or invalid deletion");
    }
    let id_c = id.clone();
    let r = tokio::task::spawn_blocking(move || -> std::io::Result<u64> {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let revision = store_chat(&dir, &id_c, parsed)?;
        let path = dir.join(format!("{id_c}.json"));
        // Evict oldest chats past MAX_CHATS.
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut files: Vec<(std::time::SystemTime, PathBuf)> = rd
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".json"))
                .filter(|e| {
                    e.path() != path
                        && e.metadata().is_ok_and(|m| {
                            m.len() > MAX_MARKER_BYTES
                                || std::fs::read(e.path())
                                    .ok()
                                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                                    .is_some_and(|v| v["deleted"] != true)
                        })
                })
                .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
                .collect();
            if files.len() >= MAX_CHATS {
                files.sort();
                let drop_n = files.len() + 1 - MAX_CHATS;
                for (_, p) in files.into_iter().take(drop_n) {
                    if let Some(old) = p.file_stem().and_then(|s| s.to_str()).filter(|s| valid_chat_id(s)) {
                        if let Err(e) = tombstone(&dir, old) {
                            tracing::warn!("Chat retention failed: {e}");
                        }
                    }
                }
            }
        }
        Ok(revision)
    })
    .await;
    match r {
        Ok(Ok(revision)) => Json(json!({ "id": id, "revision":revision })).into_response(),
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::AlreadyExists => err(StatusCode::CONFLICT, &e.to_string()),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, &format!("could not save chat: {e}")),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(crate) async fn chat_delete(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    if !valid_chat_id(&id) {
        return err(StatusCode::BAD_REQUEST, "invalid chat id");
    }
    let Some(dir) = chats_dir(&st) else {
        return StatusCode::NO_CONTENT.into_response();
    };
    match tokio::task::spawn_blocking(move || {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        tombstone(&dir, &id)
    })
    .await
    {
        Ok(Ok(_)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, &format!("Could not delete chat: {e}")),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deletion_beats_stale_writes_and_discards_content() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let body = json!({"messages":["sensitive"]});
        assert_eq!(store_chat(&root, "one", body.clone()).unwrap(), 1);
        assert!(store_chat(&root, "one", body.clone()).is_err());
        assert_eq!(store_chat(&root, "one", json!({"revision":1})).unwrap(), 2);
        tombstone(&root, "one").unwrap();
        assert!(store_chat(&root, "one", json!({"revision":3})).is_err());
        assert!(!std::fs::read_to_string(root.join("one.json")).unwrap().contains("sensitive"));
        assert!(tombstone(&root.join("one.json"), "bad").is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn chat_id_validation_blocks_traversal() {
        assert!(valid_chat_id("m5x9a2-abc_123"));
        assert!(!valid_chat_id(""));
        assert!(!valid_chat_id("../etc/passwd"));
        assert!(!valid_chat_id("a/b"));
        assert!(!valid_chat_id("a.json"));
    }
}
