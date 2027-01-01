//! Chat history shared by the native desktop and API.
use crate::*;
use axum::body::Bytes;
use axum::extract::{Path as AxPath, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAX_CHAT_BYTES: usize = 4 * 1024 * 1024;
const PAGE_CHATS: usize = 200;
// A compact deletion marker has a 64-byte ASCII ID, a u64 revision and
// fixed JSON keys. Larger files are live chats. Avoid rereading every body.
#[cfg(not(feature = "blood"))]
const MAX_MARKER_BYTES: u64 = 128;

static CHATS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn chats_dir(st: &AppState) -> Option<PathBuf> {
    st.cfg.models_dirs.first().map(|root| root.join(".raptor-chats"))
}

#[cfg(feature = "blood")]
#[repr(C)]
#[derive(Default, Copy, Clone)]
struct ChatFile {
    high: u64,
    low: u64,
    start: usize,
    end: usize,
    index: usize,
    size: u64,
    eligible: bool,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_chat_id(id: *const u8, len: usize) -> bool;
    fn raptor_history_index(files: *mut ChatFile, n: usize, ids: *const u8, len: usize, cursor: &ChatFile);
    fn raptor_history_read(file: &ChatFile, live: usize, limit: usize) -> u32;
}

fn valid_chat_id(id: &str) -> bool {
    #[cfg(feature = "blood")]
    {
        raptor_blood::checked(unsafe { raptor_chat_id(id.as_ptr(), id.len()) })
    }
    #[cfg(not(feature = "blood"))]
    {
        !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    }
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({ "error": { "message": msg } }))).into_response()
}

#[derive(Default, serde::Deserialize)]
pub(crate) struct ChatPage {
    before: Option<String>,
    limit: Option<usize>,
}

fn parse_cursor(value: &str) -> Option<(u128, String)> {
    let (time, id) = value.split_once('-')?;
    if !valid_chat_id(id) {
        return None;
    }
    Some((time.parse().ok()?, id.to_owned()))
}

fn list_page(dir: &Path, before: Option<(u128, String)>, limit: usize) -> Vec<Value> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let paths: Vec<_> = rd
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            if !entry.file_name().to_string_lossy().ends_with(".json") {
                return None;
            }
            let meta = entry.metadata().ok()?;
            let path = entry.path();
            let id = path.file_stem()?.to_str()?.to_owned();
            if !valid_chat_id(&id) {
                return None;
            }
            let modified = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
            Some((modified, id, meta.len(), path))
        })
        .collect();
    #[cfg(feature = "blood")]
    let order = {
        let mut ids = Vec::new();
        let mut record = |time: u128, id: &str, index, size| {
            let start = ids.len();
            ids.extend_from_slice(id.as_bytes());
            ChatFile {
                high: (time >> 64) as u64,
                low: time as u64,
                start,
                end: ids.len(),
                index,
                size,
                eligible: false,
            }
        };
        let cursor = before.as_ref().map(|(time, id)| record(*time, id, 0, 0)).unwrap_or_default();
        let mut rows: Vec<_> = paths
            .iter()
            .enumerate()
            .map(|(i, (time, id, len, _))| record(*time, id, i, *len))
            .collect();
        unsafe { raptor_history_index(rows.as_mut_ptr(), rows.len(), ids.as_ptr(), ids.len(), &cursor) };
        raptor_blood::checked(());
        rows
    };
    #[cfg(not(feature = "blood"))]
    let order = {
        let mut rows: Vec<_> = (0..paths.len()).collect();
        rows.sort_by(|&a, &b| paths[b].0.cmp(&paths[a].0).then_with(|| paths[a].1.cmp(&paths[b].1)));
        rows
    };
    let mut live = 0usize;
    let mut items = Vec::new();
    for row in order {
        #[cfg(feature = "blood")]
        let (index, include) = {
            let read = raptor_blood::checked(unsafe { raptor_history_read(&row, live, limit) });
            if read == 0 {
                continue;
            }
            (row.index, read == 2)
        };
        #[cfg(not(feature = "blood"))]
        let (index, include) = {
            let (modified, id, len, _) = &paths[row];
            let include = live < limit
                && before
                    .as_ref()
                    .is_none_or(|(time, cursor_id)| modified < time || (modified == time && id > cursor_id));
            if *len > MAX_MARKER_BYTES && !include {
                continue;
            }
            (row, include)
        };
        let (modified, id, _, path) = &paths[index];
        let Some(mut value) = std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else {
            continue;
        };
        if !value.is_object() || value["id"] != id.as_str() {
            continue;
        }
        if value["deleted"] == true {
            items.push(value);
        } else if include {
            value["_history_cursor"] = json!(format!("{modified}-{id}"));
            items.push(value);
            live += 1;
        }
    }
    items
}

pub(crate) async fn chats_list(State(st): State<Arc<AppState>>, Query(page): Query<ChatPage>) -> Response {
    let before = match page.before {
        Some(cursor) => match parse_cursor(&cursor) {
            Some(cursor) => Some(cursor),
            None => return err(StatusCode::BAD_REQUEST, "invalid chat history cursor"),
        },
        None => None,
    };
    let Some(dir) = chats_dir(&st) else {
        return Json(json!([])).into_response();
    };
    let r = tokio::task::spawn_blocking(move || -> Vec<Value> {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        list_page(&dir, before, page.limit.unwrap_or(PAGE_CHATS).clamp(1, PAGE_CHATS))
    })
    .await;
    match r {
        Ok(items) => Json(items).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

pub(crate) async fn chat_get(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    if !valid_chat_id(&id) {
        return err(StatusCode::BAD_REQUEST, "invalid chat id");
    }
    let Some(dir) = chats_dir(&st) else {
        return err(StatusCode::SERVICE_UNAVAILABLE, "no models directory configured");
    };
    let r = tokio::task::spawn_blocking(move || -> std::io::Result<Value> {
        let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        match std::fs::read(dir.join(format!("{id}.json"))) {
            Ok(bytes) => {
                let value: Value = serde_json::from_slice(&bytes)?;
                if value["id"] != id {
                    return Err(std::io::Error::other("chat id does not match its file"));
                }
                Ok(value)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Null),
            Err(e) => Err(e),
        }
    })
    .await;
    match r {
        Ok(Ok(value)) => Json(value).into_response(),
        Ok(Err(e)) => err(StatusCode::INTERNAL_SERVER_ERROR, &format!("could not read chat: {e}")),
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
    #[cfg(not(feature = "blood"))]
    {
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
    #[cfg(feature = "blood")]
    {
        struct Transaction<'a> {
            id: &'a str,
            path: PathBuf,
            tmp: PathBuf,
            body: &'a mut Value,
            error: Option<std::io::Error>,
        }
        // Called in order under CHATS_LOCK. Never unwind across the library boundary.
        unsafe extern "C" fn file_op(raw: *mut Transaction<'_>, op: u32, next: u64) -> bool {
            let tx = unsafe { &mut *raw };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> std::io::Result<()> {
                match op {
                    1 => {
                        tx.body["revision"] = next.into();
                        tx.body["id"] = tx.id.into();
                        std::fs::write(&tx.tmp, serde_json::to_vec(tx.body)?)
                    }
                    2 => std::fs::rename(&tx.tmp, &tx.path),
                    3 => std::fs::remove_file(&tx.tmp),
                    _ => Err(std::io::Error::other("Unknown history operation")),
                }
            }))
            .unwrap_or_else(|_| Err(std::io::Error::other("History operation panicked")));
            if let Err(e) = result {
                tx.error.get_or_insert(e);
                return false;
            }
            true
        }
        unsafe extern "C" {
            fn raptor_chat_commit(fp: usize, ctx: *mut (), revision: u64, expected: u64, flags: u32) -> u32;
        }
        let expected = value["revision"].as_u64().unwrap_or(0);
        let deleting = value["deleted"] == true;
        let mut tx = Transaction {
            id,
            path,
            tmp: dir.join(format!("{}.tmp", uuid::Uuid::new_v4())),
            body: &mut value,
            error: None,
        };
        match raptor_blood::checked(unsafe {
            raptor_chat_commit(
                file_op as *const () as usize,
                std::ptr::from_mut(&mut tx).cast(),
                revision,
                expected,
                u32::from(previous["deleted"] == true) | (u32::from(deleting) << 1),
            )
        }) {
            0 => Ok(revision + 1),
            1 => Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "Chat changed or was deleted",
            )),
            2 => Err(std::io::Error::other("Chat revision exhausted")),
            _ => Err(tx.error.unwrap_or_else(|| std::io::Error::other("History transaction failed"))),
        }
    }
}

fn tombstone(dir: &Path, id: &str) -> std::io::Result<u64> {
    store_chat(dir, id, json!({"deleted":true}))
}

fn save_chat(dir: &Path, id: &str, value: Value) -> std::io::Result<u64> {
    let _g = CHATS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    store_chat(dir, id, value)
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
    let r = tokio::task::spawn_blocking(move || save_chat(&dir, &id_c, parsed)).await;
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
    fn saving_more_than_one_page_preserves_and_lists_all_live_chats() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..201 {
            let id = format!("chat-{i:03}");
            save_chat(dir.path(), &id, json!({"messages":[{"role":"user","content":"preserve"}]})).unwrap();
        }
        let first = list_page(dir.path(), None, 200);
        let cursor = parse_cursor(first.last().unwrap()["_history_cursor"].as_str().unwrap()).unwrap();
        let second = list_page(dir.path(), Some(cursor), 200);
        assert_eq!(first.len(), 200);
        assert_eq!(second.len(), 1);
        let ids: std::collections::HashSet<_> = first.iter().chain(&second).map(|v| v["id"].as_str().unwrap()).collect();
        assert_eq!(ids.len(), 201);
        for i in 0..201 {
            let text = std::fs::read_to_string(dir.path().join(format!("chat-{i:03}.json"))).unwrap();
            assert!(text.contains("preserve"));
        }
    }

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
