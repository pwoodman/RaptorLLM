//! Native load-time context preferences. Only the main server may change these.
use crate::{oai_error, AppState};
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use ocak_gguf::catalog::CatalogEntry;
use serde_json::json;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

const FILE: &str = ".raptorllm-contexts.json";
const RANGE: std::ops::RangeInclusive<usize> = 2048..=262144;
#[derive(Default)]
pub(crate) struct Contexts(HashMap<String, usize>);

impl Contexts {
    pub fn read(base: Option<&PathBuf>) -> Self {
        let values = base
            .and_then(|p| fs::read(p.join(FILE)).ok())
            .and_then(|data| serde_json::from_slice(&data).ok())
            .unwrap_or_default();
        Self(values)
    }

    pub fn get(&self, id: &str) -> Option<usize> {
        self.0.get(id).copied().filter(|n| RANGE.contains(n))
    }

    fn save(&mut self, base: &Path, id: &str, size: usize) -> std::io::Result<()> {
        let mut next = self.0.clone();
        if size == 0 {
            next.remove(id);
        } else {
            next.insert(id.to_owned(), size);
        }
        fs::create_dir_all(base)?;
        let tmp = base.join(format!(".context-{}.tmp", uuid::Uuid::new_v4()));
        if let Err(e) = fs::write(&tmp, serde_json::to_vec(&next)?).and_then(|_| fs::rename(&tmp, base.join(FILE))) {
            let _ = fs::remove_file(tmp);
            return Err(e);
        }
        self.0 = next;
        Ok(())
    }
}

impl AppState {
    pub(crate) fn requested_context(&self, entry: &CatalogEntry) -> usize {
        let size = self.contexts.read().unwrap().get(&entry.id).unwrap_or(self.cfg.max_ctx);
        if entry.n_ctx_train == 0 {
            size
        } else {
            size.min(entry.n_ctx_train as usize)
        }
    }
}

#[derive(serde::Deserialize)]
pub(crate) struct Update {
    model: String,
    context: usize,
    #[serde(default)]
    preview: bool,
}

pub(crate) async fn update(State(st): State<Arc<AppState>>, Json(req): Json<Update>) -> Response {
    let Some(entry) = st.catalog().iter().find(|e| e.id == req.model && !e.is_mmproj).cloned() else {
        return oai_error(StatusCode::NOT_FOUND, "Unknown model");
    };
    if st.engine_kind(&entry) != "native-vulkan" || ocak_gguf::catalog::is_speech_arch(&entry.arch) {
        return oai_error(StatusCode::BAD_REQUEST, "Context settings require a native text model");
    }
    if req.context != 0 && (!RANGE.contains(&req.context) || (entry.n_ctx_train > 0 && req.context as u64 > entry.n_ctx_train)) {
        return oai_error(
            StatusCode::BAD_REQUEST,
            "Choose 2048–262144 tokens within the model's training context, or 0 for the server default",
        );
    }
    if req.preview {
        let size = if req.context == 0 { st.cfg.max_ctx } else { req.context };
        return match tokio::task::spawn_blocking(move || {
            let file = ocak_gguf::GgufFile::open(&entry.path).map_err(|e| e.to_string())?;
            ocak_engine::fit::assess(&file, st.cfg.backend, size, st.free_mem_for_load()).map_err(|e| e.to_string())
        })
        .await
        {
            Ok(Ok(report)) => Json(report).into_response(),
            _ => oai_error(StatusCode::BAD_REQUEST, "Memory estimate unavailable for this model"),
        };
    }
    let Some(base) = st.cfg.models_dirs.first() else {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, "Missing base models folder");
    };
    let _guard = st.load_lock.lock().await;
    if !st.current_entry(&entry) {
        return oai_error(StatusCode::CONFLICT, "Model changed. Refresh and retry");
    }
    let old = st.requested_context(&entry);
    if let Err(e) = st.contexts.write().unwrap().save(base, &entry.id, req.context) {
        return oai_error(StatusCode::INTERNAL_SERVER_ERROR, format!("Cannot save context settings: {e}"));
    }
    let context = st.requested_context(&entry);
    let unload = context != old && st.active_meta.read().unwrap().as_ref().is_some_and(|a| a.0 == entry.id);
    if unload {
        st.sleep_model_locked(&entry.id).await;
    }
    Json(json!({"context":context, "unloaded":unload})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn per_model_persistence_and_reset() {
        let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        let mut prefs = Contexts::default();
        prefs.save(&root, "one", 4096).unwrap();
        prefs.save(&root, "two", 8192).unwrap();
        assert_eq!(Contexts::read(Some(&root)).get("one"), Some(4096));
        prefs.save(&root, "one", 0).unwrap();
        let loaded = Contexts::read(Some(&root));
        assert_eq!(loaded.get("one"), None);
        assert_eq!(loaded.get("two"), Some(8192));
        fs::remove_file(root.join(FILE)).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
