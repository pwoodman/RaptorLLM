//! Multi-protocol HTTP/SSE server: OpenAI, Anthropic `/v1/messages`, Embeddings, Audio/ASR,
//! Prometheus `/metrics`, Admin SSE, embedded `/ui`, and RX 6700 XT WarmSleep watchdog.
pub mod batch;
mod contexts;
mod documents;
mod drive;
mod folders;
mod hf;
pub use folders::model_destination;
pub mod oneshot;
#[cfg(windows)]
mod radeon;
pub mod reasoning;
mod routes;
mod security;
mod sharing;
mod starter;
mod state;
mod telemetry;
pub use telemetry::{history_directory, CliTrace};
#[cfg(test)]
mod tests;
pub mod tools;
mod vision;

use axum::middleware::{self};
use axum::routing::{get, post};
use axum::Router;
use ocak_engine::BackendKind;
use std::path::PathBuf;
use std::sync::Arc;
use tower_http::limit::RequestBodyLimitLayer;

pub(crate) use routes::*;
pub(crate) use security::*;
pub use state::*;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub models_dirs: Vec<PathBuf>,
    /// Shared local inference history. Set to None for an isolated, in-memory server.
    pub history_dir: Option<PathBuf>,
    pub presets_path: PathBuf,
    /// A positive startup override, or 0 to use the saved timeout, preset, or 15-minute default.
    pub sleep_idle_seconds: u64,
    pub backend: BackendKind,
    pub max_ctx: usize,
    /// Explicit KV page count; when None the server uses `2 * max_ctx / 16` pages.
    pub kv_pages: Option<usize>,
    pub api_key: Option<String>,
    pub additional_api_keys: Vec<String>,
    pub allow_remote_host: bool,
    /// Serve vision models (Qwen3-VL, Qwen4, Gemma 3, Gemma 4: a decoder with a vision `mmproj` next to it) with the
    /// native engine, with image input. Off (`OCAK_NATIVE_VISION=0`): they stay on the llama-server bridge.
    pub native_vision: bool,
    /// Upper bound on the decoder tokens one image may take (larger images are scaled down).
    pub vision_max_tokens: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let models_dir = std::env::var("OCAK_MODELS_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var("HOME")
                    .map(|h| PathBuf::from(h).join("models"))
                    .unwrap_or_else(|_| PathBuf::from("./models"))
            });
        let presets_path = models_dir.join("models-preset.ini");
        Self {
            models_dirs: vec![models_dir],
            history_dir: if cfg!(test) { None } else { history_directory() },
            presets_path,
            sleep_idle_seconds: ocak_sysfs::governor::DEFAULT_SLEEP_IDLE_SECONDS,
            backend: BackendKind::Vulkan,
            max_ctx: 16384,
            kv_pages: std::env::var("OCAK_KV_PAGES")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0),
            api_key: std::env::var("OCAK_API_KEY").ok().filter(|s| !s.is_empty()),
            additional_api_keys: Vec::new(),
            allow_remote_host: std::env::var("OCAK_ALLOW_REMOTE_HOST").ok().as_deref() == Some("1"),
            native_vision: !matches!(std::env::var("OCAK_NATIVE_VISION").ok().as_deref(), Some("0" | "false")),
            vision_max_tokens: std::env::var("OCAK_VISION_MAX_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| v >= 8)
                .unwrap_or(512),
        }
    }
}

/// Largest accepted request body (audio uploads, long agent prompts).
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

// Only these routes are available on the separate guest listener.
fn inference_routes(state: &Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route_layer(middleware::from_fn_with_state(state.clone(), telemetry::capture))
}

pub fn build_router(state: Arc<AppState>) -> Router {
    if state.cfg.allow_remote_host && state.cfg.api_key.is_none() && state.cfg.additional_api_keys.is_empty() {
        tracing::warn!("Remote administration is open. We strongly recommend an API key. Use --share-port for guest access.");
    }
    inference_routes(&state)
        .route("/", get(raptor_page))
        .route("/ui", get(ui_page))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/ocak/sharing", get(sharing::status).post(sharing::update))
        .route("/v1/ocak/traces", get(telemetry::list))
        .route("/v1/ocak/deep-dive", get(telemetry::profile))
        .route("/v1/ocak/status", get(ocak_status))
        .route("/v1/ocak/events", get(ocak_events))
        .route("/v1/ocak/context", post(contexts::update))
        .route("/v1/ocak/drive", post(drive::manage))
        .route("/v1/ocak/chat/estimate", post(estimate_chat))
        .route("/v1/ocak/settings", post(ocak_settings))
        .route("/v1/ocak/chats", get(chats_list))
        .route("/v1/ocak/chats/{id}", axum::routing::put(chat_put).delete(chat_delete))
        .route("/v1/ocak/models/{id}/load", post(ocak_load))
        .route("/v1/ocak/models/{id}/sleep", post(ocak_sleep))
        .route("/v1/ocak/models/{id}", axum::routing::delete(ocak_delete))
        .route("/v1/ocak/documents/estimate", post(ocak_doc_estimate))
        .route("/v1/ocak/attachments", axum::routing::put(attachment_put))
        .route("/v1/ocak/attachments/{id}", get(attachment_get).delete(attachment_delete))
        .route("/v1/ocak/starter", get(starter_picks))
        .route("/v1/ocak/folders", post(set_model_folder))
        .route("/v1/ocak/folders/library", post(update_library).get(library_issues))
        .route("/v1/ocak/folders/browse", post(browse_model_folder))
        .route("/v1/ocak/hf/search", get(hf_search))
        .route("/v1/ocak/hf/files", get(hf_files))
        .route("/v1/ocak/hf/fit", get(hf_fit))
        .route("/v1/ocak/hf/download", post(hf_download))
        .route("/v1/ocak/hf/downloads", get(hf_downloads))
        .route("/v1/ocak/hf/downloads/clear", post(hf_clear))
        .route("/v1/ocak/hf/downloads/{id}/cancel", post(hf_cancel))
        .route("/v1/ocak/hf/downloads/{id}/resume", post(hf_resume))
        .layer(middleware::from_fn_with_state(state.clone(), security_middleware))
        // axum's extractors (Json, Bytes) apply their own 2 MB default unless told otherwise,
        // which made long audio uploads and very large prompts fail with 413 despite the 64 MB
        // transport limit below.
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
        .with_state(state)
}
