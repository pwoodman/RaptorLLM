//! One record per inference request. No request bodies, text, paths or error messages.
mod journal;
use crate::AppState;
use axum::{
    extract::{Request, State},
    middleware::Next,
    response::Response,
    Json,
};
pub use journal::directory as history_directory;
use raptor_engine::{FinishReason, GenRequest, GenResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    io,
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex, MutexGuard},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

const LIMIT: usize = 25_000;
fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Row {
    id: String,
    session: String,
    timestamp: u64,
    source: String,
    endpoint: String,
    model: String,
    quant: String,
    status: String,
    http_status: Option<u16>,
    prompt_tokens: Option<usize>,
    gen_tokens: Option<usize>,
    context_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    prompt_speed: Option<f64>,
    gen_speed: Option<f64>,
    ttft_ms: Option<f64>,
    load_id: Option<u64>,
    ready_ms: Option<f64>,
    prompt_ms: Option<f64>,
    decode_ms: Option<f64>,
    drafting: Option<Box<raptor_engine::engine::profile::DraftProfile>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    generated_token_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    numbered_lookup_verifications: Option<usize>,
    choices: Option<usize>,
    page_faults: Option<u64>,
    duration_ms: f64,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    max_tokens: Option<usize>,
    num_ctx: Option<usize>,
    reasoning_effort: Option<String>,
    reasoning_max_tokens: Option<usize>,
    seed: Option<String>,
    stop_reason: Option<String>,
    stream: bool,
    #[serde(default)]
    queue_wait_ms: Option<f64>,
    #[serde(default)]
    active_slots: Option<usize>,
    #[serde(default)]
    gpu_busy_avg: Option<f64>,
    #[serde(default)]
    vram_used_start: Option<u64>,
    #[serde(default)]
    vram_used_end: Option<u64>,
    #[serde(default)]
    kv_pages: Option<usize>,
    #[serde(default)]
    kv_capacity: Option<usize>,
    #[serde(default)]
    expert_cache_hits: Option<u64>,
    #[serde(default)]
    expert_cache_misses: Option<u64>,
    #[serde(default)]
    expert_cache_fill_bytes: Option<u64>,
    #[serde(default)]
    pager_hits: Option<u64>,
    #[serde(default)]
    pager_misses: Option<u64>,
    #[serde(default)]
    pager_evictions: Option<u64>,
    #[serde(default)]
    load_ms: Option<f64>,
    #[serde(default)]
    model_sha256: Option<Vec<String>>,
    #[serde(default)]
    placement: Option<TracePlacement>,
    #[serde(default)]
    backend: Option<String>,
    #[serde(default)]
    kv_format: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct TracePlacement {
    weights: u64,
    kv: u64,
    scratch: Option<u64>,
    gpu_layers: usize,
    total_layers: usize,
    estimated: bool,
}

/// Wire values are stable; old journal strings remain readable as-is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StopReason {
    Stop,
    Length,
    Cancelled,
    Timeout,
    ToolUse,
    Error,
    Other,
}

impl StopReason {
    fn from_wire(value: &str) -> Self {
        match value {
            "stop" | "end_turn" | "stop_sequence" => Self::Stop,
            "length" | "max_tokens" => Self::Length,
            "cancelled" => Self::Cancelled,
            "timeout" => Self::Timeout,
            "tool_use" | "tool_calls" | "function_call" => Self::ToolUse,
            "error" => Self::Error,
            _ => Self::Other,
        }
    }

    fn as_wire(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
            Self::Timeout => "timeout",
            Self::ToolUse => "tool_use",
            Self::Error => "error",
            Self::Other => "other",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    session: String,
    revision: u64,
    last_speed: Option<f64>,
    persistent: bool,
    history: HistoryTotals,
}

/// Totals cover retained records, not requests outside the journal's scope.
#[derive(Clone, Debug, Default, Serialize)]
struct HistoryTotals {
    attempts: u64,
    success: u64,
    prompt_tokens: u64,
    prompt_records: u64,
    generated_tokens: u64,
    generated_records: u64,
    cache_prompt_tokens: u64,
    cached_tokens: u64,
    cache_records: u64,
    ui_chat: u64,
    cli: u64,
    local_api: u64,
    other: u64,
    ttft_buckets: [u64; 6],
}

impl HistoryTotals {
    fn update(&mut self, row: &Row, add: bool) {
        fn apply(field: &mut u64, amount: u64, add: bool) {
            *field = if add {
                field.saturating_add(amount)
            } else {
                field.saturating_sub(amount)
            };
        }
        apply(&mut self.attempts, 1, add);
        if row.status == "success" {
            apply(&mut self.success, 1, add);
        }
        if let Some(ms) = row.ttft_ms.filter(|n| n.is_finite() && *n >= 0.) {
            let bucket = [100., 500., 1000., 5000., 10000.].iter().position(|edge| ms < *edge).unwrap_or(5);
            apply(&mut self.ttft_buckets[bucket], 1, add);
        }
        if let Some(n) = row.prompt_tokens {
            apply(&mut self.prompt_tokens, n as u64, add);
            apply(&mut self.prompt_records, 1, add);
        }
        if let Some(n) = row.gen_tokens {
            apply(&mut self.generated_tokens, n as u64, add);
            apply(&mut self.generated_records, 1, add);
        }
        if let (Some(prompt), Some(cached)) = (row.prompt_tokens, row.cached_tokens) {
            if cached <= prompt {
                apply(&mut self.cache_prompt_tokens, prompt as u64, add);
                apply(&mut self.cached_tokens, cached as u64, add);
                apply(&mut self.cache_records, 1, add);
            }
        }
        let source = match row.source.as_str() {
            "UI Chat" => &mut self.ui_chat,
            "CLI" => &mut self.cli,
            "Local API" => &mut self.local_api,
            _ => &mut self.other,
        };
        apply(source, 1, add);
    }
}

#[derive(Default)]
struct Log {
    rows: VecDeque<Arc<Row>>,
    pending: VecDeque<Arc<Row>>,
    storage_error: bool,
    revision: u64,
    totals: HistoryTotals,
}
impl Log {
    fn push(&mut self, row: Arc<Row>) {
        if self.rows.len() == LIMIT {
            if let Some(old) = self.rows.pop_front() {
                self.totals.update(&old, false);
            }
        }
        self.totals.update(&row, true);
        self.rows.push_back(row);
        self.revision += 1;
    }
}

pub(crate) struct History {
    session: String,
    log: Arc<Mutex<Log>>,
    writer: Option<mpsc::SyncSender<WriteRequest>>,
}

enum WriteRequest {
    Changed,
    Flush(mpsc::Sender<io::Result<()>>),
}

impl History {
    pub fn open(dir: Option<PathBuf>, legacy: &[PathBuf]) -> Arc<Self> {
        let log = Arc::new(Mutex::new(Log::default()));
        let writer = dir.and_then(|dir| {
            let mut journal = journal::Journal::new(dir);
            if let Err(err) = journal.sync(&log, legacy) {
                log.lock().unwrap().storage_error = true;
                tracing::warn!(%err, "could not restore inference history");
            }
            // Coalesce notifications, never individual rows, when disk falls behind.
            let (tx, rx) = mpsc::sync_channel(1);
            let log = log.clone();
            std::thread::Builder::new()
                .name("trace-writer".into())
                .spawn(move || {
                    for request in rx {
                        let result = journal.sync(&log, &[]);
                        log.lock().unwrap().storage_error = result.is_err();
                        if let Err(err) = &result {
                            tracing::warn!(%err, "could not synchronize inference history");
                        }
                        if let WriteRequest::Flush(done) = request {
                            let _ = done.send(result);
                        }
                    }
                })
                .map_err(|err| tracing::warn!(%err, "could not start trace writer"))
                .ok()
                .map(|_| tx)
        });
        Arc::new(Self {
            session: Uuid::new_v4().to_string(),
            log,
            writer,
        })
    }

    fn refresh(&self) {
        if let Some(tx) = &self.writer {
            if let Err(mpsc::TrySendError::Disconnected(_)) = tx.try_send(WriteRequest::Changed) {
                tracing::warn!("trace writer unavailable");
            }
        }
    }

    pub fn flush(&self) -> io::Result<()> {
        if let Some(writer) = &self.writer {
            let (done, wait) = mpsc::channel();
            writer
                .send(WriteRequest::Flush(done))
                .map_err(|_| io::Error::other("trace writer stopped"))?;
            return wait.recv().map_err(io::Error::other)?;
        }
        Ok(())
    }

    pub fn summary(&self, active: Option<&str>) -> Summary {
        // Check for CLI and other server writes off the status request's hot path.
        self.refresh();
        let log = self.log.lock().unwrap();
        let last_speed = active.and_then(|id| {
            log.rows
                .iter()
                .rev()
                .find(|r| r.model == id && r.status == "success" && r.gen_speed.is_some())
                .and_then(|r| r.gen_speed)
        });
        Summary {
            session: self.session.clone(),
            revision: log.revision,
            last_speed,
            persistent: self.writer.is_some() && !log.storage_error,
            history: log.totals.clone(),
        }
    }
}

pub(crate) async fn profile(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let snapshot = st.active_profile(|s| (s.profile.clone(), s.cache_layers.clone()));
    let Some((profile, cache_layers)) = snapshot else {
        return Json(serde_json::Value::Null);
    };
    let mut value = serde_json::json!(profile.as_ref());
    value["cache_layers"] = serde_json::json!(cache_layers);
    Json(value)
}

#[derive(Deserialize)]
pub(crate) struct Cursor {
    after: Option<String>,
    limit: Option<usize>,
}

#[derive(Serialize)]
pub(crate) struct Page {
    session: String,
    after: Option<String>,
    limit: usize,
    since: u64,
    rows: Vec<Arc<Row>>,
    has_more: bool,
}

pub(crate) async fn list(State(st): State<Arc<AppState>>, axum::extract::Query(cursor): axum::extract::Query<Cursor>) -> Json<Page> {
    st.traces.refresh();
    let log = st.traces.log.lock().unwrap();
    let pos = cursor.after.as_ref().and_then(|id| log.rows.iter().rposition(|r| r.id == *id));
    let start = pos.map_or(0, |i| i + 1);
    let requested = cursor.limit.unwrap_or(LIMIT).clamp(1, LIMIT);
    let end = (start + requested).min(log.rows.len());
    let rows: Vec<_> = log.rows.range(start..end).cloned().collect();
    Json(Page {
        session: st.traces.session.clone(),
        after: cursor.after.filter(|_| pos.is_some()),
        limit: requested,
        since: 0,
        rows,
        has_more: end < log.rows.len(),
    })
}

// A spawned SSE producer owns a handle until the last chunk or client disconnect.
// The last handle commits exactly once, including on early returns and aborted futures.
struct Pending {
    start: Instant,
    faults: Option<u64>,
    history: Arc<History>,
    flush_on_drop: bool,
    row: Mutex<Row>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        let mut row = std::mem::take(self.row.get_mut().unwrap_or_else(|e| e.into_inner()));
        row.duration_ms = self.start.elapsed().as_secs_f64() * 1000.;
        row.page_faults = self
            .faults
            .and_then(|before| raptor_engine::engine::profile::page_faults()?.checked_sub(before));
        let row = Arc::new(row);
        let mut log = self.history.log.lock().unwrap();
        log.push(row.clone());
        if self.history.writer.is_some() {
            if log.pending.len() == LIMIT {
                log.pending.pop_front();
            }
            log.pending.push_back(row);
        }
        drop(log);
        if self.flush_on_drop {
            if let Err(err) = self.history.flush() {
                tracing::warn!(%err, "could not flush CLI inference history");
            }
        } else {
            self.history.refresh();
        }
    }
}

#[derive(Clone)]
pub(crate) struct Trace(Arc<Pending>);
impl Trace {
    fn start(history: Arc<History>, source: &str, endpoint: &str, flush_on_drop: bool) -> Self {
        Self(Arc::new(Pending {
            start: Instant::now(),
            faults: raptor_engine::engine::profile::page_faults(),
            row: Mutex::new(Row {
                session: history.session.clone(),
                timestamp: now(),
                id: Uuid::new_v4().to_string(),
                endpoint: endpoint.into(),
                source: source.into(),
                status: "cancelled".into(),
                ..Row::default()
            }),
            history,
            flush_on_drop,
        }))
    }

    fn row(&self) -> MutexGuard<'_, Row> {
        self.0.row.lock().unwrap()
    }

    pub fn request(&self, model: &str, stream: bool, temp: Option<f32>, seed: Option<i64>) {
        let mut r = self.row();
        r.model = model.rsplit(['/', '\\']).next().unwrap_or("").chars().take(256).collect();
        r.stream = stream;
        r.temperature = temp;
        r.seed = seed.map(|n| n.to_string());
    }
    pub fn model(&self, entry: &raptor_gguf::catalog::CatalogEntry) {
        let digests: Option<Vec<_>> = raptor_gguf::model_files(&entry.path)
            .iter()
            .map(|path| raptor_gguf::digest::cached_sha256(path))
            .collect();
        let mut r = self.row();
        r.model = entry.id.rsplit(['/', '\\']).next().unwrap_or("").chars().take(256).collect();
        r.quant.clone_from(&entry.quant_summary);
        r.model_sha256 = digests;
    }
    pub fn ready(&self, load_id: Option<u64>) {
        let mut row = self.row();
        row.load_id = load_id;
        row.ready_ms = Some(self.0.start.elapsed().as_secs_f64() * 1000.);
    }

    pub fn params(&self, req: &GenRequest, ctx: usize) {
        let mut r = self.row();
        r.temperature = Some(req.sampler.temperature);
        r.top_p = Some(req.sampler.top_p);
        r.top_k = Some(req.sampler.top_k);
        r.max_tokens = (req.max_tokens != usize::MAX).then_some(req.max_tokens);
        r.num_ctx = (ctx > 0).then_some(ctx);
    }
    pub fn reasoning(&self, effort: Option<&str>, budget: Option<usize>) {
        let mut r = self.row();
        r.reasoning_effort = effort.map(str::to_owned);
        r.reasoning_max_tokens = budget;
    }
    pub fn input(&self, tokens: usize) {
        self.row().prompt_tokens = Some(tokens);
    }
    pub fn bridge_params(&self, st: &AppState, req: &crate::ChatReq, model: &str) {
        let mut r = self.row();
        r.num_ctx = st.presets.get(model, "c").and_then(|v| v.parse().ok()).filter(|n| *n > 0);
        r.top_p = req.top_p;
        r.top_k = req.top_k;
        r.max_tokens = req.max_completion_tokens.or(req.max_tokens);
    }
    pub fn error(&self) {
        self.row().status = "error".into();
    }

    /// Record a terminal failure even when prefill produced no GenResult.
    pub fn terminate(&self, reason: &str) {
        let reason = StopReason::from_wire(reason);
        let mut row = self.row();
        row.stop_reason = Some(reason.as_wire().into());
        row.status = match reason {
            StopReason::Cancelled => "cancelled",
            StopReason::Timeout => "timeout",
            _ => "error",
        }
        .into();
    }

    /// Called at admission, using measured wait and the actual active slot count.
    pub fn admission(&self, queue_wait_ms: f64, active_slots: usize) {
        let mut row = self.row();
        row.queue_wait_ms = (queue_wait_ms.is_finite() && queue_wait_ms >= 0.).then_some(queue_wait_ms);
        row.active_slots = Some(active_slots);
    }

    /// Capture actual engine placement at admission, not a cached status snapshot.
    pub fn engine_admitted(&self, engine: &raptor_engine::NativeEngine) {
        let allocation = engine.allocation();
        let mut row = self.row();
        row.load_id = Some(engine.load_profile.id);
        row.placement = Some(TracePlacement {
            weights: allocation.weights,
            kv: allocation.kv,
            scratch: allocation.scratch,
            gpu_layers: allocation.gpu_layers,
            total_layers: allocation.total_layers,
            estimated: allocation.estimated,
        });
        row.backend = Some(engine.backend_name().to_owned());
        row.kv_format = Some(engine.kv_format().to_owned());
        row.kv_pages = Some(engine.kv_used_pages());
        row.kv_capacity = Some(engine.kv_pages());
    }

    /// Consume only usage, timings and termination metadata from llama-server.
    pub fn upstream(&self, bytes: &[u8]) {
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes) else {
            return;
        };
        let mut r = self.row();
        if v.get("error").is_some() {
            r.status = "error".into();
            return;
        }
        let choice = &v["choices"][0];
        if r.ttft_ms.is_none()
            && ["content", "reasoning_content"]
                .iter()
                .any(|k| choice["delta"][*k].as_str().is_some_and(|s| !s.is_empty()))
        {
            r.ttft_ms = Some(self.0.start.elapsed().as_secs_f64() * 1000.);
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            r.stop_reason = Some(StopReason::from_wire(reason).as_wire().into());
            r.status = "success".into();
        }
        let u = &v["usage"];
        let t = &v["timings"];
        if let Some(n) = u["prompt_tokens"].as_u64() {
            r.prompt_tokens = Some(n as usize);
        } else if let Some(n) = t["prompt_n"].as_u64() {
            r.prompt_tokens = Some(n.saturating_add(t["cache_n"].as_u64().unwrap_or_default()) as usize);
        }
        if let Some(n) = u["completion_tokens"].as_u64().or_else(|| t["predicted_n"].as_u64()) {
            r.gen_tokens = Some(n as usize);
        }
        if let Some(n) = u["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .or_else(|| t["cache_n"].as_u64())
        {
            r.cached_tokens = Some(n as usize);
        }
        r.prompt_ms = t["prompt_ms"].as_f64().or(r.prompt_ms);
        r.decode_ms = t["predicted_ms"].as_f64().or(r.decode_ms);
        r.prompt_speed = t["prompt_per_second"].as_f64().or(r.prompt_speed);
        r.gen_speed = t["predicted_per_second"].as_f64().or(r.gen_speed);
    }

    pub fn finish(&self, results: &[GenResult], reason: &str) {
        let mut r = self.row();
        let Some(first) = results.first() else {
            drop(r);
            self.terminate(reason);
            return;
        };
        let t = first.timings;
        if results.len() == 1 && std::env::var("RAPTOR_BENCH_TOKEN_SHA256").as_deref() == Ok("1") {
            let mut digest = Sha256::new();
            for token in &first.tokens {
                digest.update(token.to_le_bytes());
            }
            r.generated_token_sha256 = Some(format!("{:x}", digest.finalize()));
            r.numbered_lookup_verifications = first.drafting.trace.as_ref().map(|trace| trace.numbered_lookup_verifications());
        }
        let count = results.iter().map(|g| g.timings.predicted_n).sum::<usize>();
        let ms = results.iter().map(|g| g.timings.predicted_ms).sum::<f64>();
        r.prompt_tokens = Some(t.prompt_n);
        r.prompt_ms = Some(t.prompt_ms);
        r.decode_ms = Some(ms);
        let mut drafting = Box::<raptor_engine::engine::profile::DraftProfile>::default();
        for result in results {
            drafting.merge(&result.drafting);
        }
        r.drafting = Some(drafting);
        r.choices = Some(results.len());
        r.cached_tokens = Some(t.cache_n.min(t.prompt_n));
        r.gen_tokens = Some(count);
        // Choices share the prompt but grow independent contexts.
        r.context_tokens = results.iter().map(|g| g.timings.prompt_n + g.timings.predicted_n).max();
        r.prompt_speed = (t.prompt_ms > 0.).then_some(t.prompt_per_second);
        r.gen_speed = (count > 0 && ms > 0.).then(|| count as f64 * 1000. / ms);
        r.ttft_ms = results
            .iter()
            .filter_map(|g| g.first_token_at)
            .min()
            .map(|at| at.saturating_duration_since(self.0.start).as_secs_f64() * 1000.);
        let cancelled = results.iter().any(|g| g.finish_reason == FinishReason::Cancelled);
        let reason = if cancelled {
            StopReason::Cancelled
        } else {
            StopReason::from_wire(reason)
        };
        r.stop_reason = Some(reason.as_wire().into());
        r.status = match reason {
            StopReason::Cancelled => "cancelled",
            StopReason::Timeout => "timeout",
            StopReason::Error => "error",
            _ => "success",
        }
        .into();
    }
}

/// Direct CLI requests have no HTTP middleware or server shutdown hook. Record
/// errors on early return and flush the completed row before the process exits.
pub struct CliTrace(Trace);

impl CliTrace {
    pub fn start(command: &'static str, path: &Path) -> Self {
        static HISTORY: std::sync::OnceLock<Arc<History>> = std::sync::OnceLock::new();
        let history = HISTORY.get_or_init(|| History::open(history_directory(), &[]));
        Self::with_history(history.clone(), command, path)
    }

    fn with_history(history: Arc<History>, command: &str, path: &Path) -> Self {
        let trace = Trace::start(history, "CLI", command, true);
        let model = raptor_gguf::catalog::model_id(path).unwrap_or_default();
        trace.request(&model, command == "run", None, None);
        trace.error();
        Self(trace)
    }

    pub fn model(&self, entry: &raptor_gguf::catalog::CatalogEntry) {
        self.0.model(entry);
    }

    pub fn ready(&self) {
        self.0.ready(None);
    }

    pub fn success(self) {
        self.0.row().status = "success".into();
    }

    pub fn generate(
        self,
        engine: &mut raptor_engine::NativeEngine,
        req: &GenRequest,
        on_chunk: impl FnMut(u32, &str) -> bool,
    ) -> Result<GenResult, raptor_engine::EngineError> {
        self.0.params(req, engine.max_ctx());
        self.0.row().seed = Some(req.sampler.seed.to_string());
        let result = engine.generate(req, on_chunk)?;
        let reason = match result.finish_reason {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        };
        self.0.finish(std::slice::from_ref(&result), reason);
        Ok(result)
    }
}

pub(crate) async fn capture(State(st): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    if req.method() != axum::http::Method::POST {
        return next.run(req).await;
    }
    let source = match req.headers().get("x-raptor-source").and_then(|v| v.to_str().ok()) {
        Some("chat") => "UI Chat",
        Some("cli") => "CLI",
        _ => "Local API",
    };
    let trace = Trace::start(st.traces.clone(), source, req.uri().path(), false);
    req.extensions_mut().insert(trace.clone());
    let mut response = next.run(req).await;
    let mut r = trace.row();
    if source == "UI Chat" {
        if let Ok(id) = axum::http::HeaderValue::from_str(&r.id) {
            response.headers_mut().insert("x-raptor-trace-id", id);
        }
    }
    r.http_status = Some(response.status().as_u16());
    if !response.status().is_success() && !matches!(r.stop_reason.as_deref(), Some("cancelled" | "timeout")) {
        r.status = "error".into();
    } else if response.status().is_success() && !r.stream && r.stop_reason.is_none() && r.status != "error" {
        r.status = "success".into();
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{to_bytes, Body},
        http::Request,
    };
    use std::fs;
    use tower::ServiceExt;

    #[test]
    fn retained_totals_track_coverage_and_eviction() {
        let mut totals = HistoryTotals::default();
        let row = Row {
            source: "CLI".into(),
            status: "success".into(),
            prompt_tokens: Some(100),
            cached_tokens: Some(40),
            gen_tokens: Some(20),
            ttft_ms: Some(500.),
            ..Row::default()
        };
        totals.update(&row, true);
        assert_eq!((totals.attempts, totals.cli, totals.success), (1, 1, 1));
        assert_eq!(
            (totals.cache_prompt_tokens, totals.cached_tokens, totals.cache_records),
            (100, 40, 1)
        );
        assert_eq!(totals.ttft_buckets, [0, 0, 1, 0, 0, 0]);
        totals.update(&row, false);
        assert_eq!((totals.attempts, totals.cli, totals.cache_records), (0, 0, 0));
        assert_eq!(totals.ttft_buckets, [0; 6]);
        let invalid = Row {
            prompt_tokens: Some(2),
            cached_tokens: Some(3),
            ttft_ms: Some(f64::NAN),
            ..Row::default()
        };
        totals.update(&invalid, true);
        assert_eq!(totals.cache_records, 0);
        assert_eq!(totals.ttft_buckets, [0; 6]);
    }

    #[tokio::test]
    async fn desktop_stream_response_has_exact_trace_id() {
        let st = AppState::new(crate::ServerConfig {
            models_dirs: vec![],
            ..Default::default()
        });
        let app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                axum::routing::post(|| async { ([(axum::http::header::CONTENT_TYPE, "text/event-stream")], "data: [DONE]\n\n") }),
            )
            .route_layer(axum::middleware::from_fn_with_state(st.clone(), capture))
            .with_state(st.clone());
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("x-raptor-source", "chat")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let id = response.headers()["x-raptor-trace-id"].to_str().unwrap().to_owned();
        let _ = to_bytes(response.into_body(), 1024).await.unwrap();
        let log = st.traces.log.lock().unwrap();
        assert_eq!(log.rows.back().unwrap().id, id);
    }

    #[test]
    fn termination_and_old_journal_fields_are_safe() {
        let old = serde_json::to_value(Row::default()).unwrap();
        let mut old = old.as_object().unwrap().clone();
        for key in [
            "queue_wait_ms",
            "active_slots",
            "gpu_busy_avg",
            "vram_used_start",
            "vram_used_end",
            "kv_pages",
            "kv_capacity",
            "expert_cache_hits",
            "expert_cache_misses",
            "expert_cache_fill_bytes",
            "pager_hits",
            "pager_misses",
            "pager_evictions",
            "load_ms",
            "model_sha256",
            "placement",
            "backend",
            "kv_format",
        ] {
            old.remove(key);
        }
        let restored: Row = serde_json::from_value(old.into()).unwrap();
        assert!(restored.queue_wait_ms.is_none());
        let history = History::open(None, &[]);
        let trace = Trace::start(history.clone(), "Local API", "/v1/completions", false);
        trace.request("private/path/model", false, None, None);
        trace.admission(12.5, 2);
        trace.finish(&[], "timeout");
        drop(trace);
        let log = history.log.lock().unwrap();
        let row = &log.rows[0];
        assert_eq!(row.status, "timeout");
        assert_eq!(row.stop_reason.as_deref(), Some("timeout"));
        assert_eq!(row.queue_wait_ms, Some(12.5));
        assert_eq!(row.active_slots, Some(2));
        assert!(!serde_json::to_string(row).unwrap().contains("private/path"));
        assert_eq!(StopReason::from_wire("private data").as_wire(), "other");
        assert_eq!(StopReason::from_wire("cancelled").as_wire(), "cancelled");
    }

    #[test]
    fn journal_merges_legacy_and_concurrent_writers_across_restarts() {
        let dir = std::env::temp_dir().join(format!("raptor-traces-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let legacy = dir.join(".raptorllm-traces.jsonl");
        let old = Row {
            id: "old".into(),
            session: "previous-build".into(),
            timestamp: now() - 31 * 86_400_000,
            ..Row::default()
        };
        fs::write(&legacy, serde_json::to_vec(&old).unwrap()).unwrap();
        let open = || History::open(Some(dir.clone()), std::slice::from_ref(&dir));
        let history = open();
        let cli = History::open(Some(dir.clone()), &[]);
        let trace = Trace::start(history.clone(), "UI Chat", "/v1/chat/completions", false);
        trace.request("first", true, None, None);
        drop(trace);
        history.flush().unwrap();
        let trace = CliTrace::with_history(cli, "run", Path::new("private-dir/second-00001-of-00002.gguf"));
        trace.ready();
        trace.success();
        history.flush().unwrap();
        assert_eq!(history.log.lock().unwrap().rows.len(), 3);
        drop(Trace::start(history.clone(), "Local API", "/v1/completions", false));
        history.flush().unwrap();
        // A new model folder still sees the migrated journal. Importing again is idempotent.
        for restored in [History::open(Some(dir.clone()), &[]), open()] {
            assert_ne!(restored.session, history.session);
            let log = restored.log.lock().unwrap();
            assert_eq!(log.rows.len(), 4);
            assert_eq!(log.rows[0].id, "old");
            assert_eq!(log.rows[1].model, "first");
            assert_eq!(log.rows[2].source, "CLI");
            assert_eq!(log.rows[2].model, "second");
            assert_eq!(log.rows[2].status, "success");
            assert!(log.rows[2].http_status.is_none());
            assert_eq!(log.rows[3].source, "Local API");
        }
        fs::remove_file(legacy).unwrap();
        fs::remove_file(dir.join("traces.jsonl")).unwrap();
        fs::remove_file(dir.join("traces.lock")).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn compaction_keeps_other_writers_and_recovers_a_partial_last_line() {
        let dir = std::env::temp_dir().join(format!("raptor-traces-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("traces.jsonl");
        // Blank lines exercise the compaction threshold without thousands of requests.
        fs::write(&path, format!("{}{{", "\n".repeat(LIMIT + 1022))).unwrap();
        let desktop = History::open(Some(dir.clone()), &[]);
        let cli = History::open(Some(dir.clone()), &[]);
        drop(CliTrace::with_history(cli, "run", Path::new("failed.gguf")));
        drop(Trace::start(desktop.clone(), "UI Chat", "/v1/chat/completions", false));
        desktop.flush().unwrap();
        let restored = History::open(Some(dir.clone()), &[]);
        let log = restored.log.lock().unwrap();
        assert_eq!(log.rows.len(), 2);
        assert_eq!(log.rows[0].status, "error");
        assert_eq!(log.rows[1].source, "UI Chat");
        assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 2);
        fs::remove_file(path).unwrap();
        fs::remove_file(dir.join("traces.lock")).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[tokio::test]
    async fn failed_requests_are_counted_once_and_do_not_record_text() {
        let st = AppState::new(crate::ServerConfig {
            models_dirs: vec![],
            api_key: Some("test-key".into()),
            ..Default::default()
        });
        let app = crate::build_router(st.clone());
        let request = |path: &str| Request::builder().uri(path).header("host", "localhost");
        let denied = app
            .clone()
            .oneshot(request("/v1/raptor/deep-dive").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(denied.status(), 401);
        let Json(idle) = profile(State(st.clone())).await;
        assert!(idle.is_null());
        let resp = app
            .clone()
            .oneshot(request("/v1/raptor/traces").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), 401);
        let mut chat_trace_id = None;
        for (route, body) in [
            (
                "/v1/chat/completions",
                r#"{"model":"missing","messages":[{"role":"user","content":"private prompt"}],"temperature":0.25,"seed":-9223372036854775808,"stream":true}"#,
            ),
            ("/v1/completions", r#"{"model":"missing","prompt":"private prompt"}"#),
            ("/v1/messages", r#"{"model":"missing","messages":[]}"#),
            ("/v1/messages/count_tokens", r#"{"model":"missing","messages":[]}"#),
            ("/v1/embeddings", r#"{"model":"missing","input":"private prompt"}"#),
            ("/v1/audio/transcriptions", "private prompt"),
        ] {
            let mut req = request(route)
                .method("POST")
                .header("authorization", "Bearer test-key")
                .header("content-type", "application/json");
            if route == "/v1/chat/completions" {
                req = req.header("x-raptor-source", "chat");
            } else if route == "/v1/completions" {
                req = req.header("x-raptor-source", "cli");
            }
            let resp = app.clone().oneshot(req.body(Body::from(body)).unwrap()).await.unwrap();
            assert_eq!(resp.status(), 404);
            if route == "/v1/chat/completions" {
                chat_trace_id = resp
                    .headers()
                    .get("x-raptor-trace-id")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
            } else {
                assert!(resp.headers().get("x-raptor-trace-id").is_none());
            }
        }
        let resp = app
            .oneshot(
                request("/v1/raptor/traces")
                    .header("authorization", "Bearer test-key")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = to_bytes(resp.into_body(), 65536).await.unwrap();
        let data: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!(!data.to_string().contains("private prompt"));
        let rows = data["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[0]["source"], "UI Chat");
        assert_eq!(rows[0]["id"].as_str(), chat_trace_id.as_deref());
        assert_eq!(rows[1]["source"], "CLI");
        assert_eq!(rows[2]["source"], "Local API");
        assert_eq!(rows[0]["temperature"], 0.25);
        assert_eq!(rows[0]["seed"], "-9223372036854775808");
        assert!(rows.iter().all(|r| r["status"] == "error" && r["http_status"] == 404));
        let cursor = Cursor {
            after: rows[4]["id"].as_str().map(str::to_owned),
            limit: None,
        };
        let Json(page) = list(State(st.clone()), axum::extract::Query(cursor)).await;
        assert_eq!(page.rows.len(), 1);
        assert_eq!(page.rows[0].id, rows[5]["id"]);
        let Json(first) = list(
            State(st.clone()),
            axum::extract::Query(Cursor {
                after: None,
                limit: Some(2),
            }),
        )
        .await;
        assert_eq!(first.rows.len(), 2);
        assert!(first.has_more);
        let Json(second) = list(
            State(st),
            axum::extract::Query(Cursor {
                after: Some(first.rows[1].id.clone()),
                limit: Some(2),
            }),
        )
        .await;
        assert_eq!(second.rows[0].id, rows[2]["id"]);
        assert!(second.has_more);
    }

    #[test]
    fn stream_commits_on_last_handle_and_merges_choices() {
        let history = History::open(None, &[]);
        let start = Instant::now();
        let trace = Trace(Arc::new(Pending {
            start,
            faults: None,
            history: history.clone(),
            flush_on_drop: false,
            row: Mutex::new(Row {
                session: history.session.clone(),
                model: "tiny".into(),
                ..Default::default()
            }),
        }));
        trace.ready(Some(42));
        let stream = trace.clone();
        drop(trace);
        assert_eq!(history.summary(None).revision, 0);
        let mut result = GenResult {
            drafting: Default::default(),
            text: "private reply".into(),
            tokens: vec![],
            logprobs: vec![],
            stop_sequence: None,
            finish_reason: FinishReason::Length,
            first_token_at: Some(start + std::time::Duration::from_millis(35)),
            timings: raptor_engine::Timings {
                prompt_n: 20,
                cache_n: 16,
                prompt_ms: 20.,
                prompt_per_second: 200.,
                predicted_n: 5,
                predicted_ms: 100.,
                ..Default::default()
            },
        };
        result.drafting.drive.steps = 1;
        result.drafting.drive.proposed = 3;
        result.drafting.drive.accepted = 2;
        result.drafting.mtp.steps = 1;
        result.drafting.mtp.proposed = 1;
        result.drafting.mtp.verify_ms = 12.;
        stream.finish(&[result.clone(), result], "length");
        drop(stream);
        assert_eq!(history.summary(Some("tiny")).last_speed, Some(50.));
        let log = history.log.lock().unwrap();
        assert_eq!(log.rows.len(), 1);
        let row = &log.rows[0];
        assert_eq!(row.ttft_ms, Some(35.));
        assert_eq!(row.load_id, Some(42));
        assert!(row.ready_ms.is_some());
        assert_eq!(row.prompt_ms, Some(20.));
        assert_eq!(row.decode_ms, Some(200.));
        assert_eq!(row.choices, Some(2));
        let mut json = serde_json::to_value(row.as_ref()).unwrap();
        assert_eq!(json["drafting"]["drive"]["proposed"], 6);
        assert_eq!(json["drafting"]["drive"]["accepted"], 4);
        assert_eq!(json["drafting"]["mtp"]["verify_ms"], 24.);
        assert!(json["drafting"].get("lookup").is_none());
        let restored: Row = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(restored.drafting.unwrap().mtp.steps, 2);
        json.as_object_mut().unwrap().remove("drafting");
        assert!(serde_json::from_value::<Row>(json).unwrap().drafting.is_none());
        assert_eq!(row.prompt_tokens, Some(20));
        assert_eq!(row.cached_tokens, Some(16));
        assert_eq!(row.gen_tokens, Some(10));
        assert_eq!(row.context_tokens, Some(25));
        assert!(!serde_json::to_string(row).unwrap().contains("private reply"));
    }
}
