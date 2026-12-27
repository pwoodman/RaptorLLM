//! One record per authenticated inference request. No request bodies, text, paths or error messages.
use crate::AppState;
use axum::{
    extract::{Request, State},
    middleware::Next,
    response::Response,
    Json,
};
use ocak_engine::{FinishReason, GenRequest, GenResult};
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex, MutexGuard},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

const LIMIT: usize = 25_000;
const RETENTION: u64 = 30 * 86_400_000;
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
}

#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    session: String,
    revision: u64,
    last_speed: Option<f64>,
}

#[derive(Default)]
struct Log {
    rows: VecDeque<Arc<Row>>,
    revision: u64,
}
impl Log {
    fn push(&mut self, row: Row) {
        if self.rows.len() == LIMIT {
            self.rows.pop_front();
        }
        self.rows.push_back(Arc::new(row));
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

// Snapshot references under the lock, then serialize and write on the journal thread.
// A failed append may be partial, so retry with an atomic rewrite on the next wakeup.
fn persist(path: &Path, log: &Mutex<Log>, saved: Option<u64>) -> io::Result<u64> {
    let (revision, compact, rows) = {
        let log = log.lock().unwrap();
        let revision = log.revision;
        if saved == Some(revision) || revision == 0 {
            return Ok(revision);
        }
        let start = match saved {
            Some(prev) if prev / 1024 == revision / 1024 => log.rows.len().saturating_sub((revision - prev) as usize),
            _ => 0,
        };
        let cutoff = now().saturating_sub(RETENTION);
        let rows: Vec<_> = log.rows.range(start..).filter(|r| r.timestamp >= cutoff).cloned().collect();
        (revision, start == 0, rows)
    };
    let write_rows = |file: File| -> io::Result<()> {
        let mut out = io::BufWriter::new(file);
        for row in rows {
            serde_json::to_writer(&mut out, row.as_ref())?;
            writeln!(out)?;
        }
        out.flush()
    };
    if compact {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("{}.tmp", Uuid::new_v4()));
        let file = File::create_new(&tmp)?;
        if let Err(err) = write_rows(file).and_then(|_| fs::rename(&tmp, path)) {
            let _ = fs::remove_file(tmp);
            return Err(err);
        }
    } else {
        write_rows(OpenOptions::new().append(true).open(path)?)?;
    }
    Ok(revision)
}

impl History {
    pub fn open(base: Option<&PathBuf>) -> Arc<Self> {
        let log = Arc::new(Mutex::new(Log::default()));
        let writer = base.and_then(|dir| {
            let path = dir.join(".raptorllm-traces.jsonl");
            let cutoff = now().saturating_sub(RETENTION);
            if let Ok(f) = File::open(&path) {
                let mut log = log.lock().unwrap();
                for line in BufReader::new(f).lines().map_while(Result::ok) {
                    if let Ok(row) = serde_json::from_str::<Row>(&line) {
                        if row.timestamp >= cutoff {
                            log.push(row);
                        }
                    }
                }
            }
            // Coalesce notifications, never individual rows, when disk falls behind.
            let (tx, rx) = mpsc::sync_channel(1);
            let log = log.clone();
            std::thread::Builder::new()
                .name("trace-writer".into())
                .spawn(move || {
                    let mut saved = None;
                    for request in rx {
                        let result = persist(&path, &log, saved);
                        saved = result.as_ref().ok().copied();
                        if let Err(err) = &result {
                            tracing::warn!(%err, "could not persist inference trace");
                        }
                        if let WriteRequest::Flush(done) = request {
                            let _ = done.send(result.map(|_| ()));
                        }
                    }
                })
                .ok()
                .map(|_| tx)
        });
        Arc::new(Self {
            session: Uuid::new_v4().to_string(),
            log,
            writer,
        })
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
        let log = self.log.lock().unwrap();
        let last_speed = active.and_then(|id| {
            log.rows
                .iter()
                .rev()
                .find(|r| r.session == self.session && r.model == id && r.status == "success" && r.gen_speed.is_some())
                .and_then(|r| r.gen_speed)
        });
        Summary {
            session: self.session.clone(),
            revision: log.revision,
            last_speed,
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
}

#[derive(Serialize)]
pub(crate) struct Page {
    session: String,
    after: Option<String>,
    limit: usize,
    since: u64,
    rows: Vec<Arc<Row>>,
}

pub(crate) async fn list(State(st): State<Arc<AppState>>, axum::extract::Query(cursor): axum::extract::Query<Cursor>) -> Json<Page> {
    let cutoff = now().saturating_sub(RETENTION);
    let log = st.traces.log.lock().unwrap();
    // A stale cursor gets a full snapshot. Otherwise send only newly committed turns.
    let pos = cursor.after.as_ref().and_then(|id| log.rows.iter().rposition(|r| r.id == *id));
    let start = pos.map_or(0, |i| i + 1);
    let rows: Vec<_> = log.rows.range(start..).filter(|r| r.timestamp >= cutoff).cloned().collect();
    Json(Page {
        session: st.traces.session.clone(),
        after: cursor.after.filter(|_| pos.is_some()),
        limit: LIMIT,
        since: cutoff,
        rows,
    })
}

// A spawned SSE producer owns a handle until the last chunk or client disconnect.
// The last handle commits exactly once, including on early returns and aborted futures.
struct Pending {
    start: Instant,
    faults: Option<u64>,
    history: Arc<History>,
    row: Mutex<Row>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        let mut row = std::mem::take(self.row.get_mut().unwrap_or_else(|e| e.into_inner()));
        row.duration_ms = self.start.elapsed().as_secs_f64() * 1000.;
        row.page_faults = self
            .faults
            .and_then(|before| ocak_engine::engine::profile::page_faults()?.checked_sub(before));
        self.history.log.lock().unwrap().push(row);
        if let Some(tx) = &self.history.writer {
            if let Err(mpsc::TrySendError::Disconnected(_)) = tx.try_send(WriteRequest::Changed) {
                tracing::warn!("trace writer unavailable");
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct Trace(Arc<Pending>);
impl Trace {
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
    pub fn model(&self, entry: &ocak_gguf::catalog::CatalogEntry) {
        let mut r = self.row();
        r.model.clone_from(&entry.id);
        r.quant.clone_from(&entry.quant_summary);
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
            r.stop_reason = Some(reason.chars().take(64).collect());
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
        let t = results[0].timings;
        let count = results.iter().map(|g| g.timings.predicted_n).sum::<usize>();
        let ms = results.iter().map(|g| g.timings.predicted_ms).sum::<f64>();
        r.prompt_tokens = Some(t.prompt_n);
        r.prompt_ms = Some(t.prompt_ms);
        r.decode_ms = Some(ms);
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
        r.stop_reason = Some(if cancelled { "cancelled" } else { reason }.into());
        r.status = if cancelled { "cancelled" } else { "success" }.into();
    }
}

pub(crate) async fn capture(State(st): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    if req.method() != axum::http::Method::POST {
        return next.run(req).await;
    }
    let chat = req.headers().get("x-raptor-source").is_some_and(|v| v == "chat");
    let trace = Trace(Arc::new(Pending {
        start: Instant::now(),
        faults: ocak_engine::engine::profile::page_faults(),
        history: st.traces.clone(),
        row: Mutex::new(Row {
            session: st.traces.session.clone(),
            timestamp: now(),
            id: Uuid::new_v4().to_string(),
            endpoint: req.uri().path().to_string(),
            source: if chat { "UI Chat" } else { "Local API" }.into(),
            status: "cancelled".into(),
            ..Row::default()
        }),
    }));
    req.extensions_mut().insert(trace.clone());
    let response = next.run(req).await;
    let mut r = trace.row();
    r.http_status = Some(response.status().as_u16());
    if !response.status().is_success() {
        r.status = "error".into();
    } else if !r.stream && r.stop_reason.is_none() && r.status != "error" {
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
    use tower::ServiceExt;

    #[test]
    fn journal_survives_restart_and_compaction_without_duplicates() {
        let dir = std::env::temp_dir().join(format!("raptor-traces-{}", Uuid::new_v4()));
        let history = History::open(Some(&dir));
        let timestamp = now();
        let record = |id: usize, timestamp| {
            drop(Pending {
                start: Instant::now(),
                faults: None,
                history: history.clone(),
                row: Mutex::new(Row {
                    id: id.to_string(),
                    session: history.session.clone(),
                    timestamp,
                    ..Row::default()
                }),
            });
        };
        record(0, timestamp - 31 * 86_400_000);
        record(1, timestamp - 29 * 86_400_000);
        history.flush().unwrap();
        for i in 2..1100 {
            record(i, timestamp);
        }
        history.flush().unwrap();
        record(1100, timestamp);
        history.flush().unwrap();
        let restored = History::open(Some(&dir));
        assert_ne!(restored.session, history.session);
        let log = restored.log.lock().unwrap();
        assert_eq!(log.rows.len(), 1100);
        for (i, row) in log.rows.iter().enumerate() {
            assert_eq!(row.session, history.session);
            assert_eq!(row.id, (i + 1).to_string());
        }
        fs::remove_file(dir.join(".raptorllm-traces.jsonl")).unwrap();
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
            .oneshot(request("/v1/ocak/deep-dive").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(denied.status(), 401);
        let Json(idle) = profile(State(st.clone())).await;
        assert!(idle.is_null());
        let resp = app
            .clone()
            .oneshot(request("/v1/ocak/traces").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), 401);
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
            }
            let resp = app.clone().oneshot(req.body(Body::from(body)).unwrap()).await.unwrap();
            assert_eq!(resp.status(), 404);
        }
        let resp = app
            .oneshot(
                request("/v1/ocak/traces")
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
        assert_eq!(rows[1]["source"], "Local API");
        assert_eq!(rows[0]["temperature"], 0.25);
        assert_eq!(rows[0]["seed"], "-9223372036854775808");
        assert!(rows.iter().all(|r| r["status"] == "error" && r["http_status"] == 404));
        let cursor = Cursor {
            after: rows[4]["id"].as_str().map(str::to_owned),
        };
        let Json(page) = list(State(st), axum::extract::Query(cursor)).await;
        assert_eq!(page.rows.len(), 1);
        assert_eq!(page.rows[0].id, rows[5]["id"]);
    }

    #[test]
    fn stream_commits_on_last_handle_and_merges_choices() {
        let history = History::open(None);
        let start = Instant::now();
        let trace = Trace(Arc::new(Pending {
            start,
            faults: None,
            history: history.clone(),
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
        let result = GenResult {
            text: "private reply".into(),
            tokens: vec![],
            logprobs: vec![],
            stop_sequence: None,
            finish_reason: FinishReason::Length,
            first_token_at: Some(start + std::time::Duration::from_millis(35)),
            timings: ocak_engine::Timings {
                prompt_n: 20,
                cache_n: 16,
                prompt_ms: 20.,
                prompt_per_second: 200.,
                predicted_n: 5,
                predicted_ms: 100.,
                ..Default::default()
            },
        };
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
        assert_eq!(row.prompt_tokens, Some(20));
        assert_eq!(row.cached_tokens, Some(16));
        assert_eq!(row.gen_tokens, Some(10));
        assert_eq!(row.context_tokens, Some(25));
        assert!(!serde_json::to_string(row).unwrap().contains("private reply"));
    }
}
