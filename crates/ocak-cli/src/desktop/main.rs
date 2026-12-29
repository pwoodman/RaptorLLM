#![cfg_attr(windows, windows_subsystem = "windows")]

mod chat;
mod client;
mod library;
mod runs;
mod sharing;
mod switch;
mod ui;

use switch::Intent;

use clap::Parser;
use client::{escape, Client};
use eframe::egui::{self, Color32, RichText, Ui};
use ocak_server::{build_router, AppState, ServerConfig};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};
use tokio::task::JoinHandle;

#[derive(Parser)]
#[command(name = "RaptorLLM", version = ocak_engine::release_version())]
#[command(long_version = concat!(env!("RAPTOR_BUILD"), " desktop"))]
struct Args {
    #[arg(long, env = "OCAK_MODELS_DIR")]
    models_dir: Option<PathBuf>,
    #[arg(long)]
    extra_models_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 250_000)]
    max_ctx: usize,
    #[arg(long, env = "OCAK_GPU")]
    gpu: Option<String>,
    /// Exercise the real window, then write a report and exit.
    #[arg(long, hide = true, requires = "models_dir")]
    smoke_report: Option<PathBuf>,
    #[arg(long, hide = true, requires = "smoke_report")]
    smoke_model: Option<String>,
}

fn main() -> anyhow::Result<()> {
    #[cfg(windows)]
    if std::env::var_os("HOME").is_none() {
        if let Some(home) = std::env::var_os("USERPROFILE") {
            std::env::set_var("HOME", home);
        }
    }
    let args = Args::parse();
    if let Some(gpu) = &args.gpu {
        std::env::set_var("OCAK_GPU", gpu);
    }
    ocak_engine::configure_apu_defaults();
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(3).enable_all().build()?;
    let _guard = runtime.enter();
    // No remote caller can reach this router. API credentials belong to raptor-server.
    let mut cfg = ServerConfig {
        allow_remote_host: false,
        api_key: None,
        sleep_idle_seconds: 0,
        max_ctx: args.max_ctx,
        ..Default::default()
    };
    if let Some(dir) = args.models_dir {
        cfg.presets_path = dir.join("models-preset.ini");
        cfg.models_dirs = vec![dir];
    }
    cfg.models_dirs.extend(args.extra_models_dir);
    let state = AppState::new(cfg);
    state.spawn_watchdog();
    let client = Client(build_router(state.clone()));
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180., 780.])
            .with_min_inner_size([800., 570.])
            .with_app_id("raptorllm")
            .with_icon(ui::icon()),
        ..Default::default()
    };
    let desktop_state = state.clone();
    let result = eframe::run_native(
        "RaptorLLM",
        options,
        Box::new(move |cc| {
            ui::theme(&cc.egui_ctx);
            Ok(Box::new(Desktop::new(
                client,
                desktop_state,
                cc.egui_ctx.clone(),
                args.smoke_report,
                args.smoke_model,
            )))
        }),
    );
    runtime.block_on(state.shutdown());
    if let Err(err) = result {
        let _ = rfd::MessageDialog::new()
            .set_title("RaptorLLM")
            .set_description(format!("Cannot open the desktop window. {err}"))
            .show();
        anyhow::bail!("{err}");
    }
    Ok(())
}

const MINT: Color32 = Color32::from_rgb(126, 235, 220);
const MUTED: Color32 = Color32::from_rgb(174, 199, 211);
const INK: Color32 = Color32::from_rgb(10, 18, 27);
const LILAC: Color32 = Color32::from_rgb(202, 186, 255);
fn txt(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}
fn list(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn loaded(model: &Value) -> bool {
    matches!(txt(&model["residency"]), "active_gpu" | "co_resident")
}
fn size(v: &Value) -> String {
    match v.as_f64() {
        Some(n) if n >= 1e9 => format!("{:.2} GB", n / 1e9),
        Some(n) if n >= 1e6 => format!("{:.1} MB", n / 1e6),
        Some(n) if n >= 1e3 => format!("{:.1} KB", n / 1e3),
        Some(n) => format!("{n:.0} B"),
        None => "—".into(),
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Page {
    Chat,
    Library,
    Hub,
    Downloads,
    Activity,
    Settings,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Job {
    Status,
    Prepare,
    Queue,
    Enqueue,
    Destination,
    History,
    Chat,
    Save,
    Search,
    Files,
    Drive,
    DriveCheck,
    Traces,
    Profile,
    Update,
    Issues,
    Estimate,
}
enum Event {
    Delta(u64, Value),
    Prepared(String, Intent, Result<Option<ocak_server::LoadConflict>, String>),
    Done(u64, Job, Result<Value, String>),
}

struct Desktop {
    ctx: egui::Context,
    client: Client,
    state: std::sync::Arc<AppState>,
    switch: Option<switch::Switch>,
    send: mpsc::Sender<Event>,
    receive: mpsc::Receiver<Event>,
    generation: u64,
    jobs: Vec<(Job, JoinHandle<()>)>,
    next_poll: Instant,
    page: Page,
    sidebar: bool,
    error: String,
    notice: String,
    status: Value,
    queue: Value,
    chat: chat::Chat,
    library: library::Library,
    selected: String,
    traces: runs::History,
    profile: Value,
    sharing: sharing::Sharing,
    idle: Option<u64>,
    gpu: String,
    report: Option<PathBuf>,
    smoke_model: Option<String>,
    smoke_step: u8,
    smoke_result: Value,
}

impl Desktop {
    fn new(
        client: Client,
        state: std::sync::Arc<AppState>,
        ctx: egui::Context,
        report: Option<PathBuf>,
        smoke_model: Option<String>,
    ) -> Self {
        let (send, receive) = mpsc::channel();
        let mut app = Self {
            ctx,
            client,
            state,
            switch: None,
            send,
            receive,
            generation: 0,
            jobs: vec![],
            next_poll: Instant::now(),
            page: Page::Chat,
            sidebar: true,
            error: String::new(),
            notice: String::new(),
            status: Value::Null,
            queue: Value::Null,
            chat: Default::default(),
            library: Default::default(),
            selected: String::new(),
            traces: Default::default(),
            profile: Value::Null,
            sharing: Default::default(),
            idle: None,
            gpu: "auto".into(),
            report,
            smoke_model,
            smoke_step: 0,
            smoke_result: json!({}),
        };
        app.get(Job::History, "chats");
        app
    }
    fn busy(&self, j: Job) -> bool {
        self.jobs.iter().any(|(k, _)| *k == j)
    }
    fn request(&mut self, job: Job, method: &'static str, path: String, body: Value, revision: Option<String>) {
        if self.busy(job) {
            return;
        }
        if !matches!(job, Job::Status | Job::Queue | Job::History | Job::Issues) {
            self.error.clear();
            self.notice.clear();
        }
        let (client, send, ctx) = (self.client.clone(), self.send.clone(), self.ctx.clone());
        let generation = self.generation;
        let task = tokio::spawn(async move {
            let result = client
                .dispatch(method, &path, body, revision.as_deref(), |v| {
                    let _ = send.send(Event::Delta(generation, v));
                    ctx.request_repaint();
                })
                .await
                .map_err(|e| e.to_string());
            let _ = send.send(Event::Done(generation, job, result));
            ctx.request_repaint();
        });
        self.jobs.push((job, task));
    }
    fn get(&mut self, j: Job, p: &str) {
        self.request(j, "GET", format!("ocak/{p}"), Value::Null, None);
    }
    fn post(&mut self, j: Job, p: &str, data: Value) {
        self.request(j, "POST", format!("ocak/{p}"), data, None);
    }
    fn events(&mut self) {
        while let Ok(event) = self.receive.try_recv() {
            let Event::Done(generation, job, result) = event else {
                if let Event::Prepared(model, intent, result) = event {
                    self.prepared(model, intent, result);
                } else if let Event::Delta(generation, chunk) = event {
                    if generation != self.generation {
                        continue;
                    }
                    self.chat.delta(&chunk);
                }
                continue;
            };
            if job == Job::Chat && generation != self.generation {
                continue;
            }
            self.jobs.retain(|(j, _)| *j != job);
            let result = match result {
                Ok(v) => v,
                Err(e) => {
                    self.error = e;
                    if job == Job::Chat {
                        self.chat.failed();
                    }
                    continue;
                }
            };
            match job {
                Job::Prepare => unreachable!(),
                Job::Status => {
                    if self.idle.is_none() {
                        self.idle = result["sleep_idle_seconds"].as_u64();
                        self.gpu = result["selected_gpu"].as_str().unwrap_or("auto").to_owned();
                    }
                    let models = list(&result["models"]);
                    if !models.iter().any(|m| m["id"] == self.selected) {
                        self.selected = models
                            .iter()
                            .find(|m| m["is_mmproj"] != true && list(&m["modalities"]).iter().any(|v| v == "text"))
                            .map(|m| txt(&m["id"]).to_owned())
                            .unwrap_or_default();
                    }
                    self.status = result;
                }
                Job::Queue => self.queue = result,
                Job::Enqueue => {
                    if self.page == Page::Hub {
                        self.page = Page::Downloads;
                    }
                    self.next_poll = Instant::now();
                }
                Job::Destination => {
                    self.notice = "Download folder updated.".into();
                    self.next_poll = Instant::now();
                    self.refresh_reviewed_files();
                }
                Job::History => self.chat.history = result,
                Job::Save => {
                    self.chat.revision = result["revision"].as_u64().unwrap_or_default();
                    self.get(Job::History, "chats");
                }
                Job::Chat => {
                    self.save_chat();
                    self.next_poll = Instant::now();
                }
                Job::Search => self.library.results = result,
                Job::Files => self.library.files = result,
                Job::Drive => {
                    if result["unloaded"] == true {
                        self.notice = "Drive setting saved. The model was unloaded.".into();
                    }
                    self.library.drive = result;
                    self.library.checked_packs = false;
                    self.next_poll = Instant::now();
                }
                Job::DriveCheck => {
                    self.library.drive = result;
                    self.library.checked_packs = true;
                }
                Job::Issues => self.library.issues = result,
                Job::Traces => self.traces.replace(result),
                Job::Profile => self.profile = result,
                Job::Estimate => self.chat.estimate = result,
                Job::Update => {
                    self.notice = "Changes applied".into();
                    self.next_poll = Instant::now();
                    self.get(Job::History, "chats");
                    self.get(Job::Issues, "folders/library");
                }
            }
        }
        if Instant::now() >= self.next_poll {
            self.get(Job::Status, "status");
            self.get(Job::Queue, "hf/downloads");
            self.next_poll = Instant::now() + Duration::from_secs(2);
        }
        self.ctx
            .request_repaint_after(self.next_poll.saturating_duration_since(Instant::now()));
    }

    // Run the ordinary UI actions in order, including generation and the unload check.
    fn smoke(&mut self) {
        if self.report.is_none() {
            return;
        }
        self.ctx.request_repaint_after(Duration::from_millis(100));
        let id = self.smoke_model.clone().unwrap_or_default();
        let active = &self.status["active"];
        if self.error.is_empty() {
            match self.smoke_step {
                0 if !self.status.is_null() && !self.queue.is_null() => {
                    if id.is_empty() {
                        self.smoke_step = 5;
                    } else if list(&self.status["models"]).iter().any(|m| m["id"] == id) {
                        self.selected = id.clone();
                        self.post(Job::Update, &format!("models/{}/load", escape(&id)), json!({}));
                        self.smoke_step = 1;
                    } else {
                        self.error = "Requested test model missing".into();
                    }
                }
                1 if !self.busy(Job::Update) && active["id"] == id => {
                    self.smoke_result["backend"] = active["backend"].clone();
                    self.chat.input = "Reply with just the word hello.".into();
                    let settings = self.chat.generation(&id);
                    settings.limit = Some(96);
                    settings.thinking = Some(false);
                    self.submit();
                    self.smoke_step = 2;
                }
                2 if self.can_switch_chat() => {
                    self.smoke_result["reply"] = json!(self.chat.answer());
                    self.post(Job::Update, &format!("models/{}/sleep", escape(&id)), json!({}));
                    self.smoke_step = 3;
                }
                3 if !self.busy(Job::Update) && active.is_null() => {
                    self.smoke_result["unloaded"] = json!(true);
                    self.smoke_step = 5;
                }
                _ => {}
            }
        }
        if self.smoke_step == 5 || !self.error.is_empty() {
            self.smoke_result["error"] = json!(self.error);
            self.smoke_result["version"] = json!(ocak_engine::release_version());
            if let Some(p) = self.report.take() {
                let _ = std::fs::write(p, self.smoke_result.to_string());
            }
            self.ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        for (_, job) in &self.jobs {
            job.abort();
        }
    }
}

#[test]
fn desktop_context_default_and_override() {
    assert_eq!(Args::parse_from(["RaptorLLM"]).max_ctx, 250_000);
    assert_eq!(Args::parse_from(["RaptorLLM", "--max-ctx", "8192"]).max_ctx, 8192);
}
