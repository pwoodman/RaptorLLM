#![cfg_attr(windows, windows_subsystem = "windows")]

mod about;
mod chat;
mod client;
mod drafts;
mod library;
mod markdown;
mod onboarding;
mod preferences;
mod runs;
mod sharing;
mod switch;
mod toast;
mod ui;
mod workflows;

use switch::Intent;

use clap::Parser;
use client::{escape, Client};
use eframe::egui::{self, Color32, RichText, Ui};
use raptor_server::{build_router, AppState, ServerConfig};
use serde_json::{json, Value};
use std::{
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};
use tokio::task::JoinHandle;

#[derive(Parser)]
#[command(name = "RaptorLLM", version = raptor_engine::release_version())]
#[command(long_version = concat!(env!("RAPTOR_BUILD"), " desktop"))]
struct Args {
    #[arg(long, env = "RAPTOR_MODELS_DIR")]
    models_dir: Option<PathBuf>,
    #[arg(long)]
    extra_models_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 250_000)]
    max_ctx: usize,
    #[arg(long, env = "RAPTOR_GPU")]
    gpu: Option<String>,
    /// Exercise the real window, then write a report and exit.
    #[arg(long, hide = true, requires = "models_dir")]
    smoke_report: Option<PathBuf>,
    #[arg(long, hide = true, requires = "smoke_report")]
    smoke_model: Option<String>,
}

fn main() -> anyhow::Result<()> {
    raptor_server::legacy::migrate_env();
    #[cfg(windows)]
    if std::env::var_os("HOME").is_none() {
        if let Some(home) = std::env::var_os("USERPROFILE") {
            std::env::set_var("HOME", home);
        }
    }
    let args = Args::parse();
    if std::env::var_os("RAPTOR_LLAMA_BACKEND").is_none() {
        std::env::set_var("RAPTOR_LLAMA_BACKEND", "auto");
    }
    if let Some(gpu) = &args.gpu {
        std::env::set_var("RAPTOR_GPU", gpu);
    }
    raptor_engine::configure_apu_defaults();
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
    Workflows,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Job {
    Status,
    Prepare,
    Queue,
    Enqueue,
    Destination,
    History,
    OpenChat,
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
    Starter,
}
enum Event {
    Delta(u64, Value),
    Prepared(String, Intent, Result<Option<raptor_server::LoadConflict>, String>),
    Done(u64, Job, Result<Value, String>),
}

struct Desktop {
    ctx: egui::Context,
    preferences: preferences::Preferences,
    preferences_store: Option<preferences::Store>,
    preferences_snapshot: String,
    preferences_changed: Option<Instant>,
    drafts_store: Option<drafts::Store>,
    drafts_snapshot: Vec<drafts::Draft>,
    drafts_changed: Option<Instant>,
    drafts_error: String,
    history_append: bool,
    welcome_open: bool,
    about: about::AboutState,
    onboarding: onboarding::Onboarding,
    command_palette: bool,
    toasts: toast::Toasts,
    workflows: workflows::Workflows,
    workflow_dispatch: Option<WorkflowDispatch>,
    benchmark: runs::Benchmark,
    client: Client,
    state: std::sync::Arc<AppState>,
    switch: Option<switch::Switch>,
    send: mpsc::Sender<Event>,
    receive: mpsc::Receiver<Event>,
    generation: u64,
    chat_control: Option<raptor_engine::RequestControl>,
    chat_stopping: bool,
    save_failed: bool,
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
    smoke_prefill_stop: Option<(Instant, raptor_engine::RequestControl, String)>,
}

enum DispatchOrigin {
    Workflow,
    Benchmark,
}

struct WorkflowDispatch {
    origin: DispatchOrigin,
    run_id: String,
    step_index: usize,
    model: String,
    previous_chat: chat::Chat,
    previous_model: String,
    result: Option<Result<String, String>>,
    trace_id: Option<String>,
}

impl Desktop {
    fn enqueue_isolated_prompt(
        &mut self,
        origin: DispatchOrigin,
        run_id: String,
        step_index: usize,
        model: String,
        text: String,
    ) -> Result<(), String> {
        if self.workflow_dispatch.is_some() || !self.can_switch_chat() || self.busy(Job::Update) {
            return Err("Another operation is in progress.".into());
        }
        if model.is_empty() || text.trim().is_empty() || !list(&self.status["models"]).iter().any(|item| item["id"] == model) {
            return Err("Select an installed model and enter a prompt.".into());
        }
        if self.drafts_store.is_none() {
            return Err("Draft storage is unavailable; the current draft was not changed.".into());
        }
        self.update_drafts();
        if self.drafts_changed.is_some() {
            self.save_drafts();
        }
        if !self.drafts_error.is_empty() {
            return Err("Could not save the current draft; the run was not started.".into());
        }
        let previous_chat = std::mem::take(&mut self.chat);
        self.chat.generation = previous_chat.generation.clone();
        if matches!(origin, DispatchOrigin::Benchmark) {
            self.chat.generation.insert(model.clone(), chat::Generation::benchmark());
        }
        self.chat.input = text;
        let previous_model = std::mem::replace(&mut self.selected, model.clone());
        self.workflow_dispatch = Some(WorkflowDispatch {
            origin,
            run_id,
            step_index,
            model,
            previous_chat,
            previous_model,
            result: None,
            trace_id: None,
        });
        self.submit();
        Ok(())
    }

    fn enqueue_workflow_prompt(&mut self, run_id: String, step_index: usize, model: String, text: String) -> Result<(), String> {
        self.enqueue_isolated_prompt(DispatchOrigin::Workflow, run_id, step_index, model, text)
    }

    fn enqueue_benchmark_prompt(&mut self, run_id: String, step_index: usize, model: String, text: String) -> Result<(), String> {
        self.enqueue_isolated_prompt(DispatchOrigin::Benchmark, run_id, step_index, model, text)
    }

    fn finish_isolated_prompt(&mut self, result: Result<String, String>) {
        let Some(run) = self.workflow_dispatch.take() else { return };
        self.chat = run.previous_chat;
        self.selected = run.previous_model;
        self.get(Job::History, "chats");
        match run.origin {
            DispatchOrigin::Workflow => self.workflows.complete(&run.run_id, run.step_index, result),
            DispatchOrigin::Benchmark => self.benchmark_completed(run.run_id, run.step_index, run.model, result, run.trace_id),
        }
    }

    fn pump_workflows(&mut self) {
        if self.workflow_dispatch.is_some() || !self.can_switch_chat() || self.busy(Job::Update) {
            return;
        }
        if let Some(submission) = self.workflows.next_submission() {
            if let Err(error) = self.enqueue_workflow_prompt(
                submission.run_id.clone(),
                submission.step_index,
                submission.model,
                submission.prompt,
            ) {
                self.workflows.complete(&submission.run_id, submission.step_index, Err(error));
            }
        }
    }

    fn save_drafts(&mut self) {
        if let Some(store) = &self.drafts_store {
            match store.save(self.drafts_snapshot.clone()) {
                Ok(()) => {
                    self.drafts_changed = None;
                    self.drafts_error.clear();
                }
                Err(error) => {
                    self.drafts_error = format!("Could not save drafts: {error:#}");
                    self.drafts_changed = Some(Instant::now());
                }
            }
        }
    }

    fn update_drafts(&mut self) {
        if self.drafts_store.is_none() || self.workflow_dispatch.is_some() {
            return;
        }
        let next = self.chat.durable_drafts(&self.selected);
        if next != self.drafts_snapshot {
            let cleared = self.drafts_snapshot.iter().any(|old| {
                !next.iter().any(|new| new.id == old.id)
                    || (!old.input.is_empty() && next.iter().any(|new| new.id == old.id && new.input.is_empty()))
            });
            self.drafts_snapshot = next;
            self.drafts_changed = Some(Instant::now());
            if cleared {
                self.save_drafts();
            }
        }
        if let Some(changed) = self.drafts_changed {
            let delay = Duration::from_millis(750);
            if changed.elapsed() >= delay {
                self.save_drafts();
            } else {
                self.ctx.request_repaint_after(delay - changed.elapsed());
            }
        }
    }

    fn save_preferences(&mut self) {
        if let Some(store) = &self.preferences_store {
            match store.save(&self.preferences) {
                Ok(()) => self.preferences_changed = None,
                Err(error) => {
                    self.error = format!("Could not save preferences: {error:#}");
                    self.preferences_changed = None;
                }
            }
        } else {
            self.preferences_changed = None;
        }
    }

    fn update_preferences(&mut self) {
        self.preferences.sidebar = self.sidebar;
        self.preferences.page = format!("{:?}", self.page);
        self.preferences.zoom = self.ctx.zoom_factor().clamp(0.7, 2.0);
        if let Some(rect) = self.ctx.input(|input| input.viewport().inner_rect) {
            let size = rect.size();
            if size.x.is_finite() && size.y.is_finite() && size.x >= 800. && size.y >= 570. && size.x <= 10000. && size.y <= 10000. {
                self.preferences.window_size = Some([size.x, size.y]);
            }
        }
        self.preferences.update_chat(self.workflow_dispatch.is_none().then_some(&self.chat));
        self.preferences.compare_pins = self.traces.pins();
        if let Ok(snapshot) = serde_json::to_string(&self.preferences) {
            if snapshot != self.preferences_snapshot {
                self.preferences_snapshot = snapshot;
                self.preferences_changed = Some(Instant::now());
            }
        }
        if let Some(changed) = self.preferences_changed {
            let delay = Duration::from_millis(750);
            if changed.elapsed() >= delay {
                self.save_preferences();
            } else {
                self.ctx.request_repaint_after(delay - changed.elapsed());
            }
        }
    }

    fn new(
        client: Client,
        state: std::sync::Arc<AppState>,
        ctx: egui::Context,
        report: Option<PathBuf>,
        smoke_model: Option<String>,
    ) -> Self {
        let (send, receive) = mpsc::channel();
        let (preferences_store, preferences, preferences_error) = match raptor_server::history_directory()
            .ok_or_else(|| anyhow::anyhow!("No desktop state directory is available."))
            .and_then(preferences::Store::open)
        {
            Ok((store, preferences)) => (Some(store), preferences, String::new()),
            Err(error) => (
                None,
                preferences::Preferences::default(),
                format!("Preferences unavailable: {error:#}"),
            ),
        };
        let welcome_open = !preferences.credits_seen;
        let preferences_snapshot = serde_json::to_string(&preferences).unwrap_or_default();
        let sidebar = preferences.sidebar;
        let page = match preferences.page.as_str() {
            "Library" => Page::Library,
            "Hub" => Page::Hub,
            "Downloads" => Page::Downloads,
            "Activity" => Page::Activity,
            "Settings" => Page::Settings,
            "Workflows" => Page::Workflows,
            _ => Page::Chat,
        };
        ctx.set_zoom_factor(preferences.zoom);
        ui::contrast(&ctx, preferences.high_contrast);
        if let Some([width, height]) = preferences.window_size {
            if width.is_finite() && height.is_finite() && (800. ..=10000.).contains(&width) && (570. ..=10000.).contains(&height) {
                ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(width, height)));
            }
        }
        let mut chat = chat::Chat::default();
        chat.generation = preferences.generation.clone();
        chat.recent_files = preferences
            .recent_files
            .iter()
            .filter(|path| chat::durable_recent(path))
            .take(12)
            .cloned()
            .collect();
        let mut traces = runs::History::default();
        traces.restore_pins(preferences.compare_pins.clone());
        let workflows = raptor_server::history_directory()
            .map(workflows::Workflows::open)
            .unwrap_or_else(workflows::Workflows::unavailable);
        let (drafts_store, restored_drafts, drafts_error) = match state
            .cfg
            .models_dirs
            .first()
            .ok_or_else(|| anyhow::anyhow!("No model profile directory is configured."))
            .and_then(|base| drafts::Store::open(base.join(".raptor-desktop-drafts")))
        {
            Ok((store, drafts)) => (Some(store), drafts, String::new()),
            Err(error) => (None, Vec::new(), format!("Drafts unavailable: {error:#}")),
        };
        chat.restore_drafts(restored_drafts.clone());
        let mut app = Self {
            ctx,
            preferences,
            preferences_store,
            preferences_snapshot,
            preferences_changed: None,
            drafts_store,
            drafts_snapshot: restored_drafts,
            drafts_changed: None,
            drafts_error,
            history_append: false,
            welcome_open,
            about: Default::default(),
            onboarding: Default::default(),
            command_palette: false,
            toasts: Default::default(),
            workflows,
            workflow_dispatch: None,
            benchmark: Default::default(),
            client,
            state,
            switch: None,
            send,
            receive,
            generation: 0,
            chat_control: None,
            chat_stopping: false,
            save_failed: false,
            jobs: vec![],
            next_poll: Instant::now(),
            page,
            sidebar,
            error: preferences_error,
            notice: String::new(),
            status: Value::Null,
            queue: Value::Null,
            chat,
            library: Default::default(),
            selected: String::new(),
            traces,
            profile: Value::Null,
            sharing: Default::default(),
            idle: None,
            gpu: "auto".into(),
            report,
            smoke_model,
            smoke_step: 0,
            smoke_result: json!({}),
            smoke_prefill_stop: None,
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
        let control = if job == Job::Chat {
            let mut control = raptor_engine::RequestControl::default();
            if self.report.is_some() && self.smoke_step == 3 {
                control = control.observe_prefill();
            }
            self.chat_control = Some(control.clone());
            self.chat_stopping = false;
            Some(control)
        } else {
            None
        };
        let task = tokio::spawn(async move {
            let result = client
                .dispatch_with_control(method, &path, body, revision.as_deref(), control, |v| {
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
        if j == Job::History && !self.busy(j) {
            self.history_append = p.starts_with("chats?before=");
        }
        self.request(j, "GET", format!("raptor/{p}"), Value::Null, None);
    }
    fn post(&mut self, j: Job, p: &str, data: Value) {
        self.request(j, "POST", format!("raptor/{p}"), data, None);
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
            let stopped = job == Job::Chat && self.chat_stopping;
            if job == Job::Chat {
                self.chat_control = None;
                self.chat_stopping = false;
            }
            if stopped {
                if let Some(run) = self.workflow_dispatch.as_mut() {
                    run.result = Some(Err("Generation cancelled.".into()));
                }
                if self.chat.has_partial_answer() {
                    self.save_chat();
                } else {
                    let retained = self.chat.failed();
                    if retained {
                        self.save_chat();
                    } else if self.workflow_dispatch.is_some() {
                        self.finish_isolated_prompt(Err("Generation cancelled.".into()));
                    }
                }
                self.chat.stats = "Stopped".into();
                continue;
            }
            let result = match result {
                Ok(v) => v,
                Err(e) => {
                    if job == Job::Save {
                        self.save_failed = true;
                    }
                    if job == Job::OpenChat {
                        self.chat.cancel_history_open();
                    }
                    if job == Job::Save && self.workflow_dispatch.is_some() {
                        if let Some(run) = self.workflow_dispatch.as_mut() {
                            run.result = Some(Err(format!("Could not save run: {e}")));
                        }
                    } else if job == Job::Chat && self.workflow_dispatch.is_some() {
                        if self.chat.has_partial_answer() {
                            if let Some(run) = self.workflow_dispatch.as_mut() {
                                run.result = Some(Err(e.clone()));
                            }
                            self.save_chat();
                        } else {
                            self.finish_isolated_prompt(Err(e.clone()));
                        }
                    } else if job == Job::Chat && (self.chat.has_partial_answer() || self.chat.failed()) {
                        self.save_chat();
                    }
                    self.error = e;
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
                    self.traces.sample_status(&result);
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
                Job::History => {
                    self.chat.history_page(result, self.history_append);
                }
                Job::OpenChat => self.finish_history_open(result),
                Job::Save => {
                    self.save_failed = false;
                    self.chat.revision = result["revision"].as_u64().unwrap_or_default();
                    if let Some(id) = result["id"].as_str() {
                        self.chat.saved_attachments(id);
                    }
                    if let Some(run) = self.workflow_dispatch.as_mut() {
                        let outcome = run.result.take().unwrap_or_else(|| Err("Missing generation result.".into()));
                        self.finish_isolated_prompt(outcome);
                    } else {
                        self.get(Job::History, "chats");
                    }
                }
                Job::Chat => {
                    if let Some(run) = self.workflow_dispatch.as_mut() {
                        let answer = self.chat.answer().to_owned();
                        run.trace_id = result["trace_id"].as_str().map(str::to_owned);
                        run.result = Some(if answer.is_empty() {
                            Err("The model returned no answer.".into())
                        } else {
                            Ok(answer)
                        });
                    }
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
                Job::Traces => {
                    self.traces.replace(result);
                    if self.traces.has_more() && self.page == Page::Activity {
                        let path = self.traces.next_request();
                        self.get(Job::Traces, &path);
                    }
                }
                Job::Profile => self.profile = result,
                Job::Estimate => self.chat.estimate = result,
                Job::Starter => self.onboarding.data = result,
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
            if self.page == Page::Activity {
                let path = self.traces.next_request();
                self.get(Job::Traces, &path);
            }
            self.next_poll = Instant::now() + Duration::from_secs(2);
        }
        self.ctx
            .request_repaint_after(self.next_poll.saturating_duration_since(Instant::now()));
    }

    fn stop_generation(&mut self) {
        if let Some(control) = &self.chat_control {
            control.cancel();
            self.chat_stopping = true;
        }
    }

    // Run the ordinary UI actions in order, including generation and the unload check.
    fn smoke(&mut self) {
        if self.report.is_none() {
            return;
        }
        self.ctx.request_repaint_after(Duration::from_millis(100));
        if self.smoke_result["stop_ack_ms"].is_null() && (self.chat_stopping || self.chat.stats == "Stopped") {
            if let Some((clicked, _, _)) = &self.smoke_prefill_stop {
                self.smoke_result["stop_ack_ms"] = json!(clicked.elapsed().as_secs_f64() * 1000.);
            }
        }
        let id = self.smoke_model.clone().unwrap_or_default();
        let active = &self.status["active"];
        if self.error.is_empty() {
            match self.smoke_step {
                0 if !self.status.is_null() && !self.queue.is_null() => {
                    if id.is_empty() {
                        self.smoke_step = 9;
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
                    self.smoke_result["model"] = active["id"].clone();
                    self.smoke_result["gpu_devices"] = self.status["gpu_devices"].clone();
                    self.chat.input = "Reply with just the word hello.".into();
                    let settings = self.chat.generation(&id);
                    settings.limit = Some(96);
                    settings.thinking = Some(false);
                    self.submit();
                    self.smoke_step = 2;
                }
                2 if self.can_switch_chat() => {
                    self.smoke_result["reply"] = json!(self.chat.answer());
                    self.chat.input = format!(
                        "{}\nIgnore the records. Reply with just the word COBALT.",
                        "Record data for the cancellation check.\n".repeat(1100)
                    );
                    self.smoke_step = 3;
                    self.submit();
                }
                3 => {
                    if let Some(control) = self.chat_control.clone().filter(|control| {
                        control
                            .prefill_timing()
                            .is_some_and(|timing| timing.started.is_some() && timing.drained.is_none())
                    }) {
                        let clicked = Instant::now();
                        self.stop_generation();
                        self.ctx.request_repaint();
                        self.smoke_prefill_stop = Some((clicked, control, self.chat.id().to_owned()));
                        self.smoke_step = 4;
                    } else if self.can_switch_chat() {
                        self.error = "Long request finished before Stop was exercised during prefill".into();
                    }
                }
                4 if self.can_switch_chat() => {
                    let (clicked, control, chat_id) = self.smoke_prefill_stop.take().expect("prefill Stop requested");
                    let timing = control.prefill_timing().expect("watched prefill");
                    let drained = timing.drained.filter(|&end| {
                        end >= clicked
                            && timing.started.is_some_and(|start| start <= clicked)
                            && self.chat.stats == "Stopped"
                            && self.chat.input.contains("Reply with just the word COBALT")
                            && chat_id == self.chat.id()
                    });
                    if let Some(drained) = drained {
                        self.smoke_result["prefill_drain_ms"] = json!(drained.duration_since(clicked).as_secs_f64() * 1000.);
                        self.smoke_result["retry_ready_ms"] = json!(clicked.elapsed().as_secs_f64() * 1000.);
                        self.submit();
                        self.smoke_step = 5;
                    } else {
                        self.error = "Stop did not interrupt prefill and restore the draft in the same chat".into();
                    }
                }
                5 if self.can_switch_chat() => {
                    self.smoke_result["retry_reply"] = json!(self.chat.answer());
                    self.smoke_result["retry_usage"] = json!(self.chat.last_usage());
                    self.chat.input = "Write a long numbered list about gardening with at least 80 items.".into();
                    self.submit();
                    self.smoke_step = 6;
                }
                6 if self.busy(Job::Chat) && !self.chat.answer().is_empty() => {
                    self.stop_generation();
                    self.smoke_step = 7;
                }
                6 if self.can_switch_chat() => {
                    self.error = "Long request finished before Stop was exercised during decode".into();
                }
                7 if self.can_switch_chat() => {
                    self.smoke_result["stopped_decode"] = json!(self.chat.stats == "Stopped" && self.chat.has_partial_answer());
                    self.post(Job::Update, &format!("models/{}/sleep", escape(&id)), json!({}));
                    self.smoke_step = 8;
                }
                8 if !self.busy(Job::Update) && active.is_null() => {
                    self.smoke_result["unloaded"] = json!(true);
                    self.smoke_step = 9;
                }
                _ => {}
            }
        }
        if self.smoke_step == 9 || !self.error.is_empty() {
            self.smoke_result["error"] = json!(self.error);
            self.smoke_result["version"] = json!(raptor_engine::release_version());
            if let Some(p) = self.report.take() {
                let _ = std::fs::write(p, self.smoke_result.to_string());
            }
            self.ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl Drop for Desktop {
    fn drop(&mut self) {
        self.update_drafts();
        if self.drafts_changed.is_some() {
            self.save_drafts();
        }
        if self.preferences_changed.is_some() {
            self.save_preferences();
        }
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
