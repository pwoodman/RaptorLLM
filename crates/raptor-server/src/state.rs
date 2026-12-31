//! Shared server state: model catalog, residency (VRAM governor), loaded engines and bridges.
use crate::*;
use raptor_engine::{EngineOptions, NativeEngine};
use raptor_federation::{hip_probe, HipProbe, LlamaBridgeHandle, ManagedLlamaBridge, MergenBridge, StrataBridge};
use raptor_gguf::catalog::{is_speech_arch, scan_with_issues, CatalogEntry, ScanIssue};
use raptor_gguf::preset::Presets;
use raptor_sysfs::{
    cpu_info, host_memory, Admission, CpuInfo, GpuDevice, GpuTelemetry, HostMemory, ModelResidencyState, VramBudgetConfig, VramGovernor,
};
use raptor_tok::template::resolve_template;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

mod admission;
pub use admission::{LoadChoice, LoadConflict};

// A cross-folder draft must identify the complete model family, version
// and size. Never choose between ambiguous candidates or scan outside the
// configured catalog. Local companions keep their existing precedence.
fn catalog_dflash<'a>(model: &CatalogEntry, catalog: &'a [CatalogEntry]) -> Option<&'a CatalogEntry> {
    if model.is_mmproj || model.is_speech() {
        return None;
    }
    let stem = model.path.file_stem()?.to_str()?.to_ascii_lowercase();
    let width = model.embedding_length?;
    let mut found = None;
    for file in catalog
        .iter()
        .filter(|f| f.is_mmproj && f.arch == "dflash" && f.embedding_length == Some(width))
    {
        let Some(filename) = file.path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let name = filename.to_ascii_lowercase();
        if file.path.parent() == model.path.parent() {
            if raptor_engine::dflash::drafter_fits(&name, &stem) {
                return None;
            }
            continue;
        }
        let Some(base) = name.strip_prefix("dflash-") else { continue };
        let Some((family, _)) = base.match_indices('-').find(|(i, _)| {
            let suffix = &base[i + 1..];
            ["int4-", "int8-", "q4_", "q5_", "q6_", "q8_", "bf16", "f16"]
                .iter()
                .any(|q| suffix.starts_with(q))
        }) else {
            continue;
        };
        let family = &base[..family];
        if family.is_empty() || !stem.strip_prefix(family).is_some_and(|s| s.is_empty() || s.starts_with('-')) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(file);
    }
    found
}

const ESTIMATED_GPU_BYTES: u64 = 12 << 30;

fn selected_device<'a>(
    devices: &'a [raptor_engine::GpuDeviceInfo],
    selector: Option<&str>,
    backend: BackendKind,
) -> Option<&'a raptor_engine::GpuDeviceInfo> {
    if backend != BackendKind::Vulkan {
        return None;
    }
    let index = raptor_engine::resolve_gpu_index(devices, selector).ok()?;
    devices.iter().find(|device| device.index == index)
}

fn gpu_budget(device: Option<&raptor_engine::GpuDeviceInfo>, telemetry: Option<GpuTelemetry>, host_available: u64) -> (u64, bool) {
    if let (Some(device), Some(t)) = (device, telemetry) {
        if device.vendor_id == 0x1002 && device.integrated && t.is_apu() && t.vram_total_bytes > 0 {
            let total = t.effective_total_bytes();
            return (if host_available > 0 { total.min(host_available) } else { total }, false);
        }
    }
    match device.map(|d| d.vram_bytes).filter(|&bytes| bytes > 0) {
        Some(bytes) => (bytes, false),
        None => (ESTIMATED_GPU_BYTES, true),
    }
}

fn report_estimated_budget(estimated: bool) {
    if estimated {
        tracing::warn!("selected GPU capacity unavailable; simultaneous model admission requires an explicit unload");
    }
}

fn gpu_candidate(backend: BackendKind, bridge: bool) -> bool {
    bridge || backend != BackendKind::CpuAvx2
}

fn validate_gpu_selector(
    devices: &[raptor_engine::GpuDeviceInfo],
    selector: Option<&str>,
    backend: BackendKind,
    validate_hip: impl FnOnce(Option<&str>) -> Result<(), String>,
) -> Result<(), String> {
    match backend {
        BackendKind::Hip => validate_hip(selector)?,
        BackendKind::Vulkan if selector.is_some() || !devices.is_empty() => {
            raptor_engine::resolve_gpu_index(devices, selector)?;
        }
        BackendKind::CpuAvx2 if !devices.is_empty() => {
            raptor_engine::resolve_gpu_index(devices, selector)?;
        }
        _ => {}
    }
    Ok(())
}

fn planned_evictions(
    g: &VramGovernor,
    id: &str,
    bytes: u64,
    unknown: bool,
    native: bool,
    cpu_only: &[String],
) -> Result<Vec<String>, String> {
    if unknown {
        if g.snapshot().iter().any(|m| {
            m.id != id
                && !cpu_only.contains(&m.id)
                && matches!(
                    m.state,
                    ModelResidencyState::Loading | ModelResidencyState::ActiveGpu | ModelResidencyState::CoResident
                )
        }) {
            return Err("GPU capacity is unavailable. Unload the other model explicitly, then retry.".into());
        }
        return Ok(Vec::new());
    }
    Ok(match g.plan(bytes) {
        Admission::Fits => Vec::new(),
        Admission::EvictFirst(v) => v,
        Admission::TooLarge if native => g
            .snapshot()
            .into_iter()
            .filter(|m| m.state == ModelResidencyState::CoResident)
            .map(|m| m.id)
            .collect(),
        Admission::TooLarge => Vec::new(),
    })
}

fn selected_sysfs_device(device: Option<&raptor_engine::GpuDeviceInfo>) -> Option<GpuDevice> {
    device
        .filter(|d| d.vendor_id == 0x1002)
        .and_then(|d| d.pci_bdf)
        .and_then(raptor_sysfs::amdgpu::discover_amd_gpu_by_pci)
}

#[derive(Default)]
struct DeviceTelemetryCache {
    selected_sysfs: Option<GpuDevice>,
    sample: Option<(Instant, Option<GpuTelemetry>, HostMemory, CpuInfo)>,
    capacity_unknown: bool,
}

impl DeviceTelemetryCache {
    fn switch_device(&mut self, selected_sysfs: Option<GpuDevice>) {
        self.selected_sysfs = selected_sysfs;
        self.sample = None;
    }
}

pub(crate) struct ActiveNative {
    pub(crate) id: String,
    pub(crate) engine: NativeEngine,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelProgress {
    pub id: String,
    pub operation: &'static str,
    pub stage: Option<&'static str>,
    pub layers_done: usize,
    pub layers_total: usize,
}

type ProgressHandle = std::sync::Mutex<ModelProgress>;

/// Retain collision history across folder removal and restart. A stale ID
/// must never start addressing a different model when a library is detached.
fn server_catalog(dirs: &[std::path::PathBuf], base: Option<&std::path::PathBuf>) -> (Vec<CatalogEntry>, Vec<ScanIssue>) {
    use sha2::{Digest, Sha256};
    let (mut models, mut issues) = scan_with_issues(dirs);
    let file = base.map(|b| b.join(".raptor-model-ids.json"));
    let mut owners: HashMap<String, String> = file
        .as_ref()
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let mut dirty = false;
    let mut keys = Vec::new();
    for m in &models {
        let path = std::fs::canonicalize(&m.path).unwrap_or_else(|_| m.path.clone());
        let key = format!("{:x}", Sha256::digest(path.as_os_str().as_encoded_bytes()));
        let owner = owners.entry(m.id.to_lowercase()).or_insert_with(|| {
            dirty = true;
            key.clone()
        });
        if !owner.is_empty() && owner != &key {
            owner.clear();
            dirty = true;
        }
        keys.push(key);
    }
    let mut used: std::collections::HashSet<_> = models.iter().map(|m| m.id.to_lowercase()).collect();
    for (m, key) in models.iter_mut().zip(keys) {
        if owners[&m.id.to_lowercase()].is_empty() {
            m.id.push_str(&format!("~{}", &key[..16]));
            while !used.insert(m.id.to_lowercase()) {
                m.id.push('~');
            }
        }
    }
    if dirty {
        if let Some(path) = file {
            let tmp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
            if let Err(e) = std::fs::write(&tmp, serde_json::to_vec(&owners).unwrap()).and_then(|_| std::fs::rename(&tmp, &path)) {
                let _ = std::fs::remove_file(tmp);
                issues.push(ScanIssue {
                    path,
                    reason: format!("Could not persist local model IDs: {e}"),
                });
            }
        }
    }
    (models, issues)
}

pub struct AppState {
    pub profile_warnings: Vec<String>,
    pub(crate) drive_lock: Mutex<()>,
    pub(crate) sharing: Mutex<Option<crate::sharing::Session>>,
    pub(crate) traces: Arc<crate::telemetry::History>,
    pub cfg: ServerConfig,
    pub(crate) folders: std::sync::RwLock<crate::folders::Folders>,
    /// The models found in the models directories (replaced by `rescan` after a download).
    catalog: std::sync::RwLock<Arc<Vec<CatalogEntry>>>,
    pub(crate) scan_issues: std::sync::RwLock<Vec<ScanIssue>>,
    pub(crate) scan_lock: std::sync::Mutex<()>,
    pub presets: Presets,
    pub(crate) contexts: std::sync::RwLock<crate::contexts::Contexts>,
    /// Legacy startup snapshot; current telemetry follows the selected device instead.
    pub gpu: Option<GpuDevice>,
    pub vk_devices: Vec<raptor_engine::GpuDeviceInfo>,
    pub hip: HipProbe,
    pub strata: StrataBridge,
    pub mergen: MergenBridge,
    pub llama_bridge: ManagedLlamaBridge,
    pub(crate) governor: Mutex<VramGovernor>,
    pub(crate) load_lock: Mutex<()>,
    // Loads and sleeps are serialized by load_lock. A weak handle clears on every exit
    // (including errors) without making status readers wait for the engine.
    model_progress: std::sync::Mutex<std::sync::Weak<ProgressHandle>>,
    pub(crate) native: Mutex<Option<ActiveNative>>,
    parked: std::sync::Mutex<HashMap<String, ActiveNative>>,
    pub(crate) asr: Mutex<Option<(String, raptor_engine::audio::asr::AsrEngine)>>,
    /// Loaded Qwen3-VL vision encoder, keyed by the decoder model it belongs to.
    pub(crate) vision: Mutex<Option<(String, Arc<raptor_engine::vision::VisionEncoder>)>>,
    /// Hugging Face downloads started from the web UI.
    pub(crate) downloads: crate::hf::Downloads,
    /// Gemma 4 audio encoder of the model last asked for audio (Vulkan conformer on E2B / E4B, else CPU).
    pub(crate) audio: Mutex<Option<(String, Arc<raptor_engine::audio::gemma::AudioEncoder>)>>,
    /// Recent encoder outputs by image content, so a multi-turn chat does not re-encode the same picture.
    pub(crate) vision_cache: std::sync::Mutex<Vec<(String, Arc<raptor_engine::vision::VisionEmbeds>)>>,
    /// Loaded native model: (id, template family, multi-slot, template opens `<think>` only on
    /// an explicit `enable_thinking: true`).
    pub(crate) active_meta: std::sync::RwLock<Option<(String, raptor_tok::TemplateFamily, bool, bool)>>,
    /// Effective context window of the loaded native model (0 = none), readable without waiting
    /// for the engine lock that the batcher holds during generation.
    /// The loaded model's own Jinja chat template when its family is `TemplateFamily::Jinja`.
    /// Chat template data of every model that was loaded, by model id, kept after the model is unloaded. A request
    /// renders its prompt from the template of the model it asked for, not of whichever model is resident when it
    /// gets to render (another request can swap models in between).
    active_revision: std::sync::RwLock<(String, std::sync::Weak<raptor_tok::Tokenizer>)>,
    pub(crate) templates: std::sync::RwLock<HashMap<String, ModelTemplate>>,
    pub(crate) active_max_ctx: AtomicU64,
    pub(crate) batcher: Arc<batch::BatchCoordinator>,
    pub(crate) bridges: Mutex<HashMap<String, LlamaBridgeHandle>>,
    pub(crate) next_bridge_port: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub kv_radix_hits_total: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub requests_total: AtomicU64,
    /// Memoized `vision_mmproj` results per model id (probing opens GGUFs; cleared by `rescan`).
    vision_mmproj_cache: std::sync::Mutex<std::collections::HashMap<String, Option<std::path::PathBuf>>>,
    /// Memoized "the projector has an audio encoder" per model id (see `modalities`).
    audio_cache: std::sync::Mutex<std::collections::HashMap<String, bool>>,
    telemetry_cache: std::sync::Mutex<DeviceTelemetryCache>,
    /// Last engine status read while the engine was idle, served while a generation holds it.
    active_status_cache: std::sync::Mutex<Option<ActiveEngineStatus>>,
}

/// What a request needs from a model's chat template: the family, the Jinja template (when the family is Jinja), and
/// whether the template opens a `<think>` block on request.
#[derive(Clone)]
pub(crate) struct ModelTemplate {
    pub(crate) jinja: Option<std::sync::Arc<raptor_tok::template::JinjaTemplate>>,
    pub(crate) opens_think: bool,
    pub(crate) tool_dialect: Option<crate::tools::ToolDialect>,
    /// The context length the model was last loaded with (the engine clamps it to the free VRAM).
    pub(crate) max_ctx: usize,
}

pub(crate) fn resolve_for(
    tok: &raptor_tok::Tokenizer,
) -> (
    raptor_tok::TemplateFamily,
    Option<std::sync::Arc<raptor_tok::template::JinjaTemplate>>,
) {
    let text = |id: Option<u32>| id.and_then(|i| tok.token_text(i)).unwrap_or("").to_string();
    resolve_template(tok.chat_template(), &text(tok.bos()), &text(tok.eos()), tok.add_bos())
}

/// Cache key of one image for one model and size limit.
fn image_key(model: &str, max_tokens: usize, bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(model.as_bytes());
    h.update(max_tokens.to_le_bytes());
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// The per-model draft-model choice from the preset keys `draft-model` / `draft-tokens`.
///
/// `value`: `None` (key absent: use the environment), `none` / `off` (no draft), a path to a GGUF
/// (relative paths are tried against the models directories), or the id of a catalog model.
/// A draft that cannot be found, or that is the model itself, is switched off with a log message.
pub(crate) fn resolve_draft_choice(
    value: Option<&str>,
    tokens: Option<&str>,
    target: &CatalogEntry,
    catalog: &[CatalogEntry],
    models_dirs: &[std::path::PathBuf],
) -> raptor_engine::DraftChoice {
    use raptor_engine::DraftChoice;
    let Some(v) = value.map(str::trim) else {
        return DraftChoice::FromEnv;
    };
    if v.is_empty() || v.eq_ignore_ascii_case("none") || v.eq_ignore_ascii_case("off") {
        return DraftChoice::Off;
    }
    let as_path = std::path::PathBuf::from(v);
    let path = if as_path.is_file() {
        Some(as_path)
    } else {
        models_dirs.iter().map(|d| d.join(v)).find(|p| p.is_file()).or_else(|| {
            let q = v.trim_end_matches(".gguf");
            catalog
                .iter()
                .find(|e| !e.is_mmproj && (e.id == q || e.id.eq_ignore_ascii_case(q)))
                .map(|e| e.path.clone())
        })
    };
    match path {
        Some(p) if p == target.path => {
            tracing::warn!(model = %target.id, "draft-model is the model itself: draft disabled");
            DraftChoice::Off
        }
        Some(p) => DraftChoice::Model {
            path: p,
            tokens: tokens.and_then(|t| t.trim().parse::<usize>().ok()),
        },
        None => {
            tracing::warn!(model = %target.id, draft = %v, "draft-model not found: draft disabled");
            DraftChoice::Off
        }
    }
}

pub(crate) fn engine_kind_for(e: &CatalogEntry) -> &'static str {
    if raptor_engine::is_native_arch(&e.arch) || is_speech_arch(&e.arch) {
        "native-vulkan"
    } else {
        "bridge-llama"
    }
}

const IDLE_FILE: &str = ".raptorllm-idle-seconds";
pub(crate) const MAX_IDLE_SECONDS: u64 = 86_400;

impl AppState {
    /// The vision projector of a decoder that the native engine serves with image input (`native_vision` on, a
    /// projector of the model's family, see `probe_vision_mmproj`: `qwen3vl_merger` for Qwen3-VL / Qwen4, `gemma4v` /
    /// `gemma4uv` for Gemma 4, `gemma3` for Gemma 3, `muse-glimmer[-1.5]` for Muse Glimmer; not the ASR model).
    pub(crate) fn vision_mmproj(&self, e: &CatalogEntry) -> Option<std::path::PathBuf> {
        if !self.cfg.native_vision
            || !matches!(e.arch.as_str(), "qwen3vl" | "qwen4exp" | "gemma3" | "gemma4" | "muse-glimmer")
            || e.is_mmproj
            || e.id.to_lowercase().contains("asr")
        {
            return None;
        }
        if let Some(hit) = self.vision_mmproj_cache.lock().unwrap_or_else(|p| p.into_inner()).get(&e.id) {
            return hit.clone();
        }
        let found = self.probe_vision_mmproj(e);
        self.vision_mmproj_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(e.id.clone(), found.clone());
        found
    }

    /// The projector for `e`: one of its family that ends in its embedding width, from the model's own folder, else from
    /// any models folder (e.g. a shared `gemma-mmproj/`), the closest file name first.
    fn probe_vision_mmproj(&self, e: &CatalogEntry) -> Option<std::path::PathBuf> {
        let dir = e.path.parent()?;
        // The projector must end in this model's embedding width (several Qwen-VL projectors can share a folder).
        let width = raptor_gguf::GgufFile::open(&e.path)
            .ok()
            .and_then(|g| g.arch_u64("embedding_length"));
        let catalog = self.catalog();
        let mut cands: Vec<&CatalogEntry> = catalog
            .iter()
            .filter(|m| m.is_mmproj && m.arch == "clip")
            .filter(|m| {
                raptor_gguf::GgufFile::open(&m.path).ok().is_some_and(|g| {
                    let ty = g.get_str("clip.vision.projector_type").or_else(|| g.get_str("clip.projector_type"));
                    let family = match e.arch.as_str() {
                        "gemma4" => matches!(ty, Some("gemma4v" | "gemma4uv")),
                        "gemma3" => ty == Some("gemma3"),
                        "muse-glimmer" => matches!(ty, Some("muse-glimmer" | "muse-glimmer-1.5")),
                        _ => ty == Some("qwen3vl_merger"),
                    };
                    family && width.is_none_or(|w| g.get_u64("clip.vision.projection_dim").is_none_or(|d| d == w))
                })
            })
            .collect();
        // Same folder first, then the most file-name words in common with the model, then the validated F16.
        let words = |s: &str| -> Vec<String> {
            s.to_lowercase()
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter(|w| !w.is_empty() && *w != "mmproj")
                .map(str::to_string)
                .collect()
        };
        let model_words = words(&e.id);
        let common = |m: &CatalogEntry| words(&m.id).iter().filter(|w| model_words.contains(w)).count();
        cands.sort_by_key(|m| {
            (
                m.path.parent() != Some(dir),
                std::cmp::Reverse(common(m)),
                !m.id.to_lowercase().contains("f16"),
            )
        });
        cands.first().map(|m| m.path.clone())
    }

    /// What a chat model accepts: text, plus images when it has a vision projector and audio when that projector
    /// carries an audio encoder (Gemma 4 E2B / E4B / 12B).
    pub(crate) fn modalities(&self, e: &CatalogEntry) -> Vec<&'static str> {
        if e.is_mmproj {
            return Vec::new();
        }
        if e.is_speech() {
            return vec!["audio"];
        }
        let mut out = vec!["text"];
        if let Some(mmproj) = self.vision_mmproj(e) {
            out.push("image");
            let cached = self.audio_cache.lock().unwrap_or_else(|p| p.into_inner()).get(&e.id).copied();
            let audio = cached.unwrap_or_else(|| {
                let has = raptor_gguf::GgufFile::open(&mmproj)
                    .ok()
                    .is_some_and(|g| raptor_engine::audio::gemma::GemmaAudioEncoder::kind_of(&g).is_some());
                self.audio_cache.lock().unwrap_or_else(|p| p.into_inner()).insert(e.id.clone(), has);
                has
            });
            if audio {
                out.push("audio");
            }
        }
        out
    }

    pub(crate) fn engine_kind(&self, e: &CatalogEntry) -> &'static str {
        if self.vision_mmproj(e).is_some() {
            "native-vulkan"
        } else {
            engine_kind_for(e)
        }
    }

    async fn ensure_vision(
        &self,
        entry: &CatalogEntry,
        mmproj: &std::path::Path,
    ) -> Result<Arc<raptor_engine::vision::VisionEncoder>, String> {
        {
            let slot = self.vision.lock().await;
            if let Some((id, enc)) = slot.as_ref() {
                if *id == entry.id {
                    return Ok(Arc::clone(enc));
                }
            }
        }
        // Loading the encoder allocates device memory: serialize with model loads and sleeps.
        let _load_guard = self.load_lock.lock().await;
        let mut slot = self.vision.lock().await;
        if let Some((id, enc)) = slot.as_ref() {
            if *id == entry.id {
                return Ok(Arc::clone(enc));
            }
        }
        if let Some(old) = slot.take() {
            // Dropping a GPU encoder tears down a device: keep that off the async workers.
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        let path = mmproj.to_path_buf();
        // RAPTOR_VISION_CPU=1 forces the CPU reference encoder (diagnostic: compare against the Vulkan one).
        let gpu = self.cfg.backend != BackendKind::CpuAvx2 && std::env::var_os("RAPTOR_VISION_CPU").is_none();
        let enc = tokio::task::spawn_blocking(move || raptor_engine::vision::VisionEncoder::load(&path, gpu))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("vision encoder load failed: {e}"))?;
        let enc = Arc::new(enc);
        *slot = Some((entry.id.clone(), Arc::clone(&enc)));
        Ok(enc)
    }

    /// The audio encoder in `mmproj` (Gemma 4 E2B / E4B / 12B), None when the projector has none.
    async fn ensure_audio(
        &self,
        entry: &CatalogEntry,
        mmproj: &std::path::Path,
    ) -> Result<Option<Arc<raptor_engine::audio::gemma::AudioEncoder>>, String> {
        {
            let slot = self.audio.lock().await;
            if let Some((id, enc)) = slot.as_ref() {
                if *id == entry.id {
                    return Ok(Some(Arc::clone(enc)));
                }
            }
        }
        // Loading the GPU encoder allocates device memory: serialize with model loads and sleeps.
        let _load_guard = self.load_lock.lock().await;
        let mut slot = self.audio.lock().await;
        if let Some((id, enc)) = slot.as_ref() {
            if *id == entry.id {
                return Ok(Some(Arc::clone(enc)));
            }
        }
        if let Some(old) = slot.take() {
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
        }
        let path = mmproj.to_path_buf();
        // RAPTOR_VISION_CPU=1 forces the CPU reference encoders (diagnostic).
        let gpu = self.cfg.backend != BackendKind::CpuAvx2 && std::env::var_os("RAPTOR_VISION_CPU").is_none();
        let enc = tokio::task::spawn_blocking(move || {
            raptor_engine::audio::gemma::AudioEncoder::load(&path, gpu).map_err(|e| format!("audio encoder load failed: {e}"))
        })
        .await
        .map_err(|e| e.to_string())??;
        let Some(enc) = enc else { return Ok(None) };
        let enc = Arc::new(enc);
        *slot = Some((entry.id.clone(), Arc::clone(&enc)));
        Ok(Some(enc))
    }

    /// Decodes the images and audio clips of a chat request and runs the vision / audio encoder on each. The error carries the HTTP
    /// status: 400 for something the client sent, 500 for a failing model.
    pub(crate) async fn prepare_images(
        &self,
        entry: &CatalogEntry,
        messages: &[serde_json::Value],
        tool_results_first: bool,
    ) -> Result<Vec<Arc<raptor_engine::vision::VisionEmbeds>>, (axum::http::StatusCode, String)> {
        use axum::http::StatusCode;
        let Some(mmproj) = self.vision_mmproj(entry) else {
            return Err((StatusCode::BAD_REQUEST, crate::routes::IMAGE_UNSUPPORTED.to_string()));
        };
        let sources = crate::vision::extract_media(messages, tool_results_first).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        use crate::vision::Media;
        let enc = if sources.iter().any(|m| matches!(m, Media::Image(_))) {
            Some(
                self.ensure_vision(entry, &mmproj)
                    .await
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?,
            )
        } else {
            None
        };
        let audio_enc = if sources.iter().any(|m| matches!(m, Media::Audio(_))) {
            match self.ensure_audio(entry, &mmproj).await {
                Ok(Some(a)) => Some(a),
                Ok(None) => return Err((StatusCode::BAD_REQUEST, "this model takes no audio input".to_string())),
                Err(e) => return Err((StatusCode::INTERNAL_SERVER_ERROR, e)),
            }
        } else {
            None
        };
        let max_tokens = self.cfg.vision_max_tokens;
        let keys: Vec<String> = sources.iter().map(|m| image_key(&entry.id, max_tokens, m.bytes())).collect();
        let mut found: Vec<Option<Arc<raptor_engine::vision::VisionEmbeds>>> = {
            let c = self.vision_cache.lock().unwrap_or_else(|e| e.into_inner());
            keys.iter()
                .map(|k| c.iter().find(|(ck, _)| ck == k).map(|(_, v)| Arc::clone(v)))
                .collect()
        };
        let todo: Vec<(usize, Media)> = sources.into_iter().enumerate().filter(|(i, _)| found[*i].is_none()).collect();
        if !todo.is_empty() {
            let lost = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let lost_in = Arc::clone(&lost);
            let encoded: Result<Vec<(usize, Arc<raptor_engine::vision::VisionEmbeds>)>, (StatusCode, String)> =
                tokio::task::spawn_blocking(move || {
                    todo.iter()
                        .map(|(i, media)| {
                            let bytes = match media {
                                Media::Image(b) => b,
                                Media::Audio(b) => {
                                    let pcm = crate::vision::decode_audio(b).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
                                    let a = audio_enc.as_ref().expect("audio encoder");
                                    return a
                                        .encode(&pcm)
                                        .map(|e| (*i, Arc::new(e)))
                                        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
                                }
                            };
                            let enc = enc.as_ref().expect("vision encoder");
                            let (rgb, w, h) = crate::vision::decode_rgb(bytes).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
                            let (chw, ph, pw) = enc
                                .preprocess(&rgb, w, h, max_tokens)
                                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                            enc.encode(&chw, ph, pw).map(|e| (*i, Arc::new(e))).map_err(|e| {
                                if e.is_device_lost() {
                                    lost_in.store(true, Ordering::Relaxed);
                                }
                                (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
                            })
                        })
                        .collect::<Result<Vec<_>, (StatusCode, String)>>()
                })
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            if lost.load(Ordering::Relaxed) {
                // The encoder's device is dead: drop it so the next image request loads a fresh one.
                tracing::error!(model = %entry.id, "GPU device lost in the vision encoder; it reloads on the next image request");
                if let Some(old) = self.vision.lock().await.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                }
            }
            let encoded = encoded?;
            let mut c = self.vision_cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, emb) in encoded {
                found[i] = Some(Arc::clone(&emb));
                c.retain(|(k, _)| *k != keys[i]);
                c.push((keys[i].clone(), emb));
            }
            // A few recent pictures are enough for a conversation; embeddings of big images are tens of MB.
            while c.len() > 4 {
                c.remove(0);
            }
        }
        Ok(found.into_iter().flatten().collect())
    }

    /// Stops all llama-server bridge processes (called on shutdown: `AppState` itself is kept
    /// alive by background tasks, so the handles' `Drop` would never run).
    pub async fn shutdown(&self) {
        self.stop_sharing().await;
        let handles: Vec<_> = self.bridges.lock().await.drain().map(|(_, h)| h).collect();
        let traces = self.traces.clone();
        let _ = tokio::task::spawn_blocking(move || {
            if let Err(err) = traces.flush() {
                tracing::warn!(%err, "could not flush inference history on shutdown");
            }
            for mut h in handles {
                h.stop();
            }
        })
        .await;
    }

    pub fn new(mut cfg: ServerConfig) -> Arc<Self> {
        let profile_warnings = cfg
            .models_dirs
            .first()
            .map(|root| crate::legacy::migrate_profile(root))
            .unwrap_or_default();
        let folders = crate::folders::Folders::read(&cfg.models_dirs);
        let dirs = folders.dirs(&cfg.models_dirs);
        for root in &dirs {
            crate::hf::recover_library(root);
        }
        let (catalog, issues) = server_catalog(&dirs, cfg.models_dirs.first());
        let presets = Presets::load(&cfg.presets_path);
        let vk_devices = raptor_engine::list_gpu_devices();
        let selector = raptor_engine::preferred_gpu();
        let selected = selected_device(&vk_devices, selector.as_deref(), cfg.backend);
        let gpu = selected_sysfs_device(selected);
        let telemetry = gpu.as_ref().map(GpuDevice::telemetry);
        let (vram_total, estimated) = gpu_budget(selected, telemetry, host_memory().available_bytes);
        report_estimated_budget(estimated);
        if cfg.sleep_idle_seconds == 0 {
            cfg.sleep_idle_seconds = cfg
                .models_dirs
                .first()
                .and_then(|base| std::fs::read_to_string(base.join(IDLE_FILE)).ok())
                .and_then(|s| s.trim().parse().ok())
                .filter(|secs| *secs <= MAX_IDLE_SECONDS)
                .or_else(|| presets.defaults.get("sleep-idle-seconds").and_then(|s| s.parse().ok()))
                .unwrap_or(raptor_sysfs::governor::DEFAULT_SLEEP_IDLE_SECONDS);
        }
        let gov = VramGovernor::new(VramBudgetConfig {
            vram_total_bytes: vram_total,
            compositor_headroom_bytes: 900 * 1024 * 1024,
            sleep_idle_seconds: cfg.sleep_idle_seconds,
        });
        let st = Arc::new(Self {
            profile_warnings,
            drive_lock: Mutex::new(()),
            sharing: Mutex::new(None),
            contexts: std::sync::RwLock::new(crate::contexts::Contexts::read(cfg.models_dirs.first())),
            traces: crate::telemetry::History::open(cfg.history_dir.clone(), &dirs),
            cfg,
            folders: std::sync::RwLock::new(folders),
            catalog: std::sync::RwLock::new(Arc::new(catalog)),
            scan_issues: std::sync::RwLock::new(issues),
            scan_lock: std::sync::Mutex::new(()),
            presets,
            gpu: gpu.clone(),
            vk_devices,
            hip: hip_probe(),
            strata: StrataBridge::probe(),
            mergen: MergenBridge::default(),
            llama_bridge: ManagedLlamaBridge::default(),
            governor: Mutex::new(gov),
            load_lock: Mutex::new(()),
            model_progress: Default::default(),
            native: Mutex::new(None),
            parked: Default::default(),
            asr: Mutex::new(None),
            vision: Mutex::new(None),
            audio: Mutex::new(None),
            downloads: Default::default(),
            vision_cache: std::sync::Mutex::new(Vec::new()),
            active_meta: std::sync::RwLock::new(None),
            active_revision: Default::default(),
            templates: std::sync::RwLock::new(HashMap::new()),
            active_max_ctx: AtomicU64::new(0),
            batcher: Arc::new(batch::BatchCoordinator::new()),
            bridges: Mutex::new(HashMap::new()),
            next_bridge_port: AtomicU64::new(39100),
            tokens_generated_total: AtomicU64::new(0),
            kv_radix_hits_total: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            requests_total: AtomicU64::new(0),
            vision_mmproj_cache: std::sync::Mutex::new(Default::default()),
            audio_cache: std::sync::Mutex::new(Default::default()),
            telemetry_cache: std::sync::Mutex::new(DeviceTelemetryCache {
                selected_sysfs: gpu,
                sample: None,
                capacity_unknown: estimated,
            }),
            active_status_cache: std::sync::Mutex::new(None),
        });
        crate::hf::restore(&st);
        st
    }

    pub fn spawn_watchdog(self: &Arc<Self>) {
        let st = Arc::clone(self);
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_secs(1));
            loop {
                iv.tick().await;
                let idle = st.governor.lock().await.idle_candidates(Instant::now());
                for id in idle {
                    let _load_guard = st.load_lock.lock().await;
                    // A new turn, reload or settings change may have invalidated this candidate.
                    if !st.governor.lock().await.idle_candidates(Instant::now()).contains(&id) {
                        continue;
                    }
                    // `last_used` is refreshed when a request is admitted and when a generation
                    // ends, so a reply running longer than the idle timeout looks idle. The
                    // batcher holds the engine lock for the whole generation: a busy engine is
                    // not idle, so restart its timer instead of unloading it right after the
                    // reply (which cost the next turn a full reload and the prefix cache).
                    let loaded = st.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
                    if loaded.as_deref() == Some(id.as_str()) && st.native.try_lock().is_err() {
                        st.governor.lock().await.touch(&id, Instant::now());
                        continue;
                    }
                    tracing::info!(model = %id, "idle timeout reached -> WarmSleep (releasing GPU)");
                    st.sleep_model_locked(&id).await;
                }
            }
        });
    }

    /// A snapshot of the model catalog.
    pub fn catalog(&self) -> Arc<Vec<CatalogEntry>> {
        Arc::clone(&self.catalog.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// Scans the models directories again (after a download) and forgets the per-model projector lookups.
    pub fn rescan(&self) -> usize {
        let _scan = self.scan_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (fresh, issues) = server_catalog(&self.model_dirs(), self.cfg.models_dirs.first());
        *self.scan_issues.write().unwrap_or_else(|e| e.into_inner()) = issues;
        let n = fresh.len();
        *self.catalog.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(fresh);
        self.vision_mmproj_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.audio_cache.lock().unwrap_or_else(|e| e.into_inner()).clear();
        n
    }

    pub(crate) fn current_entry(&self, entry: &CatalogEntry) -> bool {
        self.catalog()
            .iter()
            .any(|e| e.id == entry.id && e.path == entry.path && e.revision == entry.revision)
            && raptor_gguf::digest::model_revision(&entry.path).is_ok_and(|r| r == entry.revision)
    }

    pub(crate) fn ambiguous(&self, id: &str) -> bool {
        self.catalog()
            .iter()
            .filter(|e| e.id.rsplit_once('~').is_some_and(|(name, _)| name.eq_ignore_ascii_case(id)))
            .count()
            > 1
    }

    pub fn find_model(&self, id: &str) -> Option<CatalogEntry> {
        let clean = id.strip_suffix(".gguf").unwrap_or(id);
        let catalog = self.catalog();
        if let Some(exact) = catalog
            .iter()
            .find(|e| e.id.eq_ignore_ascii_case(clean) || e.path.as_os_str() == id)
        {
            return Some(exact.clone());
        }
        if clean.trim().is_empty() || self.ambiguous(clean) {
            return None;
        }
        let query = clean.to_lowercase();
        let mut matches = catalog.iter().filter(|e| !e.is_mmproj && e.id.to_lowercase().contains(&query));
        let first = matches.next()?;
        matches.next().is_none().then(|| first.clone())
    }

    /// Puts `id` to warm sleep. Serialized with model loads; callers already holding `load_lock`
    /// (the `ensure_*` paths) use `sleep_model_locked` instead.
    pub async fn sleep_model(&self, id: &str) {
        let _load_guard = self.load_lock.lock().await;
        self.sleep_model_locked(id).await;
    }

    fn begin_progress(&self, id: &str, operation: &'static str) -> Arc<ProgressHandle> {
        let handle = Arc::new(std::sync::Mutex::new(ModelProgress {
            id: id.to_owned(),
            operation,
            stage: None,
            layers_done: 0,
            layers_total: 0,
        }));
        *self.model_progress.lock().unwrap() = Arc::downgrade(&handle);
        handle
    }

    pub(crate) async fn sleep_model_locked(&self, id: &str) {
        let progress = self.begin_progress(id, "unloading");
        let mut unloaded = false;
        {
            let mut nat = self.native.lock().await;
            let retiring = if nat.as_ref().is_some_and(|a| a.id == id) {
                *self.active_meta.write().unwrap() = None;
                *self.active_revision.write().unwrap() = Default::default();
                self.active_max_ctx.store(0, Ordering::Relaxed);
                *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
                nat.take()
            } else {
                self.parked.lock().unwrap().remove(id)
            };
            if let Some(mut a) = retiring {
                let progress = progress.clone();
                let _ = tokio::task::spawn_blocking(move || {
                    progress.lock().unwrap().stage = Some("clearing_cache");
                    a.engine.clear_kv();
                    progress.lock().unwrap().stage = Some("releasing_memory");
                    drop(a);
                })
                .await;
                unloaded = true;
            }
        }
        {
            let mut asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(id) {
                if let Some(old) = asr.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        {
            let mut aud = self.audio.lock().await;
            if aud.as_ref().map(|(aid, _)| aid.as_str()) == Some(id) {
                if let Some(old) = aud.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        {
            // A sleeping model must not keep its vision encoder's VRAM.
            let mut vis = self.vision.lock().await;
            if vis.as_ref().map(|(vid, _)| vid.as_str()) == Some(id) {
                if let Some(old) = vis.take() {
                    let _ = tokio::task::spawn_blocking(move || drop(old)).await;
                    unloaded = true;
                }
            }
        }
        if unloaded {
            // Return freed glibc per-thread arena pages to the OS after model teardown so
            // repeated model swaps do not retain multi-GB fragmented RSS.
            trim_glibc_heap().await;
        }
        let handle = self.bridges.lock().await.remove(id);
        if let Some(mut h) = handle {
            let _ = tokio::task::spawn_blocking(move || h.stop()).await;
        }
        let mut g = self.governor.lock().await;
        g.set_state(id, 0, ModelResidencyState::WarmSleep, Instant::now());
    }

    /// On an APU (unified memory), the usable budget fluctuates with other desktop apps' RAM usage.
    /// Refresh `vram_total_bytes` to `min(effective_total, host_available + resident)` before planning evictions.
    fn refresh_uma_budget(&self, g: &mut VramGovernor) {
        let selector = raptor_engine::preferred_gpu();
        let Some(device) = selected_device(&self.vk_devices, selector.as_deref(), self.cfg.backend) else {
            return;
        };
        let Some(t) = raptor_engine::selected_amd_telemetry(device) else {
            return;
        };
        if !device.integrated || !t.is_apu() || t.vram_total_bytes == 0 {
            return;
        }
        let host = raptor_sysfs::amdgpu::host_memory().available_bytes;
        if host > 0 {
            g.cfg.vram_total_bytes = t.effective_total_bytes().min(host.saturating_add(g.resident_bytes()));
        }
    }

    fn capacity_unknown(&self) -> bool {
        self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner()).capacity_unknown
    }

    async fn cpu_only_models(&self) -> Vec<String> {
        if self.cfg.backend != BackendKind::CpuAvx2 {
            return Vec::new();
        }
        let mut ids = Vec::new();
        if let Some((id, ..)) = self.active_meta.read().unwrap().as_ref() {
            ids.push(id.clone());
        }
        ids.extend(self.parked.lock().unwrap().keys().cloned());
        if let Some((id, _)) = self.asr.lock().await.as_ref() {
            ids.push(id.clone());
        }
        let bridges = self.bridges.lock().await;
        ids.retain(|id| !bridges.contains_key(id));
        ids
    }

    pub async fn ensure_asr(&self, entry: &CatalogEntry, mmproj: Option<&std::path::Path>) -> Result<(), String> {
        {
            let asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(entry.id.as_str()) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(());
            }
        }
        let _load_guard = self.load_lock.lock().await;
        self.ensure_asr_locked(entry, mmproj).await
    }

    async fn ensure_asr_locked(&self, entry: &CatalogEntry, mmproj: Option<&std::path::Path>) -> Result<(), String> {
        {
            let asr = self.asr.lock().await;
            if asr.as_ref().map(|(aid, _)| aid.as_str()) == Some(entry.id.as_str()) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(());
            }
        }
        let mm_size = mmproj.and_then(|p| std::fs::metadata(p).ok()).map_or(0, |m| m.len());
        let est = entry.size_bytes + mm_size + 512 * 1024 * 1024;
        let evict = {
            let mut g = self.governor.lock().await;
            self.refresh_uma_budget(&mut g);
            if !gpu_candidate(self.cfg.backend, false) {
                Vec::new()
            } else {
                planned_evictions(&g, &entry.id, est, self.capacity_unknown(), false, &[])?
            }
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        let old_asr = self.asr.lock().await.take();
        if let Some((old_id, old)) = old_asr {
            let _progress = self.begin_progress(&old_id, "unloading");
            // Drop off the async worker and release the old model's governor charge.
            let _ = tokio::task::spawn_blocking(move || drop(old)).await;
            self.governor
                .lock()
                .await
                .set_state(&old_id, 0, ModelResidencyState::WarmSleep, Instant::now());
        }
        let _progress = self.begin_progress(&entry.id, "loading");
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::Loading, Instant::now());
        let model_path = entry.path.clone();
        let mmproj_owned = mmproj.map(|p| p.to_path_buf());
        let backend = self.cfg.backend;
        let res =
            tokio::task::spawn_blocking(move || raptor_engine::audio::asr::AsrEngine::load(&model_path, mmproj_owned.as_deref(), backend))
                .await
                .map_err(|e| format!("join error: {e}"))
                .and_then(|r| r.map_err(|e| format!("ASR load failed: {e}")));
        let eng = match res {
            Ok(e) => e,
            Err(e) => {
                // Do not keep the estimate reserved for a model that never loaded.
                self.governor
                    .lock()
                    .await
                    .set_state(&entry.id, 0, ModelResidencyState::ColdCatalog, Instant::now());
                return Err(e);
            }
        };
        *self.asr.lock().await = Some((entry.id.clone(), eng));
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::ActiveGpu, Instant::now());
        Ok(())
    }

    /// Whether the loaded model `id`'s chat template opens a `<think>` block only when thinking
    /// is explicitly requested (Qwen3.5 style), so the prompt must do it for `enable_thinking: true`.
    pub(crate) fn template_opens_think(&self, id: &str) -> bool {
        self.templates.read().unwrap().get(id).is_some_and(|t| t.opens_think)
    }

    /// Whether model `id` reasons when a request does not say.
    pub(crate) fn thinks_by_default(&self, id: &str) -> bool {
        let templates = self.templates.read().unwrap();
        let jinja = templates.get(id).and_then(|t| t.jinja.as_ref());
        jinja.is_none_or(|j| j.thinks_by_default())
    }

    /// Tool-calling dialect of model `id`: template-detected dialect first, then architecture/family fallback.
    pub(crate) fn tool_dialect_for(&self, id: &str, fam: raptor_tok::TemplateFamily, arch: &str) -> crate::tools::ToolDialect {
        self.templates
            .read()
            .unwrap()
            .get(id)
            .and_then(|t| t.tool_dialect)
            .unwrap_or_else(|| crate::tools::ToolDialect::for_model(fam, arch))
    }

    /// The GPU device was lost (driver reset): drop the loaded engine so the next request reloads
    /// the model on a fresh device instead of failing forever. Called from the batcher thread.
    /// The context length `id` was last loaded with, or 0 when it never was. Per model, unlike `active_max_ctx`, which
    /// a request for another model can change between this model's load and its use.
    pub(crate) fn max_ctx_of(&self, id: &str) -> usize {
        self.templates.read().unwrap().get(id).map_or(0, |t| t.max_ctx)
    }

    pub(crate) fn forget_native_after_device_loss(&self, guard: &mut Option<ActiveNative>, id: &str) {
        tracing::error!(model = %id, "GPU device lost; unloading the model, it reloads on the next request");
        *guard = None;
        *self.active_meta.write().unwrap() = None;
        self.active_max_ctx.store(0, Ordering::Relaxed);
        self.governor
            .blocking_lock()
            .set_state(id, 0, ModelResidencyState::ColdCatalog, Instant::now());
    }

    /// Renders `msgs` with the loaded model's chat template.
    pub(crate) fn render_prompt(
        &self,
        model_id: &str,
        fam: raptor_tok::TemplateFamily,
        msgs: &[raptor_tok::ChatMessage],
        enable_thinking: bool,
    ) -> String {
        self.render_prompt_effort(model_id, fam, msgs, enable_thinking, None)
    }

    /// `render_prompt` with a `reasoning_effort` (`xhigh`/`high`/`low`/`off`) for templates that read one.
    pub(crate) fn render_prompt_effort(
        &self,
        model_id: &str,
        fam: raptor_tok::TemplateFamily,
        msgs: &[raptor_tok::ChatMessage],
        enable_thinking: bool,
        effort: Option<&str>,
    ) -> String {
        let jinja = self.templates.read().unwrap().get(model_id).and_then(|t| t.jinja.clone());
        raptor_tok::template::render_resolved_effort(fam, jinja.as_deref(), msgs, true, enable_thinking, effort)
    }

    /// Count with the exact tokenizer used for generation without taking the decode lock.
    pub(crate) async fn input_count(&self, entry: &CatalogEntry, text: String, special: bool) -> Option<usize> {
        let tokenizer = {
            let active = self.active_revision.read().ok()?;
            if active.0 != entry.revision {
                return None;
            }
            active.1.upgrade()?
        };
        tokio::task::spawn_blocking(move || tokenizer.encode(&text, true, special).len().max(1))
            .await
            .ok()
    }

    pub async fn ensure_native(&self, entry: &CatalogEntry) -> Result<(raptor_tok::TemplateFamily, bool), String> {
        if is_speech_arch(&entry.arch) {
            return Err(format!(
                "`{}` turns speech into text and cannot chat; send audio to /v1/audio/transcriptions",
                entry.id
            ));
        }
        if !self.current_entry(entry) {
            return Err("Model files changed. Rescan the library and retry.".into());
        }
        // Avoid the engine lock so concurrent requests can join the continuous batcher.
        let fast = self.active_meta.read().unwrap().clone();
        if let Some((id, fam, multi, _)) = fast {
            if id == entry.id && self.active_revision.read().unwrap().0 == entry.revision {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok((fam, multi));
            }
        }
        // Serialize model loads so two cold requests never double-load and OOM VRAM
        let _load_guard = self.load_lock.lock().await;
        self.ensure_native_locked(entry, false).await
    }

    fn engine_options(&self, entry: &CatalogEntry) -> EngineOptions {
        // Room for two full-length contexts on discrete/large-RAM hosts (prefix cache + concurrent slots).
        // On <= 16 GiB APUs, default to one full context (+ 16 pages) to avoid reserving ~1.4-2.6 GiB
        // of unified RAM upfront for a second unused context.
        let selector = raptor_engine::preferred_gpu();
        let low_ram_uma = selected_device(&self.vk_devices, selector.as_deref(), self.cfg.backend)
            .filter(|d| d.integrated)
            .and_then(raptor_engine::selected_amd_telemetry)
            .is_some_and(|t| t.is_apu())
            && raptor_sysfs::amdgpu::host_memory().total_bytes <= (16u64 << 30);
        let max_ctx = self.requested_context(entry);
        let default_kv_pages = if low_ram_uma {
            (max_ctx.div_ceil(16) + 16).max(256)
        } else {
            (max_ctx / 16 * 2).max(1024)
        };
        let kv_pages = self.cfg.kv_pages.unwrap_or(default_kv_pages);
        EngineOptions {
            backend: self.cfg.backend,
            max_ctx,
            kv_pages,
        }
    }

    fn draft_choice(&self, entry: &CatalogEntry) -> raptor_engine::DraftChoice {
        resolve_draft_choice(
            self.presets.get(&entry.id, "draft-model"),
            self.presets.get(&entry.id, "draft-tokens"),
            entry,
            &self.catalog(),
            &self.model_dirs(),
        )
    }

    async fn ensure_native_locked(&self, entry: &CatalogEntry, together: bool) -> Result<(raptor_tok::TemplateFamily, bool), String> {
        if !self.current_entry(entry) {
            return Err("Model changed while waiting for a load".into());
        }
        let cached = self.active_meta.read().unwrap().clone();
        if let Some((id, fam, multi, _)) = cached {
            if id == entry.id && self.active_revision.read().unwrap().0 == entry.revision {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok((fam, multi));
            }
        }
        let parked_matches = self
            .parked
            .lock()
            .unwrap()
            .get(&entry.id)
            .is_some_and(|other| other.engine.model_revision() == entry.revision);
        if parked_matches {
            let other = self.parked.lock().unwrap().remove(&entry.id).unwrap();
            return Ok(self.activate(entry, other.engine).await);
        }
        let unknown = gpu_candidate(self.cfg.backend, false) && self.capacity_unknown();
        if unknown {
            let g = self.governor.lock().await;
            planned_evictions(&g, &entry.id, 0, true, true, &[])?;
        }
        if self.parked.lock().unwrap().remove(&entry.id).is_some() {
            self.governor
                .lock()
                .await
                .set_state(&entry.id, 0, ModelResidencyState::ColdCatalog, Instant::now());
        }
        let draft = self.draft_choice(entry);
        let companion = catalog_dflash(entry, &self.catalog()).map(|f| f.path.clone());
        // A draft model takes VRAM of its own: count it when planning evictions.
        let draft_bytes = match &draft {
            raptor_engine::DraftChoice::Model { path, .. } => std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
            _ => 0,
        };
        let est = entry.size_bytes + draft_bytes + 512 * 1024 * 1024;
        if !together {
            let evict = {
                let mut g = self.governor.lock().await;
                self.refresh_uma_budget(&mut g);
                if !gpu_candidate(self.cfg.backend, false) {
                    Vec::new()
                } else {
                    planned_evictions(&g, &entry.id, est, unknown, true, &[])?
                }
            };
            for old in evict {
                self.sleep_model_locked(&old).await;
            }
            let old_id = self.native.lock().await.as_ref().map(|a| a.id.clone());
            if let Some(old) = old_id {
                self.sleep_model_locked(&old).await;
            }
        }
        let progress = self.begin_progress(&entry.id, "loading");
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::Loading, Instant::now());

        let path = entry.path.clone();
        let opts = self.engine_options(entry);
        let reporter = progress.clone();
        let drive_base = self.cfg.models_dirs.first().cloned();
        let drive_id = entry.id.clone();
        let res = tokio::task::spawn_blocking(move || {
            let mut engine = NativeEngine::load_with_companion(&path, opts, draft, companion.as_deref(), &|done, total| {
                let mut p = reporter.lock().unwrap();
                p.layers_done = done;
                p.layers_total = total;
            })?;
            if let Some(base) = drive_base.filter(|_| engine.raptor_status().is_some()) {
                if let Err(e) = crate::drive::apply(&mut engine, &base, &drive_id) {
                    tracing::warn!("Saved drafter skipped, using automatic mode: {e}");
                }
            }
            if let Some(drive) = engine.raptor_status() {
                eprintln!("{drive}");
            }
            Ok::<_, raptor_engine::EngineError>(engine)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r.map_err(|e| e.to_string()));
        let res = res.and_then(|eng| {
            if eng.model_revision() == entry.revision && self.current_entry(entry) {
                Ok(eng)
            } else {
                Err("Model changed during load".to_string())
            }
        });
        let eng = match res {
            Ok(e) => e,
            Err(e) => {
                // Do not keep the estimate reserved for a model that never loaded.
                self.governor
                    .lock()
                    .await
                    .set_state(&entry.id, 0, ModelResidencyState::ColdCatalog, Instant::now());
                return Err(e);
            }
        };
        Ok(self.activate(entry, eng).await)
    }

    async fn activate(&self, entry: &CatalogEntry, eng: NativeEngine) -> (raptor_tok::TemplateFamily, bool) {
        let mut native = self.native.lock().await;
        self.batcher.cancel_idle_timer();
        let mut governor = self.governor.lock().await;
        if let Some(previous) = native.take() {
            // The batcher owns one execution slot. Keep the entire other engine
            // (including its KV cache) alive without restarting its idle timer.
            governor.park(&previous.id);
            self.parked.lock().unwrap().insert(previous.id.clone(), previous);
        }
        let vram = eng.estimated_vram_bytes();
        let (fam, jinja) = resolve_for(&eng.tokenizer);
        let opens = raptor_tok::template::opens_think_on_request(eng.tokenizer.chat_template());
        let tool_dialect = crate::tools::ToolDialect::from_template(eng.tokenizer.chat_template());
        self.templates.write().unwrap().insert(
            entry.id.clone(),
            ModelTemplate {
                jinja,
                opens_think: opens,
                tool_dialect,
                max_ctx: eng.max_ctx(),
            },
        );
        let multi = eng.supports_multi_slot();
        self.active_max_ctx.store(eng.max_ctx() as u64, Ordering::Relaxed);
        *self.active_revision.write().unwrap() = (entry.revision.clone(), Arc::downgrade(&eng.tokenizer));
        self.cache_engine_status(&entry.id, &eng);
        *native = Some(ActiveNative {
            id: entry.id.clone(),
            engine: eng,
        });
        *self.active_meta.write().unwrap() = Some((entry.id.clone(), fam, multi, opens));
        governor.set_state(&entry.id, vram, ModelResidencyState::ActiveGpu, Instant::now());
        (fam, multi)
    }

    pub async fn ensure_bridge(&self, entry: &CatalogEntry) -> Result<String, String> {
        {
            let br = self.bridges.lock().await;
            if let Some(h) = br.get(&entry.id) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(h.base_addr());
            }
        }
        let _load_guard = self.load_lock.lock().await;
        self.ensure_bridge_locked(entry).await
    }

    async fn ensure_bridge_locked(&self, entry: &CatalogEntry) -> Result<String, String> {
        {
            let br = self.bridges.lock().await;
            if let Some(h) = br.get(&entry.id) {
                self.governor.lock().await.touch(&entry.id, Instant::now());
                return Ok(h.base_addr());
            }
        }
        let cpu_only = self.cpu_only_models().await;
        let est = entry.size_bytes + 512 * 1024 * 1024;
        let evict = {
            let mut g = self.governor.lock().await;
            self.refresh_uma_budget(&mut g);
            planned_evictions(&g, &entry.id, est, self.capacity_unknown(), false, &cpu_only)?
        };
        for old in evict {
            self.sleep_model_locked(&old).await;
        }
        let _progress = self.begin_progress(&entry.id, "loading");
        let catalog = self.catalog();
        let mmproj = entry.path.parent().and_then(|dir| {
            catalog
                .iter()
                .find(|c| c.is_mmproj && c.arch == "clip" && c.path.parent() == Some(dir))
                .map(|c| c.path.as_path())
        });
        let port = self.next_bridge_port.fetch_add(1, Ordering::Relaxed) as u16;
        let handle = self
            .llama_bridge
            .spawn_model(&entry.id, &entry.path, mmproj, &self.presets, port)
            .await?;
        let addr = handle.base_addr();
        self.bridges.lock().await.insert(entry.id.clone(), handle);
        self.governor
            .lock()
            .await
            .set_state(&entry.id, est, ModelResidencyState::ActiveGpu, Instant::now());
        Ok(addr)
    }

    pub(crate) fn companions<'a>(&self, model: &CatalogEntry, catalog: &'a [CatalogEntry]) -> Vec<&'a CatalogEntry> {
        if model.is_mmproj || model.is_speech() {
            return Vec::new();
        }
        let projector = self.vision_mmproj(model);
        let companion = catalog_dflash(model, catalog);
        let stem = model.path.file_stem().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
        let mtp = format!("mtp-{}.gguf", stem);
        catalog
            .iter()
            .filter(|file| {
                if !file.is_mmproj {
                    return false;
                }
                if projector.as_ref() == Some(&file.path) {
                    return true;
                }
                if file.path.parent() != model.path.parent() {
                    return companion.is_some_and(|d| d.path == file.path);
                }
                let name = file.path.file_name().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
                if file.arch == "dflash" {
                    return model.embedding_length.zip(file.embedding_length).is_none_or(|(a, b)| a == b)
                        && raptor_engine::dflash::drafter_fits(&name, &stem);
                }
                name == mtp
            })
            .collect()
    }

    pub async fn status_snapshot(&self) -> StatusSnapshot {
        let models: Vec<ModelStatus> = {
            let catalog = self.catalog();
            let kinds: Vec<&'static str> = catalog.iter().map(|e| self.engine_kind(e)).collect();
            let mods: Vec<Vec<&'static str>> = catalog.iter().map(|e| self.modalities(e)).collect();
            let g = self.governor.lock().await;
            catalog
                .iter()
                .zip(kinds)
                .zip(mods)
                .map(|((e, kind), modalities)| ModelStatus {
                    revision: e.revision.clone(),
                    parts: raptor_gguf::model_files(&e.path).len(),
                    path: (!self.cfg.allow_remote_host).then(|| e.path.to_string_lossy().into_owned()),
                    id: e.id.clone(),
                    arch: e.arch.clone(),
                    training_context: e.n_ctx_train,
                    requested_context: (kind == "native-vulkan").then(|| self.requested_context(e)),
                    context_override: self.contexts.read().unwrap().get(&e.id),
                    quant: e.quant_summary.clone(),
                    size_bytes: e.size_bytes,
                    sha256: e.sha256.clone(),
                    engine: kind.into(),
                    residency: g.state_of(&e.id),
                    is_mmproj: e.is_mmproj,
                    embedded_mtp: e.embedded_mtp,
                    companions: self.companions(e, &catalog).into_iter().map(|file| file.id.clone()).collect(),
                    modalities,
                })
                .collect()
        };
        let (gpu, host_memory, cpu, selected_gpu, gpu_devices) = {
            let mut guard = self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            let cached = guard
                .sample
                .as_ref()
                .and_then(|(ts, g, hm, ci)| (now.duration_since(*ts) < Duration::from_millis(400)).then_some((*g, *hm, *ci)));
            let (gpu, host_memory, cpu) = match cached {
                Some(hit) => hit,
                None => {
                    let g = guard
                        .selected_sysfs
                        .as_ref()
                        .map(GpuDevice::telemetry)
                        .filter(|t| t.vram_total_bytes > 0);
                    #[cfg(windows)]
                    let g = g.or_else(|| {
                        let selector = raptor_engine::preferred_gpu();
                        selected_device(&self.vk_devices, selector.as_deref(), self.cfg.backend)
                            .and_then(|_| crate::radeon::sample(&self.vk_devices))
                    });
                    let hm = host_memory();
                    let ci = cpu_info();
                    guard.sample = Some((now, g, hm, ci));
                    (g, hm, ci)
                }
            };
            let (selected_gpu, gpu_devices) = self.gpu_devices_status();
            (gpu, host_memory, cpu, selected_gpu, gpu_devices)
        };
        // The batcher holds the engine lock for a whole generation: never wait for it here (the
        // status endpoint would hang until the reply finished). Serve the last idle snapshot of
        // the same model with `generating: true` instead; pager counters may then be stale.
        let active = match self.native.try_lock() {
            Ok(guard) => {
                let fresh = guard.as_ref().map(|a| engine_status(&a.id, &a.engine));
                *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = fresh.clone();
                fresh
            }
            Err(_) => {
                let loaded = self.active_meta.read().unwrap().as_ref().map(|m| m.0.clone());
                let cached = self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()).clone();
                cached
                    .filter(|c| Some(&c.id) == loaded.as_ref())
                    .map(|c| ActiveEngineStatus { generating: true, ..c })
            }
        };
        let sleep_idle_seconds = self.governor.lock().await.cfg.sleep_idle_seconds;
        let serving = active.as_ref().map(|a| a.id.as_str()).or_else(|| {
            models
                .iter()
                .find(|m| m.engine == "bridge-llama" && m.residency == ModelResidencyState::ActiveGpu)
                .map(|m| m.id.as_str())
        });
        StatusSnapshot {
            engine_version: raptor_engine::release_version(),
            drive_version: raptor_engine::release_version(),
            drive_available: raptor_engine::raptor::available()
                && !self.cfg.allow_remote_host
                && self.cfg.backend == raptor_engine::BackendKind::Vulkan,
            model_progress: self.model_progress.lock().unwrap().upgrade().map(|p| p.lock().unwrap().clone()),
            telemetry: self.traces.summary(serving),
            unified_memory: gpu.is_some_and(|g| g.is_apu()),
            gpu,
            gpu_devices,
            selected_gpu,
            host_memory,
            cpu,
            hip: self.hip.clone(),
            tokens_generated_total: self.tokens_generated_total.load(Ordering::Relaxed),
            kv_radix_hits_total: self.kv_radix_hits_total.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            requests_total: self.requests_total.load(Ordering::Relaxed),
            batch_queue_len: self.batcher.queue_len(),
            sleep_idle_seconds,
            models,
            active,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub revision: String,
    pub parts: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub id: String,
    pub arch: String,
    pub training_context: u64,
    pub requested_context: Option<usize>,
    pub context_override: Option<usize>,
    pub quant: String,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub engine: String,
    pub residency: ModelResidencyState,
    pub is_mmproj: bool,
    pub embedded_mtp: bool,
    pub companions: Vec<String>,
    /// Inputs a chat model accepts (`text`, `image`, `audio`); empty for projector files.
    pub modalities: Vec<&'static str>,
}

/// Status of a loaded engine (taken while its lock is held).
pub(crate) fn engine_status(id: &str, e: &NativeEngine) -> ActiveEngineStatus {
    let st = e.pager_stats();
    let mut cache_layers = Vec::new();
    ActiveEngineStatus {
        raptor: e.raptor_status().cloned(),
        draft_memory: e.draft_memory(),
        id: id.to_string(),
        backend: e.backend_name().to_string(),
        kv_format: e.kv_format().to_string(),
        max_ctx: e.max_ctx(),
        kv_capacity: e.kv_capacity(),
        kv_pages: e.kv_pages(),
        pager_used_pages: e.kv_used_pages(),
        allocation: e.allocation(),
        load_id: e.load_profile.id,
        profile: e.load_profile.clone(),
        experts: e.cfg.moe.as_ref().map(|m| [m.n_used, m.n_expert]),
        estimated_vram_bytes: e.estimated_vram_bytes(),
        pager_hits: st.hits,
        pager_misses: st.misses,
        pager_evictions: st.evictions,
        pager_allocs: st.allocs,
        expert_cache: e.expert_cache_snapshot(&mut cache_layers).map(|t| ExpertCacheStatus {
            hits: t.hits,
            misses: t.misses,
            fill_bytes: t.fill_bytes,
        }),
        cache_layers,
        generating: false,
    }
}

impl AppState {
    /// Keep the large immutable layer list out of status polling and avoid waiting on inference.
    pub(crate) fn active_profile<T>(&self, read: impl FnOnce(&ActiveEngineStatus) -> T) -> Option<T> {
        let meta = self.active_meta.read().unwrap();
        let id = &meta.as_ref()?.0;
        let cache = self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.as_ref().filter(|s| &s.id == id).map(read)
    }

    /// Refreshes the status snapshot served while the engine is busy (call with the lock held).
    pub(crate) fn cache_engine_status(&self, id: &str, e: &NativeEngine) {
        *self.active_status_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(engine_status(id, e));
    }

    /// Save the timeout and start a fresh idle period. A saved zero disables idle sleep.
    pub(crate) async fn set_sleep_idle_seconds(&self, secs: u64) -> std::io::Result<()> {
        let mut g = self.governor.lock().await;
        if let Some(base) = self.cfg.models_dirs.first() {
            std::fs::create_dir_all(base)?;
            let tmp = base.join(format!(".idle-{}.tmp", uuid::Uuid::new_v4()));
            if let Err(e) = std::fs::write(&tmp, secs.to_string()).and_then(|_| std::fs::rename(&tmp, base.join(IDLE_FILE))) {
                let _ = std::fs::remove_file(tmp);
                return Err(e);
            }
        }
        g.cfg.sleep_idle_seconds = secs;
        let now = Instant::now();
        let active_ids: Vec<String> = g.snapshot().into_iter().map(|m| m.id).collect();
        for id in active_ids {
            g.touch(&id, now);
        }
        Ok(())
    }

    /// The memory a load would find: the resident native model is unloaded first, so what it holds (an estimate) counts
    /// as free, up to the selected card's memory less a desktop reserve. Reads the status snapshot: the engine itself
    /// is locked while it generates.
    pub(crate) fn free_mem_for_load(&self) -> raptor_engine::fit::FreeMem {
        let free = raptor_engine::fit::FreeMem::now(self.cfg.backend);
        let resident = self
            .active_status_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|a| a.estimated_vram_bytes);
        let Some(resident) = resident else { return free };
        let chosen = raptor_engine::resolve_gpu_index(&self.vk_devices, raptor_engine::preferred_gpu().as_deref()).ok();
        let total = self.vk_devices.iter().find(|d| Some(d.index) == chosen).map_or(0, |d| d.vram_bytes);
        free.released(resident, total.saturating_sub(768 << 20))
    }

    /// The memory this PC normally offers, for advice that outlives the moment: a game or a browser holding memory
    /// right now should not turn the recommendation into a tiny model. Also returns how much video memory other
    /// programs hold beyond the usual desktop, when it is enough to matter.
    pub(crate) fn usual_mem(&self) -> (raptor_engine::fit::FreeMem, Option<u64>) {
        let mut mem = self.free_mem_for_load();
        let host = raptor_sysfs::amdgpu::host_memory();
        mem.host = mem.host.map(|h| h.max(host.total_bytes / 10 * 7));
        let chosen = raptor_engine::resolve_gpu_index(&self.vk_devices, raptor_engine::preferred_gpu().as_deref()).ok();
        let card = self.vk_devices.iter().find(|d| Some(d.index) == chosen && d.discrete);
        let mut busy = None;
        if let (Some(card), Some(free)) = (card, mem.vram) {
            let usual = card.vram_bytes.saturating_sub(1 << 30);
            busy = Some(usual.saturating_sub(free)).filter(|b| *b > 1 << 30);
            mem.vram = Some(free.max(usual));
        }
        (mem, busy)
    }

    /// Returns `(selected_gpu_override, gpu_devices)` for status/settings responses.
    pub(crate) fn gpu_devices_status(&self) -> (Option<String>, Vec<GpuDeviceStatus>) {
        let sel = raptor_engine::preferred_gpu();
        let chosen = selected_device(&self.vk_devices, sel.as_deref(), self.cfg.backend).map(|d| d.index);
        let devs = self
            .vk_devices
            .iter()
            .map(|d| GpuDeviceStatus {
                index: d.index,
                name: d.name.clone(),
                vram_bytes: d.vram_bytes,
                discrete: d.discrete,
                selected: chosen == Some(d.index),
            })
            .collect();
        (sel, devs)
    }

    /// Updates the preferred GPU (`None` / `"auto"` = automatic). If a model is currently resident,
    /// unloads it so the next load initializes on the newly selected GPU. Returns `Ok(true)` if an
    /// active model was unloaded.
    pub(crate) async fn set_gpu(&self, selector: Option<String>) -> Result<bool, String> {
        self.set_gpu_with_validator(selector, raptor_engine::validate_hip_selector).await
    }

    async fn set_gpu_with_validator(
        &self,
        selector: Option<String>,
        validate_hip: impl FnOnce(Option<&str>) -> Result<(), String>,
    ) -> Result<bool, String> {
        let clean = selector
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        let _load_guard = self.load_lock.lock().await;
        let prev = raptor_engine::preferred_gpu();
        if prev == clean {
            return Ok(false);
        }
        validate_gpu_selector(&self.vk_devices, clean.as_deref(), self.cfg.backend, validate_hip)?;
        let mut unloaded = false;
        for id in self.residents().await {
            self.sleep_model_locked(&id).await;
            unloaded = true;
        }
        if self.vision.lock().await.take().is_some() {
            unloaded = true;
        }
        if self.audio.lock().await.take().is_some() {
            unloaded = true;
        }
        if self.asr.lock().await.take().is_some() {
            unloaded = true;
        }
        let selected = selected_device(&self.vk_devices, clean.as_deref(), self.cfg.backend);
        let sysfs = selected_sysfs_device(selected);
        let telemetry = sysfs.as_ref().map(GpuDevice::telemetry);
        let (vram_total, estimated) = gpu_budget(selected, telemetry, host_memory().available_bytes);
        let mut governor = self.governor.lock().await;
        let mut cache = self.telemetry_cache.lock().unwrap_or_else(|e| e.into_inner());
        raptor_engine::set_preferred_gpu(clean);
        governor.cfg.vram_total_bytes = vram_total;
        cache.switch_device(sysfs);
        cache.capacity_unknown = estimated;
        report_estimated_budget(estimated);
        Ok(unloaded)
    }
}

async fn trim_glibc_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    let _ = tokio::task::spawn_blocking(|| unsafe {
        libc::malloc_trim(0);
    })
    .await;
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveEngineStatus {
    pub raptor: Option<raptor_engine::raptor::Stats>,
    pub draft_memory: raptor_engine::engine::profile::DraftMemory,
    pub id: String,
    pub backend: String,
    pub kv_format: String,
    pub max_ctx: usize,
    /// Tokens the KV caches are allocated for now (they grow on demand up to `max_ctx`).
    pub kv_capacity: usize,
    pub kv_pages: usize,
    /// Allocated engine pager pages; excludes executor-owned contiguous KV.
    pub pager_used_pages: usize,
    pub allocation: raptor_engine::engine::Allocation,
    pub load_id: u64,
    /// Routed experts selected per token and total experts, when exposed by the architecture.
    pub experts: Option<[usize; 2]>,
    #[serde(skip)]
    pub(crate) profile: Arc<raptor_engine::engine::profile::LoadProfile>,
    #[serde(skip)]
    pub(crate) cache_layers: Vec<(usize, raptor_engine::expert_cache::CacheTotals)>,
    pub estimated_vram_bytes: u64,
    pub pager_hits: u64,
    pub pager_misses: u64,
    pub pager_evictions: u64,
    pub pager_allocs: u64,
    /// Routed-expert VRAM caches since load (MoE layers whose experts live in host memory); None without one.
    pub expert_cache: Option<ExpertCacheStatus>,
    /// The engine was busy generating; the other fields are the last idle snapshot.
    pub generating: bool,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ExpertCacheStatus {
    /// Expert lookups served from the VRAM cache.
    pub hits: u64,
    /// Lookups that copied the expert in from host memory.
    pub misses: u64,
    /// Bytes those copies moved (over PCIe on a discrete GPU).
    pub fill_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuDeviceStatus {
    pub index: usize,
    pub name: String,
    pub vram_bytes: u64,
    pub discrete: bool,
    pub selected: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusSnapshot {
    pub engine_version: &'static str,
    pub drive_version: &'static str,
    pub drive_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_progress: Option<ModelProgress>,
    pub telemetry: crate::telemetry::Summary,
    pub unified_memory: bool,
    pub gpu: Option<GpuTelemetry>,
    /// Eligible Vulkan 1.3+ compute devices detected at startup.
    pub gpu_devices: Vec<GpuDeviceStatus>,
    /// Active GPU selector override (`None` = auto).
    pub selected_gpu: Option<String>,
    pub host_memory: HostMemory,
    pub cpu: CpuInfo,
    pub hip: HipProbe,
    pub tokens_generated_total: u64,
    pub kv_radix_hits_total: u64,
    pub prompt_tokens_total: u64,
    pub requests_total: u64,
    pub batch_queue_len: usize,
    /// Current automatic idle-sleep timeout in seconds (`0` = disabled).
    pub sleep_idle_seconds: u64,
    pub models: Vec<ModelStatus>,
    /// Effective settings of the currently resident native model (after VRAM/RAM clamping).
    pub active: Option<ActiveEngineStatus>,
}

#[cfg(test)]
mod gpu_selection_tests {
    use super::*;

    fn device(index: usize, vendor_id: u32, integrated: bool, vram_bytes: u64) -> raptor_engine::GpuDeviceInfo {
        raptor_engine::GpuDeviceInfo {
            index,
            name: if vendor_id == 0x1002 { "AMD" } else { "NVIDIA" }.into(),
            vendor_id,
            subgroup_size: 32,
            vram_bytes,
            discrete: !integrated,
            integrated,
            vram_free: None,
            pci_bdf: Some([0, index as u32, 0, 0]),
        }
    }

    #[test]
    fn selected_inventory_and_budget_follow_device() {
        let devices = [device(0, 0x1002, true, 1 << 30), device(1, 0x10de, false, 24 << 30)];
        let nvidia = selected_device(&devices, None, BackendKind::Vulkan).unwrap();
        assert_eq!(nvidia.index, 1);
        let foreign = GpuTelemetry {
            vram_total_bytes: 1 << 30,
            gtt_total_bytes: 8 << 30,
            ..GpuTelemetry::default()
        };
        assert_eq!(gpu_budget(Some(nvidia), Some(foreign), 4 << 30), (24 << 30, false));
        let amd = selected_device(&devices, Some("0"), BackendKind::Vulkan).unwrap();
        assert_eq!(amd.index, 0);
        assert_eq!(gpu_budget(Some(amd), None, 4 << 30), (1 << 30, false));
        assert_eq!(gpu_budget(None, Some(foreign), 4 << 30), (ESTIMATED_GPU_BYTES, true));
        assert!(selected_device(&devices, Some("99"), BackendKind::Vulkan).is_none());
        assert!(selected_device(&devices, None, BackendKind::CpuAvx2).is_none());
        assert!(selected_device(&devices, None, BackendKind::Hip).is_none());
    }

    #[test]
    fn missing_capacity_is_an_estimate_not_zero_or_previous_card() {
        let unknown = device(0, 0x10de, false, 0);
        assert_eq!(gpu_budget(Some(&unknown), None, 0), (ESTIMATED_GPU_BYTES, true));
    }

    #[test]
    fn unknown_capacity_never_plans_eviction_or_sharing() {
        let gib = 1u64 << 30;
        let mut g = VramGovernor::new(VramBudgetConfig {
            vram_total_bytes: 12 * gib,
            compositor_headroom_bytes: 0,
            sleep_idle_seconds: 0,
        });
        assert_eq!(
            planned_evictions(&g, "second", 16 * gib, true, false, &[]).unwrap(),
            Vec::<String>::new()
        );
        for state in [
            ModelResidencyState::ActiveGpu,
            ModelResidencyState::CoResident,
            ModelResidencyState::Loading,
        ] {
            g.set_state("first", 4 * gib, state, Instant::now());
            let error = planned_evictions(&g, "second", 4 * gib, true, false, &[]).unwrap_err();
            assert!(error.contains("capacity is unavailable"));
            assert_eq!(g.state_of("first"), state);
            assert!(planned_evictions(&g, "first", 4 * gib, true, true, &[]).unwrap().is_empty());
        }
        g.set_state("first", 0, ModelResidencyState::WarmSleep, Instant::now());
        assert!(planned_evictions(&g, "second", 4 * gib, true, false, &[]).unwrap().is_empty());
        g.set_state("first", 4 * gib, ModelResidencyState::ActiveGpu, Instant::now());
        assert!(planned_evictions(&g, "second", 4 * gib, false, false, &[]).unwrap().is_empty());
        assert_eq!(planned_evictions(&g, "second", 9 * gib, false, false, &[]).unwrap(), vec!["first"]);
    }

    #[test]
    fn cpu_and_bridge_admission_remains_distinct_from_gpu_sharing() {
        let mut g = VramGovernor::new(VramBudgetConfig::default());
        let cpu = vec!["cpu-model".to_string()];
        g.set_state("cpu-model", 4 << 30, ModelResidencyState::ActiveGpu, Instant::now());
        assert!(gpu_candidate(BackendKind::CpuAvx2, true));
        assert!(planned_evictions(&g, "bridge", 4 << 30, true, false, &cpu).unwrap().is_empty());
        g.set_state("bridge", 4 << 30, ModelResidencyState::ActiveGpu, Instant::now());
        assert!(!gpu_candidate(BackendKind::CpuAvx2, false));
        assert!(planned_evictions(&g, "another-bridge", 4 << 30, true, false, &cpu).is_err());
        assert!(gpu_candidate(BackendKind::Vulkan, false));
        assert!(planned_evictions(&g, "gpu-model", 4 << 30, true, true, &[]).is_err());
    }

    #[test]
    fn empty_inventory_rejects_only_explicit_vulkan_selection() {
        fn no_hip(_: Option<&str>) -> Result<(), String> {
            panic!("unexpected HIP validation")
        }
        assert!(validate_gpu_selector(&[], Some("0"), BackendKind::Vulkan, no_hip).is_err());
        assert!(validate_gpu_selector(&[], None, BackendKind::Vulkan, no_hip).is_ok());
        assert!(validate_gpu_selector(&[], Some("0"), BackendKind::CpuAvx2, no_hip).is_ok());
        assert!(validate_gpu_selector(&[], Some("0"), BackendKind::Hip, |_| Ok(())).is_ok());
        assert!(validate_gpu_selector(&[], Some("99"), BackendKind::Hip, |_| Err("invalid HIP device".into())).is_err());
    }

    #[tokio::test]
    async fn failed_selector_switch_preserves_residents_and_budget() {
        let tmp = tempfile::tempdir().unwrap();
        for backend in [BackendKind::Hip, BackendKind::CpuAvx2] {
            let mut state = AppState::new(ServerConfig {
                backend,
                models_dirs: Vec::new(),
                presets_path: tmp.path().join("presets.ini"),
                ..ServerConfig::default()
            });
            Arc::get_mut(&mut state).unwrap().vk_devices = vec![device(0, 0x10de, false, 8 << 30)];
            let previous = raptor_engine::preferred_gpu();
            let invalid = if previous.as_deref() == Some("not-a-real-device") {
                "another-invalid-device"
            } else {
                "not-a-real-device"
            };
            {
                let mut governor = state.governor.lock().await;
                governor.cfg.vram_total_bytes = 12345;
                governor.set_state("resident", 42, ModelResidencyState::ActiveGpu, Instant::now());
            }
            {
                let mut cache = state.telemetry_cache.lock().unwrap();
                cache.capacity_unknown = true;
                cache.selected_sysfs = Some(GpuDevice {
                    card: "fixture".into(),
                    device_path: "fixture".into(),
                    vendor_id: 0x1002,
                    device_id: 1,
                    hwmon_path: None,
                });
                cache.sample = Some((
                    Instant::now(),
                    None,
                    HostMemory::default(),
                    CpuInfo {
                        avx2: false,
                        fma: false,
                        f16c: false,
                        logical_cpus: 1,
                    },
                ));
            }
            let result = state
                .set_gpu_with_validator(Some(invalid.into()), |_| {
                    assert_eq!(backend, BackendKind::Hip, "CPU must not validate via HIP");
                    Err("invalid HIP device".into())
                })
                .await;
            assert!(result.is_err());
            assert_eq!(raptor_engine::preferred_gpu(), previous);
            let governor = state.governor.lock().await;
            assert_eq!(governor.cfg.vram_total_bytes, 12345);
            assert_eq!(governor.state_of("resident"), ModelResidencyState::ActiveGpu);
            drop(governor);
            {
                let cache = state.telemetry_cache.lock().unwrap();
                assert!(cache.capacity_unknown);
                assert!(cache.sample.is_some());
                assert_eq!(cache.selected_sysfs.as_ref().map(|d| d.card.as_str()), Some("fixture"));
            }
            let unchanged = state
                .set_gpu_with_validator(previous.clone(), |_| panic!("same selection must not be validated"))
                .await;
            assert!(!unchanged.unwrap());
        }
    }

    #[test]
    fn device_switch_discards_old_sample() {
        let amd = GpuDevice {
            card: "fixture".into(),
            device_path: "fixture".into(),
            vendor_id: 0x1002,
            device_id: 1,
            hwmon_path: None,
        };
        let mut cache = DeviceTelemetryCache {
            selected_sysfs: Some(amd),
            sample: Some((
                Instant::now(),
                Some(GpuTelemetry::default()),
                HostMemory::default(),
                CpuInfo {
                    avx2: false,
                    fma: false,
                    f16c: false,
                    logical_cpus: 1,
                },
            )),
            capacity_unknown: false,
        };
        cache.switch_device(None);
        assert!(cache.selected_sysfs.is_none());
        assert!(cache.sample.is_none());
    }
}
