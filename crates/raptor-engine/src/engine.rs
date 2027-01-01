#[cfg(feature = "blood")]
use crate::blood::pager::RadixPager;
use crate::config::ModelConfig;
use crate::cpu_exec::CpuExec;
use crate::exec::{EngineError, Executor, Out, SlotStep};
#[cfg(feature = "hip")]
use crate::hip_exec::HipExec;
use crate::lookup::{lookup_draft, LookupGate};
use crate::sampler::{Sampler, SamplerParams};
use crate::stop::StopFilter;
#[cfg(feature = "vulkan")]
use crate::vk_exec::VkExec;
use raptor_gguf::GgufFile;
#[cfg(not(feature = "blood"))]
use raptor_kv::RadixPager;
use raptor_kv::{KvFileCache, PagerStats, PAGE_TOKENS};
use raptor_tok::{IncrementalDetokenizer, JsonGrammar, ThinkingGovernor, Tokenizer};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// `eprintln!` when `$log` is set (load-time notes that `fit::assess` keeps quiet).
macro_rules! note {
    ($log:expr, $($t:tt)*) => {
        if $log {
            eprintln!($($t)*)
        }
    };
}

mod batch_plan;
mod canvas;
#[cfg(test)]
mod control_tests;
mod drafts;
mod generate;
mod images;
mod json;
mod kv_file;
mod memory;
mod prefix;
pub mod profile;
mod round;
mod slots;
mod speculation_mask;
#[cfg(all(
    any(windows, all(target_os = "linux", target_env = "gnu")),
    target_arch = "x86_64",
    feature = "vulkan"
))]
mod stock;

/// Keep the loader's rollback reservation in sync with the generation loop.
pub(crate) fn mtp_draft_depth() -> usize {
    std::env::var("RAPTOR_MTP_DRAFTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .clamp(1, 3)
}

use drafts::{draft_tokens_per_step, load_draft_model, load_foreign_mtp};
use generate::{token_logprob, SoloState, HYBRID_DFLASH_DRAFTS, LOOKUP_MAX_DRAFTS, LOOKUP_MAX_DRAFTS_ADAPTIVE};
use images::ImageSpan;
pub use images::{audio_pad_token, image_pad_token};
use json::JsonGate;
use memory::placement_free_vram;
#[cfg(test)]
use memory::{cap_kv_pages_for_vulkan, choose_n_cpu_moe, kv_page_bytes, vram_total_free, VK_MAX_KV_BYTES};
pub(crate) use memory::{effective_backend, load_free_vram, plan_memory, MemPlan};
#[cfg(feature = "hip")]
use memory::{vram_free_bytes, HIP_MTP_MARGIN};
pub(crate) use prefix::RecSnapCache;
#[cfg(test)]
use prefix::{copy_slot_to_host, evaluated_history, parked_lru_index, slot_park_match, vacant_park_id};
use prefix::{
    end_snap_arch, park_max, rec_budget_bytes, rec_every_tokens, rec_min_tokens, slot_prefix_enabled, slot_turn_snap, turn_snap_arch,
    ParkedSeq,
};
#[cfg(test)]
use slots::invalidate_interleaved;
#[cfg(feature = "vulkan")]
pub(crate) use slots::slot_mtp_enabled;
pub use slots::{ActiveSlot, PendingSlot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Vulkan,
    Hip,
    CpuAvx2,
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub backend: BackendKind,
    pub max_ctx: usize,
    pub kv_pages: usize,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            backend: BackendKind::Vulkan,
            max_ctx: 2048,
            kv_pages: 256,
        }
    }
}

/// Which draft model (speculative decoding) a loaded engine uses.
#[derive(Debug, Clone, Default)]
pub enum DraftChoice {
    /// `RAPTOR_DRAFT_MODEL` / `RAPTOR_DRAFT_TOKENS` from the environment, if set.
    #[default]
    FromEnv,
    /// No draft model, whatever the environment says.
    Off,
    /// This model, with `tokens` drafted per verify step (default: `RAPTOR_DRAFT_TOKENS` or 5).
    Model { path: PathBuf, tokens: Option<usize> },
}

/// Output room kept free when an over-long prompt has to be trimmed: the requested `max_tokens`,
/// capped at 1/8 of the window so trimming does not throw away most of the conversation.
fn trim_reserve(max_tokens: usize, max_ctx: usize) -> usize {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_reply_reserve(requested: usize, context: usize) -> usize;
        }
        crate::blood::checked(unsafe { raptor_reply_reserve(max_tokens, max_ctx) })
    }
    #[cfg(not(feature = "blood"))]
    max_tokens.clamp(1, (max_ctx / 8).max(1))
}

/// Keep a short head (system prompt / BOS) plus the most recent tokens when a prompt does not fit
/// in `max_ctx - reserve` (`reserve` = output tokens to leave room for, at least 1).
#[cfg(any(test, not(feature = "blood")))]
fn fit_prompt_tokens(tokens: &[u32], max_ctx: usize, reserve: usize) -> (Vec<u32>, usize) {
    if tokens.len() < max_ctx {
        return (tokens.to_vec(), 0);
    }
    let limit = max_ctx.saturating_sub(reserve.max(1)).max(1);
    if tokens.len() <= limit {
        return (tokens.to_vec(), 0);
    }
    let head = (limit / 4).clamp(1, 512);
    let tail = limit - head;
    let mut kept = Vec::with_capacity(limit);
    kept.extend_from_slice(&tokens[..head]);
    kept.extend_from_slice(&tokens[tokens.len() - tail..]);
    (kept, tokens.len() - limit)
}

struct PromptInput {
    tokens: Vec<u32>,
    spans: Vec<ImageSpan>,
    cache_keys: Vec<u32>,
    dropped: usize,
}

impl NativeEngine {
    /// The solo and interleaved paths must use identical input and image-aware cache keys.
    fn prepare_prompt(&mut self, req: &GenRequest, prompt_tokens: Option<&[u32]>) -> Result<PromptInput, EngineError> {
        let mut tokens = match prompt_tokens {
            Some(t) => t.to_vec(),
            None => self.tokenizer.encode(&req.prompt, true, req.parse_special),
        };
        if tokens.is_empty() {
            if let Some(b) = self.tokenizer.bos() {
                tokens.push(b);
            } else {
                tokens.push(0);
            }
        }
        self.check_tokens(&tokens)?;
        if self.cfg.canvas.is_some() {
            Self::check_canvas_request(req)?;
        }
        // Each image marker later expands to its patch tokens, so trim against the context left after them (the
        // markers of dropped turns are not kept, but the expansion check below rejects a prompt that lost one).
        let image_extra: usize = req.images.iter().map(|i| i.main.len().saturating_sub(1)).sum();
        let trim_ctx = self.max_ctx.saturating_sub(image_extra).max(1);
        // A canvas needs its whole length, however few tokens are wanted.
        let reserve = trim_reserve(req.max_tokens, self.max_ctx).max(self.cfg.canvas.as_ref().map_or(0, |c| c.len));
        let (mut tokens, dropped) = if tokens.len() < trim_ctx {
            (tokens, 0)
        } else {
            self.fit_prompt_tokens_smart(tokens, reserve, trim_ctx)
        };
        if dropped > 0 {
            eprintln!(
                "raptor: prompt trimmed from {} to {} tokens (max_ctx {})",
                dropped + tokens.len(),
                tokens.len(),
                trim_ctx
            );
        }
        let spans = if req.images.is_empty() {
            Vec::new()
        } else {
            self.expand_image_tokens(&mut tokens, &req.images)?
        };
        let has_images = !spans.is_empty();
        // Radix-cache keys: the pad tokens of an image are replaced by ids derived from the image content (above
        // the vocabulary), so two prompts share KV pages only when their pictures are the same.
        let cache_keys: Vec<u32> = if has_images {
            self.image_cache_keys(&tokens, &spans, &req.images)
        } else {
            Vec::new()
        };
        if let Some(path) = self.kv_cache_path.clone() {
            let keys = if has_images { &cache_keys } else { &tokens };
            match self.load_kv_cache(&path, keys) {
                Ok(n) if n > 0 => eprintln!("raptor: restored {n} cached KV pages from {}", path.display()),
                Ok(_) => {}
                Err(e) => eprintln!("raptor: could not restore KV cache: {e}"),
            }
        }

        Ok(PromptInput {
            tokens,
            spans,
            cache_keys,
            dropped,
        })
    }

    /// Structure-aware trim: keep the system message (or first message) plus the most recent
    /// user turn, dropping whole older turns. Falls back to head+tail when no template markers
    /// are found in the token stream.
    fn fit_prompt_tokens_smart(&self, tokens: Vec<u32>, reserve: usize, ctx: usize) -> (Vec<u32>, usize) {
        const START_MARKERS: &[&str] = &[
            "<|im_start|>",
            "<|start_header_id|>",
            "<|message_user|>",
            "<_user>",
            "<|user|>",
            "<|start|>",
            "<|turn>",
            "<start_of_turn>",
            "<|system|>",
            "[INST]",
        ];
        let mut starts = Vec::new();
        for marker in START_MARKERS {
            let ids = self.tokenizer.encode(marker, false, true);
            if ids.len() == 1 && !starts.contains(&ids[0]) {
                starts.push(ids[0]);
            }
        }
        trim_turns(tokens, &starts, ctx, reserve)
    }
}

fn trim_turns(tokens: Vec<u32>, starts: &[u32], ctx: usize, reserve: usize) -> (Vec<u32>, usize) {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_trim_prompt(
                ids: *const u32,
                n: usize,
                markers: *const u32,
                count: usize,
                ctx: usize,
                reserve: usize,
                head: &mut usize,
            ) -> usize;
        }
        let mut head = 0;
        // Borrow both slices only until Blood has selected the range to erase.
        let tail = crate::blood::checked(unsafe {
            raptor_trim_prompt(
                tokens.as_ptr(),
                tokens.len(),
                starts.as_ptr(),
                starts.len(),
                ctx,
                reserve,
                &mut head,
            )
        });
        let mut tokens = tokens;
        tokens.drain(head..tail);
        (tokens, tail - head)
    }
    #[cfg(not(feature = "blood"))]
    trim_reference(&tokens, starts, ctx, reserve)
}

#[cfg(any(test, not(feature = "blood")))]
fn trim_reference(tokens: &[u32], starts: &[u32], ctx: usize, reserve: usize) -> (Vec<u32>, usize) {
    // Prompts that fit are left alone; once trimming is unavoidable, also free `reserve` tokens
    // for the reply (trimming to max_ctx-1 left room for a single token, so every later turn
    // of an over-long chat ended after one token with finish=length).
    if tokens.len() < ctx {
        return (tokens.to_vec(), 0);
    }
    let limit = ctx.saturating_sub(reserve.max(1)).max(1);
    if starts.is_empty() {
        return fit_prompt_tokens(tokens, ctx, reserve);
    }
    let at: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| starts.contains(t))
        .map(|(i, _)| i)
        .collect();
    if at.len() < 3 {
        return fit_prompt_tokens(tokens, ctx, reserve);
    }
    // at[0]=system, at[1]=first user, at[last]=generation prompt, so at[last-1] starts the
    // most recent user turn. Keep the full system/tools turn up to half the context budget.
    let head_cap = (limit / 2).max(1);
    let head_end = at[1].min(head_cap);
    let mut tail_start = at[at.len() - 2];
    if tail_start <= head_end {
        return fit_prompt_tokens(tokens, ctx, reserve);
    }
    let room = limit - head_end;
    if tokens.len() - tail_start > room {
        if let Some(p) = at.iter().copied().find(|&p| p >= tokens.len() - room && p < at[at.len() - 1]) {
            tail_start = p;
        }
    } else if let Some(p) = at.iter().copied().find(|&p| p > head_end && tokens.len() - p <= room) {
        // Keep as many recent whole turns as fit, not just the latest one.
        tail_start = p.min(tail_start);
    }
    if tokens.len() - tail_start > room {
        tail_start = tokens.len() - room;
    }
    let mut kept = Vec::with_capacity(limit);
    kept.extend_from_slice(&tokens[..head_end]);
    kept.extend_from_slice(&tokens[tail_start..]);
    let trimmed = tokens.len() - kept.len();
    (kept, trimmed)
}

#[cfg(all(test, feature = "blood"))]
#[test]
fn turn_trimming_matches_reference() {
    for n in 0..=48 {
        for step in [1, 2, 3, 7, 19, 99] {
            let ids: Vec<_> = (0..n).map(|i| if i % step == 0 { 7 } else { 2 }).collect();
            for ctx in [0, 1, 2, 5, 12, 23, 40, 48, 49] {
                for reserve in [0, 1, 3, 10, usize::MAX] {
                    assert_eq!(
                        trim_turns(ids.clone(), &[6, 7], ctx, reserve),
                        trim_reference(&ids, &[6, 7], ctx, reserve)
                    );
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ThinkingCfg {
    pub max_tokens: usize,
}

/// Cancellation and deadline shared by all stages of one generation request.
#[derive(Debug, Clone, Default)]
pub struct RequestControl {
    cancelled: Arc<std::sync::atomic::AtomicBool>,
    deadline: Option<Instant>,
    prefill_timing: Option<Arc<std::sync::Mutex<PrefillTiming>>>,
}

/// Executor boundary timestamps for an opted-in solo text prefill.
#[derive(Debug, Clone, Copy, Default)]
pub struct PrefillTiming {
    pub started: Option<Instant>,
    pub drained: Option<Instant>,
}

impl RequestControl {
    pub fn new(deadline: Option<Instant>) -> Self {
        Self {
            cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            deadline,
            prefill_timing: None,
        }
    }

    pub fn observe_prefill(mut self) -> Self {
        self.prefill_timing = Some(Arc::default());
        self
    }

    pub fn prefill_timing(&self) -> Option<PrefillTiming> {
        self.prefill_timing.as_ref().map(|timing| *timing.lock().unwrap())
    }

    fn set_prefill_boundary(&self, started: bool) {
        if let Some(timing) = &self.prefill_timing {
            let mut timing = timing.lock().unwrap();
            if started {
                *timing = PrefillTiming {
                    started: Some(Instant::now()),
                    drained: None,
                };
            } else {
                timing.drained = Some(Instant::now());
            }
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn with_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.deadline = match (self.deadline, deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self
    }

    pub fn check(&self) -> Result<(), EngineError> {
        if self.cancelled.load(std::sync::atomic::Ordering::Acquire) {
            Err(EngineError::Cancelled)
        } else if self.deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            Err(EngineError::Timeout)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod request_control_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn cancellation_is_shared_and_request_specific() {
        let control = RequestControl::default();
        let clone = control.clone();
        let other = RequestControl::default();
        assert!(control.check().is_ok());
        clone.cancel();
        assert!(matches!(control.check(), Err(EngineError::Cancelled)));
        assert!(other.check().is_ok());
    }

    #[test]
    fn deadline_is_typed_and_cancellation_takes_precedence() {
        let past = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
        let control = RequestControl::new(Some(past));
        assert!(matches!(control.check(), Err(EngineError::Timeout)));
        control.cancel();
        assert!(matches!(control.check(), Err(EngineError::Cancelled)));
    }

    #[test]
    fn tightened_deadline_shares_cancellation() {
        let control = RequestControl::default();
        let tightened = control.clone().with_deadline(Some(Instant::now()));
        assert!(matches!(tightened.check(), Err(EngineError::Timeout)));
        assert!(control.check().is_ok());
        control.cancel();
        assert!(matches!(tightened.check(), Err(EngineError::Cancelled)));
    }
}

#[derive(Debug, Clone)]
pub struct GenRequest {
    pub control: RequestControl,
    pub prompt: std::sync::Arc<str>,
    pub parse_special: bool,
    pub max_tokens: usize,
    pub sampler: SamplerParams,
    pub stop: Vec<String>,
    pub json_mode: bool,
    /// With `json_mode`: constrain the output to this JSON Schema (see `raptor_tok::SchemaGrammar`).
    pub json_schema: Option<std::sync::Arc<serde_json::Value>>,
    /// `Some(k)`: record the log-probability of every generated token and its `k` most likely
    /// alternatives (OpenAI `logprobs` / `top_logprobs`). Speculation is disabled by default;
    /// `RAPTOR_LOGPROBS_DRAFTS=1` experimentally permits eligible solo lookup and Drive drafts.
    /// Native MTP, DFlash, draft-model and slot speculation remain excluded for these requests.
    pub logprobs: Option<usize>,
    pub thinking: Option<ThinkingCfg>,
    /// Vision-encoder outputs, one per `<|image_pad|>` marker in the prompt (in order). The marker expands to
    /// one KV slot per image token. Image requests skip prefix-cache reuse, speculation and batching.
    pub images: Vec<std::sync::Arc<crate::vision::VisionEmbeds>>,
    /// Unnumbered file excerpts supplied by the tool adapter for verified lookup proposals.
    pub numbered_lookup_sources: Vec<std::sync::Arc<str>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct DraftCounts {
    pub proposed: usize,
    pub accepted: usize,
    pub emitted: usize,
    pub verify_ms: f64,
    pub restore_ms: f64,
}

impl DraftCounts {
    fn verified(&mut self, n: usize, start: Instant) -> f64 {
        self.proposed += n;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        self.verify_ms += ms;
        ms
    }
    fn restored(&mut self, start: Instant) -> f64 {
        let ms = start.elapsed().as_secs_f64() * 1000.;
        self.restore_ms += ms;
        ms
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct DraftBreakdown {
    pub native: DraftCounts,
    pub lookup: DraftCounts,
    pub drive: DraftCounts,
    pub other: DraftCounts,
}

impl DraftBreakdown {
    fn mtp(&mut self, native: bool) -> &mut DraftCounts {
        if native {
            &mut self.native
        } else {
            &mut self.other
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Timings {
    pub drafts: DraftBreakdown,
    pub dropped_tokens: usize,
    pub prompt_n: usize,
    pub cache_n: usize,
    pub prompt_ms: f64,
    pub prompt_per_second: f64,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub predicted_per_second: f64,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
}

/// Log-probability of one generated token under the model's own distribution (before sampling
/// penalties and grammar masks), with its most likely alternatives.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    pub token: u32,
    pub bytes: Vec<u8>,
    pub logprob: f32,
    pub top: Vec<(u32, Vec<u8>, f32)>,
}

#[derive(Debug, Clone)]
pub struct GenResult {
    /// Monotonic timestamp of the first generated token, including tokens held by the stop filter.
    pub first_token_at: Option<Instant>,
    pub text: String,
    pub tokens: Vec<u32>,
    /// One entry per generated token when `GenRequest::logprobs` was set (else empty).
    pub logprobs: Vec<TokenLogprob>,
    pub finish_reason: FinishReason,
    /// The caller-supplied stop sequence that ended generation (not part of `text`).
    pub stop_sequence: Option<String>,
    pub timings: Timings,
    pub drafting: Box<profile::DraftProfile>,
}

/// Outcome of `NativeEngine::generate_yielding`.
pub enum Generated {
    Done(Box<GenResult>),
    /// Stopped between two tokens because another request is waiting: `step_slots` continues it, `close_slot` ends it.
    Slot(Box<ActiveSlot>),
}

/// Allocates KV pages up to position `pos`.
fn ensure_page(pager: &mut RadixPager, pages: &mut Vec<u32>, pos: usize) -> Result<(), EngineError> {
    let need = pos / PAGE_TOKENS + 1;
    while pages.len() < need {
        pages.push(pager.alloc_page().ok_or(EngineError::KvExhausted)?);
    }
    Ok(())
}

pub struct NativeEngine {
    pub cfg: ModelConfig,
    pub tokenizer: Arc<Tokenizer>,
    exec: Box<dyn Executor>,
    mtp: Option<crate::mtp::MtpDrafter>,
    /// The executor's own MTP drafter (Qwen4) is attached and has verify state.
    native_mtp: bool,
    /// Small same-vocabulary model that proposes tokens for batched verification (`RAPTOR_DRAFT_MODEL`).
    draft: Option<Box<NativeEngine>>,
    /// DFlash / DFlash-2 block-diffusion drafter (`dflash-*.gguf` sibling or `RAPTOR_DFLASH_MODEL`).
    #[cfg(feature = "vulkan")]
    dflash: Option<crate::dflash::DFlashDrafter>,
    /// Most drafted tokens per verify step (`LOOKUP_MAX_DRAFTS` without a draft model).
    draft_cap: usize,
    pager: RadixPager,
    pager_epoch: u64,
    /// Recurrent-state snapshots at page-aligned prompt prefixes (hybrid models only).
    rec: RecSnapCache,
    rec_ok: bool,
    rec_every: usize,
    rec_min: usize,
    /// Free recurrent-state slot ids for hybrid multi-slot decoding.
    rec_slot_free: Vec<usize>,
    rec_slot_next: usize,
    /// A hybrid prompt is being evaluated chunk by chunk and owns the executor's working recurrent state.
    hybrid_pending: bool,
    /// Xing / Inkling keep one linear KV cache (no radix pages): the tokens whose KV (and, for
    /// Inkling, conv state) it holds after the last completed request, for prefix reuse.
    linear_cached: Vec<u32>,
    /// SWA ring pool plan and lease bookkeeping (Gemma 3/4 on Vulkan); `None` when KV pages cover every layer.
    swa: Option<(crate::swa_pool::SwaPlan, crate::swa_pool::SwaLeases)>,
    /// The SWA lease of the single-sequence (`generate`) path while it runs.
    swa_solo: Option<usize>,
    /// Inkling: the conv-history state right after the last prompt's prefill (tokens, blob), valid while the
    /// generation after it stayed short enough not to wrap the sliding-window KV ring.
    linear_snap: Option<(Vec<u32>, Vec<u8>)>,
    /// One earlier Qwen checkpoint, valid only for the current working KV.
    linear_edit: Option<(Vec<u32>, Vec<u8>)>,
    /// The executor exports its linear state (`export_linear_state`), so snapshots can be taken; probed at load.
    linear_export: bool,
    /// Earlier sequences parked in host memory (Qwen4): a request that cannot use the live state parks it first, and one
    /// that extends a parked sequence brings it back instead of evaluating its prompt again (`swap_in_parked`).
    parked: Vec<ParkedSeq>,
    park_next: usize,
    park_clock: u64,
    /// Rollbacks done by `rollback_verify` (a generation that stopped right after a verify); read by tests.
    verify_stop_rollbacks: usize,
    prompt_lookup: bool,
    raptor: Option<crate::raptor::Drafter>,
    /// Which prompt-lookup drafts are worth a verify on this model.
    lookup_gate: LookupGate,
    /// Times the drafts of a model that drafts for itself (`Executor::self_draft`).
    self_gate: crate::draft_gate::DraftGate,
    /// Drafted tokens per verify whose state is reserved (speculative decoding limit).
    verify_cap: usize,
    max_ctx: usize,
    backend_name: String,
    kv_format: &'static str,
    vram_bytes: u64,
    planned: Allocation,
    pub load_profile: Arc<profile::LoadProfile>,
    kv_cache_path: Option<PathBuf>,
    kv_cache_loaded: bool,
    /// The disk KV cache, read once and kept resident so every request can restore its own prefix.
    kv_file: Option<KvFileCache>,
    model_path: PathBuf,
    model_len: u64,
    model_revision: String,
    /// Which RoPE frequency-factor tensor the model runs with (its data offset; Phi-3 LongRoPE picks the short or the
    /// long set from the context size), so cached K rotated with one set is never restored under the other.
    rope_factors: Option<u64>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Allocation {
    pub weights: u64,
    pub kv: u64,
    pub scratch: Option<u64>,
    pub gpu_layers: usize,
    pub total_layers: usize,
    pub estimated: bool,
}

impl NativeEngine {
    pub fn allocation(&self) -> Allocation {
        self.exec.allocation().unwrap_or(self.planned)
    }

    pub fn model_revision(&self) -> &str {
        &self.model_revision
    }

    pub fn load(path: impl AsRef<Path>, opts: EngineOptions) -> Result<Self, EngineError> {
        Self::load_with(path, opts, DraftChoice::FromEnv)
    }

    /// Like `load`, with an explicit draft-model choice (per-model presets).
    pub fn load_with_draft(path: impl AsRef<Path>, opts: EngineOptions, draft: DraftChoice) -> Result<Self, EngineError> {
        Self::load_with(path, opts, draft)
    }

    fn load_with(path: impl AsRef<Path>, opts: EngineOptions, draft_choice: DraftChoice) -> Result<Self, EngineError> {
        Self::load_with_progress(path, opts, draft_choice, &|_, _| {})
    }

    /// Reports (completed layers, total layers) for the target model on profiled backends.
    /// Startup work can continue after the last layer, until this method returns.
    pub fn load_with_progress(
        path: impl AsRef<Path>,
        opts: EngineOptions,
        draft_choice: DraftChoice,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Self, EngineError> {
        Self::load_with_companion(path, opts, draft_choice, None, progress)
    }

    /// A server catalog can supply a unique DFlash companion from a different
    /// model folder. Keep this per-load, never in process-global mutable state.
    pub fn load_with_companion(
        path: impl AsRef<Path>,
        opts: EngineOptions,
        draft_choice: DraftChoice,
        catalog_dflash: Option<&Path>,
        progress: &dyn Fn(usize, usize),
    ) -> Result<Self, EngineError> {
        #[cfg(not(feature = "vulkan"))]
        let _ = catalog_dflash;
        let stock_dir = std::env::var_os("RAPTOR_STOCK_DIR").map(PathBuf::from);
        if let Some(dir) = &stock_dir {
            if !cfg!(all(
                any(windows, all(target_os = "linux", target_env = "gnu")),
                target_arch = "x86_64",
                feature = "vulkan"
            )) || opts.backend == BackendKind::Hip
                || !dir.is_absolute()
            {
                return Err(EngineError::Unsupported(
                    "RAPTOR_STOCK_DIR requires an absolute path, CPU or Vulkan, and an x86-64 Windows or GNU/Linux Vulkan build".into(),
                ));
            }
        }
        let start = Instant::now();
        let model_path = std::fs::canonicalize(path.as_ref()).unwrap_or_else(|_| path.as_ref().to_path_buf());
        let model_revision = raptor_gguf::digest::model_revision(path.as_ref()).map_err(|e| EngineError::Gguf(e.to_string()))?;
        let mut gf = GgufFile::open(path).map_err(|e| EngineError::Gguf(e.to_string()))?;
        let opened = Instant::now();
        if gf
            .arch_u64("rope.scaling.original_context_length")
            .is_some_and(|orig| opts.max_ctx as u64 > orig)
        {
            gf.select_longrope();
        }
        let g = Arc::new(gf);
        let cfg = ModelConfig::from_gguf(&g)?;
        let mut opts = opts;
        if stock_dir.is_none() {
            opts.backend = effective_backend(&g, &cfg, opts.backend, true);
        }
        let tokenizer = Tokenizer::from_gguf(&g).map_err(|e| EngineError::Gguf(e.to_string()))?;
        // Draft model for speculative decoding: loaded first so it gets its VRAM before the target
        // sizes its own placement (a target that has to spill anyway loses at most a layer).
        let wants_draft = match &draft_choice {
            DraftChoice::FromEnv => std::env::var_os("RAPTOR_DRAFT_MODEL").is_some_and(|v| !v.is_empty()),
            DraftChoice::Off => false,
            DraftChoice::Model { .. } => true,
        };
        if stock_dir.is_some() && (wants_draft || catalog_dflash.is_some() || cfg.canvas.is_some()) {
            return Err(EngineError::Unsupported(
                "stock llama.cpp accepts text without an external drafter".into(),
            ));
        }
        if wants_draft && cfg.is_hybrid {
            eprintln!("raptor: draft model ignored: draft models are not supported on hybrid (recurrent) models yet");
        }
        let draft = if wants_draft && !cfg.is_hybrid {
            load_draft_model(&draft_choice, &tokenizer, &opts)
        } else {
            None
        };
        let lookup = std::env::var("RAPTOR_PROMPT_LOOKUP");
        let prompt_lookup_on = if stock_dir.is_some() {
            !cfg.is_hybrid && lookup.as_deref() == Ok("1")
        } else {
            lookup.as_deref() != Ok("0")
        };
        let draft_cap = if draft.is_some() {
            match &draft_choice {
                DraftChoice::Model { tokens: Some(t), .. } => (*t).clamp(1, 12),
                _ => draft_tokens_per_step(),
            }
        } else if !cfg.is_hybrid && matches!(opts.backend, BackendKind::Vulkan) && prompt_lookup_on {
            LOOKUP_MAX_DRAFTS_ADAPTIVE
        } else {
            LOOKUP_MAX_DRAFTS
        };
        // The executor sizes its verify buffers at construction: give it room for the drafts.
        #[cfg(feature = "vulkan")]
        let dflash_path = if stock_dir.is_none()
            && draft.is_none()
            && (!cfg.is_hybrid || cfg.arch == "lfm3")
            && matches!(opts.backend, BackendKind::Vulkan)
        {
            crate::dflash::resolve(&model_path, catalog_dflash)
        } else {
            None
        };
        #[cfg(feature = "vulkan")]
        let has_dflash = dflash_path.is_some();
        #[cfg(not(feature = "vulkan"))]
        let has_dflash = false;
        #[cfg(feature = "vulkan")]
        let self_drafts = match opts.backend {
            BackendKind::Vulkan => crate::vk_exec::mask_drafts(&cfg),
            _ => 0,
        };
        #[cfg(not(feature = "vulkan"))]
        let self_drafts = 0usize;
        let mut draft_cap = draft_cap;
        crate::exec::set_max_verify(if draft.is_some() {
            draft_cap + 1
        } else if has_dflash {
            if cfg.is_hybrid {
                HYBRID_DFLASH_DRAFTS + 1
            } else {
                16
            }
        } else if self_drafts > 0 {
            self_drafts + 1
        } else if !cfg.is_hybrid && matches!(opts.backend, BackendKind::Vulkan) && prompt_lookup_on {
            LOOKUP_MAX_DRAFTS_ADAPTIVE + 1
        } else {
            0
        });
        let MemPlan {
            n_cpu_moe,
            weight_bytes,
            hip_kv_mode,
            swa_plan,
            n_pages,
            max_ctx,
            kv_format,
            kv_bytes,
            ..
        } = plan_memory(
            &g,
            &cfg,
            opts.backend,
            opts.max_ctx,
            opts.kv_pages,
            placement_free_vram(opts.backend),
            true,
        )?;
        let vram_bytes = g.file_len() + kv_bytes + 32 * 1024 * 1024;
        // Phi-3 LongRoPE: the factor set follows the context actually used (the clamps above may have shrunk the
        // requested one below the original training context).
        let mut g = g;
        if let Some(orig) = g.arch_u64("rope.scaling.original_context_length") {
            match Arc::get_mut(&mut g) {
                Some(gm) => gm.set_longrope(max_ctx as u64 > orig),
                None => eprintln!("raptor: LongRoPE factors kept for the requested context (model file shared)"),
            }
        }
        let planned_at = Instant::now();
        #[cfg(all(
            any(windows, all(target_os = "linux", target_env = "gnu")),
            target_arch = "x86_64",
            feature = "vulkan"
        ))]
        let stock = stock_dir
            .as_deref()
            .map(|dir| stock::Stock::open(dir, &model_path, &g, &cfg, max_ctx, kv_bytes, opts.backend))
            .transpose()?;
        #[cfg(not(all(
            any(windows, all(target_os = "linux", target_env = "gnu")),
            target_arch = "x86_64",
            feature = "vulkan"
        )))]
        let stock: Option<Box<dyn Executor>> = None;
        let mut exec: Box<dyn Executor> = if let Some(engine) = stock {
            progress(1, 1);
            engine
        } else if cfg.arch.starts_with("nemotron_h") {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::nemotron_h_vk::NemotronHVkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    // Mamba2 shapes beyond the Vulkan kernels (head_dim > 64, d_state > 128) run on the CPU.
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("raptor: {why}; using the CPU executor");
                        Box::new(crate::nemotron_h_exec::NemotronHCpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::nemotron_h_exec::NemotronHCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "dory2" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::dory2_vk::Dory2VkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("raptor: {why}; using the CPU executor");
                        Box::new(crate::dory2_exec::Dory2CpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::dory2_exec::Dory2CpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "zaya1" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::zaya_vk::ZayaVkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("raptor: {why}; using the CPU executor");
                        Box::new(crate::zaya_exec::ZayaCpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::zaya_exec::ZayaCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if crate::delta_mla_exec::is_delta_mla(&cfg.arch) {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => match crate::delta_mla_vk::DeltaMlaVkExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => Box::new(e),
                    Err(EngineError::Unsupported(why)) => {
                        eprintln!("raptor: {why}; using the CPU executor");
                        Box::new(crate::delta_mla_exec::DeltaMlaCpuExec::new(Arc::clone(&g), max_ctx)?)
                    }
                    Err(e) => return Err(e),
                },
                _ => Box::new(crate::delta_mla_exec::DeltaMlaCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "nemochonk" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => Box::new(crate::nemochonk_vk::NemoChonkVkExec::new(Arc::clone(&g), max_ctx)?),
                _ => Box::new(crate::nemochonk_exec::NemoChonkCpuExec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "qwen4exp" {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => Box::new(crate::qwen4_vk::Qwen4VkExec::with_progress(Arc::clone(&g), max_ctx, progress)?),
                #[cfg(feature = "hip")]
                BackendKind::Hip => match crate::qwen4_hip::Qwen4HipExec::new(Arc::clone(&g), max_ctx) {
                    Ok(e) => {
                        eprintln!("raptor: qwen4exp running on native HIP graph executor (ROCm)");
                        Box::new(e)
                    }
                    Err(e) => {
                        #[cfg(feature = "vulkan")]
                        {
                            eprintln!("raptor: qwen4 HIP fast path unavailable ({e}); using Vulkan executor");
                            Box::new(crate::qwen4_vk::Qwen4VkExec::with_progress(Arc::clone(&g), max_ctx, progress)?)
                        }
                        #[cfg(not(feature = "vulkan"))]
                        {
                            eprintln!("raptor: qwen4 HIP fast path unavailable ({e}); using CPU reference executor");
                            Box::new(crate::qwen4_exec::Qwen4Exec::new(Arc::clone(&g), max_ctx)?)
                        }
                    }
                },
                _ => Box::new(crate::qwen4_exec::Qwen4Exec::new(Arc::clone(&g), max_ctx)?),
            }
        } else if cfg.arch == "xing4_0" || cfg.arch == "deepseek2" {
            match opts.backend {
                #[cfg(feature = "hip")]
                BackendKind::Hip if cfg.arch == "xing4_0" => {
                    Box::new(crate::xing_hip::XingHipExec::new(Arc::clone(&g), max_ctx, n_cpu_moe)?)
                }
                #[cfg(not(feature = "hip"))]
                BackendKind::Hip if cfg.arch == "xing4_0" => return Err(EngineError::Backend("hip feature disabled".into())),
                _ => Box::new(crate::xing_exec::XingExec::new(
                    Arc::clone(&g),
                    opts.backend == BackendKind::Vulkan,
                    max_ctx,
                    n_cpu_moe,
                )?),
            }
        } else if cfg.arch == "inkling2_loop" {
            // 24 physical MoE layers (~14.8 GB NVFP4): keep 12 on RX 6700 XT VRAM (~7.4 GB) + 12 GTT/CPU
            match opts.backend {
                #[cfg(feature = "hip")]
                BackendKind::Hip => Box::new(crate::inkling_hip::InklingHipExec::new(Arc::clone(&g), max_ctx, n_cpu_moe)?),
                #[cfg(not(feature = "hip"))]
                BackendKind::Hip => return Err(EngineError::Backend("hip feature disabled".into())),
                #[cfg(feature = "vulkan")]
                _ => Box::new(crate::inkling_exec::InklingExec::new(
                    Arc::clone(&g),
                    opts.backend == BackendKind::Vulkan,
                    max_ctx,
                    n_cpu_moe,
                )?),
                #[cfg(not(feature = "vulkan"))]
                _ => return Err(EngineError::Backend("inkling2_loop needs the vulkan or hip feature".into())),
            }
        } else {
            match opts.backend {
                #[cfg(feature = "vulkan")]
                BackendKind::Vulkan => Box::new(VkExec::with_progress(
                    Arc::clone(&g),
                    cfg.clone(),
                    n_pages,
                    n_cpu_moe,
                    swa_plan.clone(),
                    progress,
                )?),
                #[cfg(not(feature = "vulkan"))]
                BackendKind::Vulkan => return Err(EngineError::Backend("vulkan feature disabled".into())),
                #[cfg(feature = "hip")]
                BackendKind::Hip => Box::new(HipExec::with_progress(
                    Arc::clone(&g),
                    cfg.clone(),
                    n_pages,
                    hip_kv_mode,
                    swa_plan.clone(),
                    n_cpu_moe,
                    progress,
                )?),
                #[cfg(not(feature = "hip"))]
                BackendKind::Hip => return Err(EngineError::Backend("hip feature disabled".into())),
                BackendKind::CpuAvx2 => Box::new(CpuExec::with_progress(Arc::clone(&g), cfg.clone(), n_pages, progress)?),
            }
        };
        let built = Instant::now();
        let backend_name = exec.name();
        let contiguous = exec.contiguous_kv();
        let kv_format = if contiguous { "f16" } else { kv_format };
        let cpu = backend_name.starts_with("cpu") || matches!(opts.backend, BackendKind::CpuAvx2);
        let planned = Allocation {
            weights: if cpu { g.file_len() } else { weight_bytes },
            kv: kv_bytes,
            scratch: None,
            gpu_layers: if cpu { 0 } else { cfg.n_layer.saturating_sub(n_cpu_moe) },
            total_layers: cfg.n_layer,
            estimated: true,
        };
        let swa = exec.swa_plan().cloned().map(|p| {
            let leases = crate::swa_pool::SwaLeases::new(p.n_leases);
            (p, leases)
        });
        let allow_mtp = stock_dir.is_none()
            && !exec.contiguous_kv()
            && std::env::var_os("RAPTOR_DISABLE_MTP").is_none()
            && matches!(opts.backend, BackendKind::Vulkan | BackendKind::Hip);
        let mut mtp = if allow_mtp {
            crate::mtp::MtpDrafter::try_load(Arc::clone(&g), cfg.clone(), max_ctx)
                .ok()
                .flatten()
        } else {
            None
        };
        // Experimental: borrow the NextN MTP head from another GGUF of the same base model when
        // this file has none (e.g. a quant whose converter dropped blk.{n_layer}).
        if mtp.is_none() && allow_mtp {
            if let Ok(path) = std::env::var("RAPTOR_MTP_FROM") {
                match load_foreign_mtp(&path, &cfg, max_ctx) {
                    Ok(m) => {
                        eprintln!("raptor: MTP head borrowed from {path}");
                        mtp = Some(m);
                    }
                    Err(e) => eprintln!("raptor: RAPTOR_MTP_FROM={path} not usable: {e}"),
                }
            }
        }
        #[cfg(feature = "vulkan")]
        if let (Some(m), Some((ctx, hb, hty, hk, hm))) = (mtp.as_mut(), exec.mtp_gpu_shared()) {
            if let Err(e) = m.attach_gpu(ctx, hb, hty, hk, hm) {
                eprintln!("raptor: MTP head could not be placed on the GPU ({e}); drafting on CPU");
            }
        }
        #[cfg(feature = "hip")]
        if let (Some(m), Some(shared)) = (mtp.as_mut(), exec.mtp_hip_shared()) {
            // Overcommitting VRAM makes amdgpu evict buffers to GTT and every kernel thrashes
            // (27B Q2_K: 3 tok/s with MTP vs 28 without), so only attach when the head fits.
            let need = m.hip_bytes() + exec.mtp_hip_verify_bytes();
            let free = vram_free_bytes();
            if std::env::var("RAPTOR_MTP_PROFILE").is_ok() {
                eprintln!(
                    "[mtp-profile] hip head + verify {} MiB, VRAM free {} MiB",
                    need >> 20,
                    free.unwrap_or(0) >> 20
                );
            }
            if raptor_hip::fast_math_enabled() {
                // -ffast-math matmul kernels round the verify path differently from the strict
                // fused decode kernels, so greedy output would change with MTP on.
                eprintln!("raptor: MTP disabled: RAPTOR_HIP_FAST_MATH breaks lossless speculative decoding");
                mtp = None;
            } else if free.is_some_and(|f| f < need + HIP_MTP_MARGIN) {
                eprintln!(
                    "raptor: MTP disabled: it needs {} MiB, only {} MiB VRAM free",
                    need >> 20,
                    free.unwrap_or(0) >> 20
                );
                mtp = None;
            } else if let Err(e) = m.attach_hip(shared) {
                eprintln!("raptor: MTP disabled: head could not be placed on the GPU ({e})");
                mtp = None;
            }
        }
        // Reserve the speculative-verify state now (see `Executor::reserve_verify_state`).
        let mut verify_cap = 0usize;
        draft_cap = draft_cap.max(exec.self_drafts());
        if mtp.is_some() {
            // Reserve only the configured draft count (same default/clamp as `n_drafts` in generate
            // and `mtp_hip_verify_bytes`); a hardcoded 3 allocated an extra recurrent snapshot.
            verify_cap = exec.reserve_verify_state(mtp_draft_depth());
            if verify_cap == 0 {
                eprintln!("raptor: MTP disabled: no VRAM left for its verify state");
                mtp = None;
            }
        }
        // Native heads have their own depth. A larger prompt-lookup reservation
        // here could discard the verifier that Qwen4 placed before its caches.
        let mut native_mtp = mtp.is_none() && exec.native_mtp();
        if mtp.is_none() && !native_mtp {
            #[cfg(feature = "hip")]
            let room = {
                // amdgpu evicts to GTT instead of failing an allocation, so check free VRAM first.
                let need = exec.mtp_hip_verify_bytes();
                !matches!(opts.backend, BackendKind::Hip) || vram_free_bytes().is_none_or(|f| f >= need + HIP_MTP_MARGIN)
            };
            #[cfg(not(feature = "hip"))]
            let room = true;
            verify_cap = if room { exec.reserve_verify_state(draft_cap) } else { 0 };
        }
        if native_mtp {
            verify_cap = exec.reserve_verify_state(mtp_draft_depth());
            if verify_cap == 0 {
                eprintln!("raptor: MTP disabled: no room for its verify state");
                native_mtp = false;
            }
        }
        #[cfg(feature = "vulkan")]
        let dflash = if !exec.contiguous_kv() && mtp.is_none() && !native_mtp && draft.is_none() && has_dflash {
            exec.dflash_gpu_shared().and_then(|shared| {
                let mut df = crate::dflash::DFlashDrafter::try_load(dflash_path.as_deref()?, cfg.n_embd, cfg.n_vocab, cfg.n_layer, shared)?;
                if cfg.is_hybrid {
                    df.short_drafts(HYBRID_DFLASH_DRAFTS);
                } else {
                    df.configure_dense_proposals();
                }
                exec.set_layer_taps(df.target_layers(), df.sliding_window());
                draft_cap = df.max_drafts();
                verify_cap = exec.reserve_verify_state(draft_cap);
                Some(df)
            })
        } else {
            None
        };
        // Upstream can verify and rewind a dense sequence only if it
        // advertised multiple rows. The reservation below also excludes
        // single-token prediction heads and unsupported attention windows.
        let raptor = if (!contiguous || (stock_dir.is_some() && !cfg.is_hybrid && !native_mtp))
            && crate::raptor::available()
            && !cpu
            && matches!(opts.backend, BackendKind::Vulkan)
            && (cfg.arch == "qwen4exp" || !cfg.is_hybrid)
            && cfg.canvas.is_none()
            && prompt_lookup_on
            && verify_cap >= 2
            && mtp.is_none()
            && (draft.is_none() || (std::env::var("RAPTOR_DRIVE_DRAFT_MODEL").as_deref() == Ok("1") && mtp.is_none() && !native_mtp))
            && !has_dflash
            && self_drafts == 0
        {
            let target = crate::raptor::Target::identify(&g, &tokenizer);
            crate::raptor::Pack::automatic(target, &tokenizer)
                .ok()
                .map(|pack| crate::raptor::Drafter::new(pack, "automatic"))
        } else {
            None
        };
        let cfg_hybrid = cfg.is_hybrid;
        let rec_ok = cfg_hybrid && rec_budget_bytes() > 0 && exec.supports_recurrent_export();
        // CPU fallbacks of these executors keep no exportable state: no snapshots (and no prefill split for one).
        let linear_export =
            cfg_hybrid && !rec_ok && (turn_snap_arch(&cfg.arch) || cfg.arch == "nemochonk") && exec.export_linear_state()?.is_some();
        let rec_budget = rec_budget_bytes();
        let layers = exec.take_layer_loads();
        Ok(Self {
            load_profile: Arc::new(profile::LoadProfile::record(start, opened, planned_at, built, g.file_len(), layers)),
            cfg,
            tokenizer: Arc::new(tokenizer),
            exec,
            mtp,
            native_mtp,
            pager: RadixPager::new(n_pages),
            pager_epoch: 0,
            rec_ok,
            rec: RecSnapCache::new(rec_budget),
            rec_every: rec_every_tokens(),
            rec_min: rec_min_tokens(),
            rec_slot_free: Vec::new(),
            rec_slot_next: 0,
            hybrid_pending: false,
            linear_cached: Vec::new(),
            swa,
            swa_solo: None,
            linear_snap: None,
            linear_edit: None,
            linear_export,
            parked: Vec::new(),
            park_next: 0,
            park_clock: 0,
            verify_stop_rollbacks: 0,
            verify_cap,
            raptor,
            prompt_lookup: prompt_lookup_on,
            lookup_gate: LookupGate::default(),
            self_gate: Default::default(),
            draft,
            #[cfg(feature = "vulkan")]
            dflash,
            draft_cap,
            max_ctx,
            backend_name,
            kv_format,
            vram_bytes,
            planned,
            kv_cache_path: std::env::var("RAPTOR_KV_CACHE_FILE")
                .ok()
                .filter(|_| !contiguous)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            kv_cache_loaded: false,
            kv_file: None,
            model_len: g.file_len(),
            model_revision,
            rope_factors: g.tensor("rope_freqs.weight").map(|t| t.offset),
            model_path,
        })
    }

    /// Enables or disables prompt-lookup speculative decoding (on by default).
    pub fn set_prompt_lookup(&mut self, on: bool) {
        self.prompt_lookup = on;
    }
    /// Tokenizer/architecture compatibility and canonical loaded rules, without any paths.
    pub fn drive_fingerprints(&self) -> Option<(&str, Option<&str>)> {
        self.raptor.as_ref().map(|d| (d.target.fingerprint.as_str(), d.digest.as_deref()))
    }

    pub fn raptor_status(&self) -> Option<&crate::raptor::Stats> {
        self.raptor.as_ref().map(|d| &d.stats)
    }
    pub fn drive_target(&self) -> Option<&crate::raptor::Target> {
        self.raptor.as_ref().map(|d| &d.target)
    }
    pub fn set_drive_pack_version(&mut self, version: Option<String>) {
        if let Some(drafter) = self.raptor.as_mut() {
            drafter.stats.pack_version = version;
        }
    }
    pub fn set_drive_prior_directory(&mut self, directory: &std::path::Path) {
        if let Some(drafter) = self.raptor.as_mut() {
            drafter.prior_store = Some(crate::raptor::policy::PriorStore::new(directory));
        }
    }
    /// Called before making a newly loaded engine available to the batcher.
    pub fn configure_raptor(&mut self, data: Option<&[u8]>, source: &'static str) -> Result<(), String> {
        let Some(d) = self.raptor.as_ref() else { return Ok(()) };
        self.raptor = match data {
            None => None,
            Some(bytes) => {
                let pack = crate::raptor::Pack::decode(bytes, &d.target)?;
                match pack.template_compatibility(&self.tokenizer) {
                    crate::raptor::TemplateCompatibility::Mismatch => {
                        return Err("Drive pack chat template does not match the model".into())
                    }
                    crate::raptor::TemplateCompatibility::Unknown => {
                        eprintln!("Raptor Drive: legacy pack does not identify its chat template; compatibility is unknown");
                    }
                    crate::raptor::TemplateCompatibility::Match => {}
                }
                Some(crate::raptor::Drafter::new(pack, source))
            }
        };
        Ok(())
    }
    /// Shortest prompt (tokens) that gets recurrent-state snapshots on hybrid models.
    pub fn set_rec_snap_min(&mut self, tokens: usize) {
        self.rec_min = tokens;
    }

    pub fn draft_memory(&self) -> profile::DraftMemory {
        let mut memory = self.exec.draft_memory();
        memory.mtp_loaded = self.has_mtp();
        let lookup_rows = self.exec.lookup_block_rows();
        memory.lookup_verify_rows = (lookup_rows > 0).then_some(lookup_rows);
        memory.drive_estimated_bytes = self.raptor.as_ref().map(|d| d.estimated_bytes);
        memory.model = self.draft.as_ref().map(|d| d.allocation());
        #[cfg(feature = "vulkan")]
        {
            if let Some(m) = &self.mtp {
                memory.mtp_device_bytes = m.device_bytes;
            }
            if let Some(d) = &self.dflash {
                memory.dflash_device_bytes = Some(d.device_bytes);
            }
        }
        memory
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some() || self.native_mtp
    }
    /// Overrides `RAPTOR_KV_CACHE_FILE` (disk-backed prefix cache) for this engine.
    pub fn set_kv_cache_file(&mut self, path: Option<PathBuf>) {
        self.kv_cache_path = path.filter(|_| !self.exec.contiguous_kv());
        self.kv_cache_loaded = false;
        self.kv_file = None;
    }
    /// Whether several requests can be decoded together (dense models; hybrid models when the
    /// executor keeps per-sequence recurrent state).
    pub fn supports_multi_slot(&self) -> bool {
        !self.exec.contiguous_kv() && self.cfg.canvas.is_none() && (!self.cfg.is_hybrid || self.exec.supports_hybrid_slots())
    }
    /// Hybrid models run a lone request through `generate` (MTP, prompt lookup, ...) and only use
    /// slots when requests are actually concurrent. So do dense ones if `req` can use drafts.
    ///
    /// When another request arrives, the running one moves to a slot between two tokens (`generate_yielding`).
    /// `RAPTOR_HYBRID_SOLO=0` sends every request through the slot path instead (no MTP / prompt lookup).
    pub fn slots_only_when_concurrent(&self, req: &GenRequest) -> bool {
        static SOLO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let solo = *SOLO.get_or_init(|| !matches!(std::env::var("RAPTOR_HYBRID_SOLO").as_deref(), Ok("0" | "false")));
        // A draft model or a DFlash drafter also lives on the single-request path (they only exist in `generate`).
        let drafter = self.draft.is_some() || self.has_dflash();
        let simple_lookup = !drafter && self.exec.self_drafts() == 0 && self.mtp.is_none() && !self.native_mtp;
        // So do prompt lookup and a model's own drafts. An image request would not move to a slot from there.
        let lookup = (self.prompt_lookup || self.exec.self_drafts() > 0)
            && self.verify_cap > 0
            && (!req.json_mode || (simple_lookup && std::env::var("RAPTOR_GRAMMAR_DRAFTS").as_deref() == Ok("1")))
            && (req.thinking.is_none() || (simple_lookup && std::env::var("RAPTOR_THINKING_DRAFTS").as_deref() == Ok("1")))
            && (req.logprobs.is_none() || (simple_lookup && std::env::var("RAPTOR_LOGPROBS_DRAFTS").as_deref() == Ok("1")))
            && req.images.is_empty();
        (self.cfg.is_hybrid || drafter || lookup) && solo
    }

    /// Whether a DFlash drafter successfully attached to this model.
    pub fn has_dflash(&self) -> bool {
        #[cfg(feature = "vulkan")]
        return self.dflash.is_some() || (self.exec.contiguous_kv() && self.exec.self_drafts() > 0);
        #[cfg(not(feature = "vulkan"))]
        false
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }
    pub fn kv_format(&self) -> &'static str {
        self.kv_format
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    /// Running totals since load (None without a cache or if a counter read fails).
    pub fn expert_cache_totals(&self) -> Option<crate::expert_cache::CacheTotals> {
        crate::expert_cache::counter_read_scope(|| self.exec.expert_cache_totals()).flatten()
    }

    /// Read each cache only once. Specialized executors may only expose the total.
    pub fn expert_cache_snapshot(
        &self,
        layers: &mut Vec<(usize, crate::expert_cache::CacheTotals)>,
    ) -> Option<crate::expert_cache::CacheTotals> {
        let snapshot = crate::expert_cache::counter_read_scope(|| {
            let rows = self.exec.expert_cache_layers();
            let total = crate::expert_cache::CacheTotals::sum_layers(&rows).or_else(|| self.exec.expert_cache_totals());
            (rows, total)
        });
        match snapshot {
            Some((rows, total)) => {
                *layers = rows;
                total
            }
            None => {
                layers.clear();
                None
            }
        }
    }

    /// Tokens the executor's caches hold room for now (`max_ctx` unless they grow on demand).
    pub fn kv_capacity(&self) -> usize {
        self.exec.kv_capacity().unwrap_or(self.max_ctx)
    }
    pub fn kv_pages(&self) -> usize {
        self.pager.capacity()
    }
    /// Occupied engine pager pages, not executor-owned contiguous KV buffers.
    pub fn kv_used_pages(&self) -> usize {
        self.pager.capacity().saturating_sub(self.pager.free_pages())
    }
    pub fn estimated_vram_bytes(&self) -> u64 {
        self.vram_bytes
    }
    pub fn pager_stats(&self) -> PagerStats {
        self.pager.stats()
    }

    /// Whether the prompt ends inside an open `<think>` block (opened by the chat template for
    /// the model to continue), i.e. its last `<think>` comes after its last `</think>`.
    fn prompt_in_think(&self, tokens: &[u32]) -> bool {
        let (Some(open), Some(close)) = (self.tokenizer.token_id("<think>"), self.tokenizer.token_id("</think>")) else {
            return false;
        };
        let last_open = tokens.iter().rposition(|&t| t == open);
        let last_close = tokens.iter().rposition(|&t| t == close);
        last_open.is_some() && last_open > last_close
    }

    pub fn clear_kv(&mut self) {
        self.exec.invalidate_contiguous_turn();
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut() {
            df.reset();
        }
        let _ = self.exec.take_layer_taps();
        if let Some(path) = self.kv_cache_path.clone() {
            eprintln!("raptor: saving KV cache to {}", path.display());
            if let Err(e) = self.save_kv_cache(&path) {
                eprintln!("raptor: could not save KV cache to {}: {e}", path.display());
            }
        }
        self.pager.clear();
        self.rec.clear();
        self.linear_cached.clear();
        self.linear_snap = None;
        self.linear_edit = None;
        for p in std::mem::take(&mut self.parked) {
            self.exec.drop_parked(p.id);
        }
        self.pager_epoch = self.pager_epoch.wrapping_add(1);
        self.kv_cache_loaded = false;
        self.kv_file = None;
    }

    fn invalidate_interrupted_solo(&mut self) {
        self.exec.invalidate_contiguous_turn();
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut() {
            df.reset();
        }
        let _ = self.exec.take_layer_taps();
        self.pager.clear();
        self.rec.clear();
        self.linear_cached.clear();
        self.linear_snap = None;
        self.linear_edit = None;
        for p in std::mem::take(&mut self.parked) {
            self.exec.drop_parked(p.id);
        }
        self.pager_epoch = self.pager_epoch.wrapping_add(1);
        self.kv_cache_loaded = false;
        self.kv_file = None;
    }

    /// Capacity and grace period (ms) for returning a grown context to its base once the batch
    /// loop drains. `None` when the executor does not shrink on idle or a KV cache file is in use.
    pub fn idle_shrink_target(&self) -> Option<(usize, u64)> {
        // A pending prompt owns the working state. Never discard it or a file-backed cache.
        if self.hybrid_pending || self.kv_cache_path.is_some() {
            return None;
        }
        self.exec.idle_shrink_target()
    }

    /// After all slots have been released, drop reusable KV/prefix state and return a grown
    /// context to its base. Call only when no sequence or prompt is live: shrinking reallocates KV,
    /// and no page, snapshot or parked state may outlive the old contents.
    pub fn release_idle_context(&mut self) -> Result<bool, EngineError> {
        let Some((target, _)) = self.idle_shrink_target() else {
            return Ok(false);
        };
        // Reuse normal invalidation, including draft state, layer taps and the pager epoch.
        self.clear_kv();
        self.exec.reserve_context(0, true)?;
        Ok(self.kv_capacity() == target)
    }

    /// Allocates `n` KV pages, releasing the ones already taken if the pool runs out.
    fn alloc_pages(&mut self, n: usize) -> Result<Vec<u32>, EngineError> {
        let mut pages = Vec::with_capacity(n);
        for _ in 0..n {
            match self.pager.alloc_page() {
                Some(p) => pages.push(p),
                None => {
                    self.pager.release(&pages);
                    return Err(EngineError::KvExhausted);
                }
            }
        }
        Ok(pages)
    }

    /// Runs `f`, a forward pass from position 0 outside any chat sequence (embeddings, parity evaluation), so that it
    /// cannot corrupt what later requests reuse: it overwrites the recurrent state and, on the linear-KV executors
    /// (Qwen4, Xing, Inkling), the position-indexed KV, so the in-place and snapshot resume points are dropped; and it
    /// writes its sliding-window keys into a lease of its own instead of a retained one a continuation would adopt.
    fn scratch_eval<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, EngineError>) -> Result<T, EngineError> {
        self.linear_cached.clear();
        self.linear_snap = None;
        self.linear_edit = None;
        let lease = match &mut self.swa {
            Some((_, leases)) => Some(leases.acquire().ok_or(EngineError::SlotsBusy)?),
            None => None,
        };
        if let Some(l) = lease {
            self.exec.set_swa_lease(l);
        }
        let r = f(self);
        self.swa_end(lease, None);
        r
    }

    /// Evaluates `tokens` and returns `(logits, final_hidden)` (used by MTP drafter verification).
    pub fn eval_logits_and_hidden(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        self.scratch_eval(|e| e.eval_logits_and_hidden_inner(tokens))
    }

    fn eval_logits_and_hidden_inner(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0); // a vision slot may have left a non-zero delta
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let mut res = Ok(());
        for (pos, &tok) in tokens.iter().enumerate() {
            let is_last = pos + 1 == tokens.len();
            if let Err(e) = self.exec.forward(
                tok,
                pos,
                &pages,
                Out {
                    logits: is_last,
                    hidden: is_last,
                },
            ) {
                res = Err(e);
                break;
            }
        }
        let out = (self.exec.logits().to_vec(), self.exec.hidden().to_vec());
        self.pager.release(&pages);
        res?;
        Ok(out)
    }

    /// Evaluates `tokens` from scratch and returns the final token's logits (used by parity tests).
    pub fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::Context("empty token sequence".into()));
        }
        self.scratch_eval(|e| e.eval_logits_inner(tokens))
    }

    fn eval_logits_inner(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0); // a vision slot may have left a non-zero delta
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let res = self.exec.forward_batch(
            tokens,
            0,
            &pages,
            Out {
                logits: true,
                hidden: false,
            },
        );
        let logits = self.exec.logits().to_vec();
        self.pager.release(&pages);
        res?;
        Ok(logits)
    }

    /// Evaluates `tokens` once and calls `f(pos, logits)` after each of the `steps` tokens from every depth in `depths`
    /// (ascending): the prediction for `tokens[pos + 1]` with `pos + 1` tokens of context.
    pub fn eval_at_depths(
        &mut self,
        tokens: &[u32],
        depths: &[usize],
        steps: usize,
        f: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), EngineError> {
        self.scratch_eval(|e| {
            e.exec.reset_recurrent()?;
            let _ = e.exec.set_rope_delta(0);
            let pages = e.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
            let mut at = 0;
            let mut run = || -> Result<(), EngineError> {
                for &d in depths {
                    if d > at {
                        let out = Out {
                            logits: false,
                            hidden: false,
                        };
                        e.exec.forward_batch(&tokens[at..d], at, &pages, out)?;
                        at = d;
                    }
                    for _ in 0..steps.min(tokens.len().saturating_sub(at + 1)) {
                        let out = Out {
                            logits: true,
                            hidden: false,
                        };
                        e.exec.forward(tokens[at], at, &pages, out)?;
                        f(at, e.exec.logits());
                        at += 1;
                    }
                }
                Ok(())
            };
            let r = run();
            e.pager.release(&pages);
            r
        })
    }

    /// Mean-pooled, L2-normalized hidden state of `text`, plus the number of tokens it ran.
    pub fn embed_text(&mut self, text: &str) -> Result<(Vec<f32>, usize), EngineError> {
        self.scratch_eval(|e| e.embed_text_inner(text))
    }

    fn embed_text_inner(&mut self, text: &str) -> Result<(Vec<f32>, usize), EngineError> {
        let mut tokens = self.tokenizer.encode(text, true, false);
        if tokens.is_empty() {
            if let Some(b) = self.tokenizer.bos() {
                tokens.push(b);
            } else {
                tokens.push(0);
            }
        }
        self.check_tokens(&tokens)?;
        if tokens.len() > self.max_ctx {
            tokens.truncate(self.max_ctx);
        }
        self.exec.reset_recurrent()?;
        let _ = self.exec.set_rope_delta(0); // a vision slot may have left a non-zero delta
        let pages = self.alloc_pages(tokens.len().div_ceil(PAGE_TOKENS))?;
        let mut sum = vec![0f32; self.cfg.n_embd];
        let mut res = Ok(());
        for (pos, &tok) in tokens.iter().enumerate() {
            if let Err(e) = self.exec.forward(
                tok,
                pos,
                &pages,
                Out {
                    logits: false,
                    hidden: true,
                },
            ) {
                res = Err(e);
                break;
            }
            for (s, &h) in sum.iter_mut().zip(self.exec.hidden()) {
                *s += h;
            }
        }
        self.pager.release(&pages);
        res?;
        let n = tokens.len() as f32;
        for s in &mut sum {
            *s /= n;
        }
        let norm = sum.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for s in &mut sum {
            *s /= norm;
        }
        Ok((sum, tokens.len()))
    }
}

#[cfg(test)]
mod tests;
