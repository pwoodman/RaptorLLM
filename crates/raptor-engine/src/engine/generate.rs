//! One request at a time: prompt evaluation and the decode loop with drafts.

use super::*;

#[cfg(test)]
#[path = "constrained_drive_tests.rs"]
mod constrained_drive_tests;

/// A single-request generation between two tokens: what `decode_solo` starts from, after a prompt or from a slot.
pub(super) struct SoloState {
    pub(super) tokens: Vec<u32>,
    pub(super) eval_len: usize,
    pub(super) pages: Vec<u32>,
    has_images: bool,
    cache_keys: Vec<u32>,
    pub(super) prompt_len: usize,
    pub(super) dropped: usize,
    pub(super) cache_n: usize,
    pub(super) prefill_eval_n: usize,
    pub(super) prompt_ms: f64,
    pub(super) first_token_at: Option<Instant>,
    pub(super) t_dec: Instant,
    pub(super) sampler: Sampler,
    pub(super) detok: IncrementalDetokenizer,
    json_g: Option<JsonGate>,
    think_gov: Option<ThinkingGovernor>,
    pub(super) stopf: StopFilter,
    pub(super) gen_tokens: Vec<u32>,
    pub(super) full_text: String,
    logits: Vec<f32>,
    lp_out: Vec<TokenLogprob>,
    forced_tok: Option<u32>,
    use_mtp: bool,
    mtp_pos: usize,
    /// `None`: no hidden row to draft from yet, the first step runs without a draft.
    hidden: Option<Vec<f32>>,
    pub(super) counts: DraftBreakdown,
    mtp_drafted: usize,
    mtp_accepted: usize,
    drafting: profile::DraftProfile,
    drive_prior: Option<super::speculation_mask::DrivePrior>,
    use_dflash: bool,
    /// Turn-start or end-of-prompt snapshot for the next turn.
    pending_snap: Option<(Vec<u32>, Vec<u8>)>,
}

/// Free VRAM (bytes) left for the KV cache after loading `weight_bytes` of weights, from the
/// amdgpu sysfs counters. Keeps a margin for activations, staging, scratch and other apps.
/// Returns None when no AMD GPU telemetry is available (no clamping is applied then).
/// MTP drafter from another GGUF (`RAPTOR_MTP_FROM`): same architecture, width, layer count and
/// vocabulary as the loaded model, with a NextN layer.
/// Log-softmax data for `tok` and the `k` most likely tokens of `raw` logits.
pub(super) fn token_logprob(tokenizer: &Tokenizer, raw: &[f32], tok: u32, k: usize) -> TokenLogprob {
    let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = raw.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max as f64 + sum.ln();
    let lp = |i: usize| (raw[i] as f64 - lse) as f32;
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
    if k > 0 {
        for (i, &x) in raw.iter().enumerate() {
            if top.len() == k && x <= top[k - 1].1 {
                continue;
            }
            let pos = top.iter().position(|&(_, v)| x > v).unwrap_or(top.len());
            top.insert(pos, (i, x));
            top.truncate(k);
        }
    }
    TokenLogprob {
        token: tok,
        bytes: tokenizer.token_bytes(tok),
        logprob: raw.get(tok as usize).map_or(f32::NEG_INFINITY, |_| lp(tok as usize)),
        top: top
            .into_iter()
            .map(|(i, _)| (i as u32, tokenizer.token_bytes(i as u32), lp(i)))
            .collect(),
    }
}

/// Tokens per DFlash draft on LFM3. A plain step of this small model costs no more than two or three more rows in a verify,
/// and a verify of up to 8 rows reads each weight once, so short drafts win over the drafter's full block of 15.
pub(super) const HYBRID_DFLASH_DRAFTS: usize = 7;

/// Default drafted tokens per prompt-lookup step (and starting length for adaptive lookup).
pub(super) const LOOKUP_MAX_DRAFTS: usize = 3;
/// Peak drafted tokens per adaptive prompt-lookup step on pure-attention Vulkan models
/// (`1 + 7 = 8` fits in a single `qmv_q8` / `qmvm` `MAXB = 8` pass with 0 recurrent snapshot VRAM).
pub(super) const LOOKUP_MAX_DRAFTS_ADAPTIVE: usize = 7;

/// Sliding-window executors allow up to seven lookup drafts plus the current input.
const MAX_VERIFY_SPAN: usize = LOOKUP_MAX_DRAFTS_ADAPTIVE + 1;

/// Report complete verification batches together, without formatting anything on the hot path.
struct DecodeProgress {
    started: Instant,
    last: usize,
    totals: [usize; 4],
}
impl DecodeProgress {
    fn record(&mut self, total: usize, current: [usize; 4]) {
        let n = total - self.last;
        if n < 32 {
            return;
        }
        let [proposed, accepted, lookups, hits] = std::array::from_fn(|i| current[i].saturating_sub(self.totals[i]));
        let mut suffix = String::new();
        for (label, good, all) in [("draft", accepted, proposed), ("lookup", hits, lookups)] {
            if all > 0 {
                suffix += &format!(" {label} {good}/{all} ({:.0}%)", 100. * good as f64 / all as f64);
            }
        }
        eprintln!(
            "[speed] decode: {:.1} tok/s (avg over last {n} tok, {total} total){suffix}",
            n as f64 / self.started.elapsed().as_secs_f64()
        );
        self.totals = current;
        self.last = total;
        self.started = Instant::now();
    }
}

/// Prefer a long exact match, then a learned proposal with measured headroom.
/// None leaves the native head or the ordinary prompt lookup in control.
fn choose_span(copy: Option<&[u32]>, room: usize, predict: impl FnOnce(usize) -> Option<Vec<u32>>, cap: usize) -> Option<(Vec<u32>, bool)> {
    if let Some(span) = copy {
        return Some((span.to_vec(), false));
    }
    let n = cap.min(room.saturating_sub(1));
    predict(n).map(|draft| (draft, true))
}

fn emit_token(
    stop: &mut StopFilter,
    text: &mut String,
    token: u32,
    piece: &str,
    send: &mut impl FnMut(u32, &str) -> bool,
) -> Option<FinishReason> {
    let mut keep = true;
    let stopped = stop.push_with(piece, |visible| {
        text.push_str(visible);
        keep = send(token, visible);
    });
    if stopped {
        Some(FinishReason::Stop)
    } else if !keep {
        Some(FinishReason::Cancelled)
    } else {
        None
    }
}

#[test]
fn emitted_split_stop_preserves_stream_and_stop_precedence() {
    let mut stop = StopFilter::new(&["END".into()]);
    let mut text = String::new();
    let mut events = Vec::new();
    let mut send = |token, visible: &str| {
        events.push((token, visible.to_string()));
        token != 3
    };
    assert_eq!(emit_token(&mut stop, &mut text, 1, "aE", &mut send), None);
    assert_eq!(emit_token(&mut stop, &mut text, 2, "N", &mut send), None);
    assert_eq!(emit_token(&mut stop, &mut text, 3, "Dhidden", &mut send), Some(FinishReason::Stop));
    assert_eq!(text, "a");
    assert_eq!(events, vec![(1, "a".into()), (2, "".into()), (3, "".into())]);
    assert_eq!(stop.matched(), Some("END"));
}

pub(super) fn drain_visible_tail(detok: &mut IncrementalDetokenizer, stopf: &mut StopFilter) -> String {
    if stopf.stopped() {
        return String::new();
    }
    let (mut tail, _) = stopf.push(&detok.flush());
    tail.push_str(&stopf.flush());
    tail
}

impl NativeEngine {
    /// Generates completion tokens with Radix KV prefix reuse and calls `on_chunk` for each decoded UTF-8 piece.
    /// Returning `false` from `on_chunk` cancels generation cleanly.
    pub(super) fn live_stats_enabled() -> bool {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::env::var("RAPTOR_LIVE_STATS").map_or(true, |v| v != "0"))
    }

    pub fn generate<F>(&mut self, req: &GenRequest, on_chunk: F) -> Result<GenResult, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        // Slots opened earlier may have left a RoPE offset behind.
        let _ = self.exec.set_rope_delta(0);
        let res = self.generate_impl(req, None, on_chunk, None).map(|g| self.finished(g));
        if !req.images.is_empty() {
            // The RoPE position offset of an image request must not leak into the next request.
            let _ = self.exec.set_rope_delta(0);
        }
        res
    }

    /// Paired measurements on the same loaded target. Pretokenized input must include any BOS.
    /// Leave native speculation enabled in both arms and restore Drive even on generation errors.
    pub fn benchmark_generation(&mut self, req: &GenRequest, ids: Option<&[u32]>, drive: bool) -> Result<GenResult, EngineError> {
        self.clear_kv();
        let _ = self.exec.set_rope_delta(0);
        let saved = if drive { None } else { self.raptor.take() };
        let result = self.generate_impl(req, ids, |_, _| true, None).map(|g| self.finished(g));
        if !drive {
            self.raptor = saved;
        }
        result
    }

    /// `generate` that moves to a slot as soon as `yield_now` returns true (asked between tokens), so that a request
    /// arriving during a long answer does not wait for its end. Nothing is evaluated again and the output does not
    /// change. Only for models where `can_hand_over` is true; others, and image requests, run to the end.
    pub fn generate_yielding<F>(&mut self, req: &GenRequest, on_chunk: F, yield_now: &dyn Fn() -> bool) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        if !self.can_hand_over() || !req.images.is_empty() {
            return self.generate(req, on_chunk).map(Box::new).map(Generated::Done);
        }
        // Slots opened earlier may have left a RoPE offset behind.
        let _ = self.exec.set_rope_delta(0);
        self.generate_impl(req, None, on_chunk, Some(yield_now))
    }

    /// Whether a running single-request generation can continue in a slot. A hybrid model's recurrent state moves along
    /// (Qwen4: with its drafter's caches); without device memory for a second one the run goes on to its end.
    pub fn can_hand_over(&self) -> bool {
        self.supports_multi_slot()
    }

    /// Whether a lone request may start on the single-request path right after requests overlapped: it can move to a slot
    /// again, and finds its earlier turns there. Not with `RAPTOR_QWEN4_SLOT_PREFIX=1`, which keeps them for slots.
    pub fn solo_after_overlap(&self) -> bool {
        self.can_hand_over() && !(self.cfg.arch == "qwen4exp" && slot_prefix_enabled())
    }

    /// Whether the single-request path drafts with the model's MTP head for `req`.
    fn solo_mtp_ok(&self, req: &GenRequest, has_images: bool) -> bool {
        ((self.mtp.is_some() && !has_images) || self.native_mtp)
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
            // Sampled decoding is lossless too: the next token is sampled from the target model's
            // own logits and the draft is accepted only if it equals that sample.
            && std::env::var("RAPTOR_DISABLE_MTP").is_err()
    }

    /// Whether a slot that runs alone again is better off on the single-request path: where drafts (an MTP head of its
    /// own file, a draft model, prompt lookup) exist only there. Qwen4 slots draft themselves; DFlash needs every row.
    pub fn can_resume_solo(&self, slot: &ActiveSlot, req: &GenRequest) -> bool {
        self.slots_only_when_concurrent(req)
            && self.can_hand_over()
            && !self.native_mtp
            && !self.hybrid_pending
            && (self.cfg.is_hybrid || !self.has_dflash())
            && (self.solo_mtp_ok(req, false) || self.draft.is_some() || self.prompt_lookup || self.exec.self_drafts() > 0)
            && self.verify_cap > 0
            && !slot.done
            && slot.pager_epoch == self.pager_epoch
            && slot.cache_keys.is_empty()
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none()
            && req.images.is_empty()
    }

    /// The way back from `generate_yielding`: continues a slot, opened for `req`, on the single-request path.
    pub fn resume_solo<F>(
        &mut self,
        slot: ActiveSlot,
        req: &GenRequest,
        on_chunk: F,
        yield_now: &dyn Fn() -> bool,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.exec.set_request_control(Some(req.control.clone()));
        let result = self.resume_solo_controlled(slot, req, on_chunk, yield_now);
        self.exec.set_request_control(None);
        if result.is_err() {
            self.invalidate_interrupted_solo();
        }
        result
    }

    fn resume_solo_controlled<F>(
        &mut self,
        mut slot: ActiveSlot,
        req: &GenRequest,
        mut on_chunk: F,
        yield_now: &dyn Fn() -> bool,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let _ = self.exec.set_rope_delta(0);
        if let Some(id) = slot.rec_slot.take() {
            let r = self.exec.slot_state_load(id);
            self.release_rec_slot(id);
            if let Err(e) = r {
                let tail = slot.drain_tail();
                if !tail.is_empty() {
                    let _ = on_chunk(0, &tail);
                }
                self.pager.release(&slot.pages);
                self.swa_end(slot.swa_lease.take(), None);
                return Err(e);
            }
        }
        if let Some(l) = slot.swa_lease.take() {
            self.swa_solo = Some(l);
            self.exec.set_swa_lease(l);
        }
        let use_mtp = self.solo_mtp_ok(req, false);
        // The drafter still holds the rows from before the hand-over; the tokens since then are missing in its context.
        let mtp_pos = slot.solo_mtp_pos.unwrap_or_else(|| {
            if let Some(m) = &mut self.mtp {
                m.reset();
            }
            0
        });
        let st = SoloState {
            tokens: slot.tokens,
            eval_len: slot.eval_len,
            pages: slot.pages,
            has_images: false,
            cache_keys: Vec::new(),
            prompt_len: slot.prompt_len,
            dropped: slot.dropped,
            cache_n: slot.cache_n,
            prefill_eval_n: slot.prefill_eval_n,
            prompt_ms: slot.prompt_ms,
            first_token_at: slot.first_token_at,
            t_dec: slot.t_dec,
            sampler: slot.sampler,
            detok: slot.detok,
            json_g: slot.json_g,
            think_gov: slot.think_gov,
            stopf: slot.stopf,
            gen_tokens: slot.gen_tokens,
            full_text: slot.full_text,
            logits: slot.logits,
            lp_out: slot.logprobs,
            forced_tok: slot.forced_tok,
            use_mtp,
            mtp_pos,
            hidden: None,
            counts: slot.counts,
            mtp_drafted: slot.mtp_drafted,
            mtp_accepted: slot.mtp_accepted,
            drafting: slot.drafting,
            drive_prior: slot.drive_prior,
            use_dflash: false,
            pending_snap: slot.park_snap.take().flatten(),
        };
        let r = self.decode_solo(req, st, on_chunk, Some(yield_now));
        self.end_solo_lease();
        r
    }

    /// A lease still held after a run belongs to one that did not finish normally: free it.
    fn end_solo_lease(&mut self) {
        if let Some(l) = self.swa_solo.take() {
            self.swa_end(Some(l), None);
        }
    }

    pub(super) fn finished(&mut self, g: Generated) -> GenResult {
        match g {
            Generated::Done(r) => *r,
            Generated::Slot(s) => self.close_slot(*s),
        }
    }

    /// Refuses a prompt with a token the model has no embedding for: a tuned model whose tokenizer gained tokens without
    /// the embedding table being resized. Only prompts that use such a token are affected.
    pub(super) fn check_tokens(&self, tokens: &[u32]) -> Result<(), EngineError> {
        match tokens.iter().find(|&&t| t as usize >= self.cfg.n_vocab) {
            Some(&t) => Err(EngineError::Unsupported(format!(
                "the prompt uses token {t} ({:?}), but the model has embeddings for {} tokens only",
                self.tokenizer.token_text(t).unwrap_or("?"),
                self.cfg.n_vocab
            ))),
            None => Ok(()),
        }
    }

    /// `prompt_tokens`: a pre-tokenized prompt used instead of `req.prompt` (no BOS is added).
    pub(super) fn generate_impl<F>(
        &mut self,
        req: &GenRequest,
        prompt_tokens: Option<&[u32]>,
        on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        self.exec.set_request_control(Some(req.control.clone()));
        let r = req
            .control
            .check()
            .and_then(|()| self.generate_impl_inner(req, prompt_tokens, on_chunk, yield_now));
        self.exec.set_request_control(None);
        self.end_solo_lease();
        if r.is_err() {
            self.invalidate_interrupted_solo();
        }
        r
    }

    fn generate_impl_inner<F>(
        &mut self,
        req: &GenRequest,
        prompt_tokens: Option<&[u32]>,
        on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let PromptInput {
            tokens,
            spans,
            cache_keys,
            dropped,
        } = self.prepare_prompt(req, prompt_tokens)?;
        let has_images = !spans.is_empty();
        // Prefix match via RadixPager: never match the very last token so we always get fresh logits for it.
        // Hybrid models can only resume at a page boundary where a recurrent-state snapshot exists.
        let (mut cache_n, mut pages) = if has_images && self.cfg.is_hybrid {
            // Hybrid executors keep one sequence's state: nothing of an earlier prompt is reusable here (the live one
            // is parked first where the executor can).
            if !self.rec_ok {
                self.park_live()?;
            }
            (0, Vec::new())
        } else if has_images {
            let pm = self.pager.match_prefix(&cache_keys[..cache_keys.len().saturating_sub(1)]);
            (pm.matched_tokens, pm.pages)
        } else {
            self.match_prefix_for_prompt(&tokens)?
        };
        if cache_n == 0 && !has_images && dropped == 0 && self.cfg.arch == "qwen4exp" {
            match self.exec.restore_disk_prefix(&self.model_revision, &tokens) {
                Ok(Some((len, state))) => {
                    cache_n = len;
                    self.linear_snap = Some((tokens[..len].to_vec(), state));
                }
                Ok(None) => (),
                Err(err) => {
                    eprintln!("raptor: Qwen disk prefix unavailable: {err}");
                    self.linear_snap = None;
                    self.exec.reset_recurrent()?;
                    req.control.check()?;
                }
            }
        }
        let (swa_lease, cache_n) = self.swa_begin(&tokens, has_images, cache_n, &mut pages)?;
        if let Some(l) = swa_lease {
            self.swa_solo = Some(l);
            self.exec.set_swa_lease(l);
        }

        // Qwen4 on Vulkan sizes its caches to the context in use: grow for this prompt, or shrink back after a long one.
        if let Err(e) = self.exec.reserve_context(tokens.len() + req.max_tokens.min(256), cache_n == 0) {
            self.pager.release(&pages);
            return Err(e);
        }

        // Image prompts draft with the executor's own MTP head (Qwen4; the drafter is warmed from the text after the
        // last image). The separate `MtpDrafter` path has not been checked with images, so it still skips them.
        let use_mtp = self.solo_mtp_ok(req, has_images);
        if let Some(m) = &mut self.mtp {
            m.reset();
        }
        let _ = self.exec.take_layer_taps();
        let mut drafting = profile::DraftProfile::default();
        if std::env::var("RAPTOR_STEP_TRACE").is_ok_and(|v| v == "1") {
            let mut trace = Box::<profile::DecodeTrace>::default();
            trace.before_layers = crate::expert_cache::counter_read_scope(|| self.exec.expert_cache_layers()).unwrap_or_default();
            drafting.trace = Some(trace);
        }
        let t_prefill = Instant::now();
        let prompt_len = tokens.len();
        if prompt_len > 0 {
            if let Err(e) = ensure_page(&mut self.pager, &mut pages, prompt_len - 1) {
                self.pager.release(&pages);
                return Err(e);
            }
        }
        let mut mid_snap: Option<(Vec<u32>, Vec<u8>)> = None;
        if has_images && self.cfg.is_hybrid {
            // A hybrid executor holds one sequence's state: an image prompt starts from scratch, and whatever
            // state the cached text prefix described is gone afterwards.
            if let Err(e) = self.exec.reset_recurrent() {
                self.pager.release(&pages);
                return Err(e);
            }
            self.linear_cached.clear();
            self.linear_snap = None;
            self.linear_edit = None;
        }
        let mut mtp_pos = 0usize;
        if has_images {
            // The drafter is warmed from the text after the last image (the image rows have no token ids to pair
            // with), so a question about the picture, the usual shape of such a prompt, still drafts from context.
            match self.prefill_with_images(&tokens, &spans, &req.images, &pages, cache_n, use_mtp) {
                Ok(Some((seg_start, rows))) if rows.len() == prompt_len - seg_start && prompt_len - seg_start >= 2 => {
                    let win_start = prompt_len.saturating_sub(256).max(seg_start);
                    let tail_rows = &rows[win_start - seg_start..];
                    let warm_start = drafting.trace.as_ref().map(|_| Instant::now());
                    let n_rows = prompt_len - 1 - win_start;
                    if self.native_mtp {
                        if let Ok(n) = self
                            .exec
                            .mtp_warm(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos)
                        {
                            mtp_pos += n;
                        }
                    }
                    if let (Some(trace), Some(start)) = (&mut drafting.trace, warm_start) {
                        trace.warmup_ms = start.elapsed().as_secs_f64() * 1000.;
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    self.pager.release(&pages);
                    return Err(e);
                }
            }
        } else if cache_n < prompt_len {
            let snap_points = self.plan_snap_points(&tokens, cache_n);
            // Warm the drafter on the evaluated suffix only: a prefix-cache hit has no hidden rows for the
            // cached part, but the drafter's window is the last 256 tokens anyway.
            let collect_mtp = use_mtp && prompt_len >= 2 && prompt_len - cache_n >= 2;
            let win_start = prompt_len.saturating_sub(256).max(cache_n);
            let mut tail_rows: Vec<Vec<f32>> = Vec::new();
            let mut rows_ok = collect_mtp;
            let mut seg_start = cache_n;
            let mut bounds = snap_points.clone();
            // Linear-state models without recurrent snapshots (Qwen4) keep one state per request, taken just before
            // the final assistant turn: the next chat turn re-renders that turn, but not the text before it.
            let linear_snap_at = self.linear_snap_point(&tokens, cache_n, has_images);
            let edit_at = linear_snap_at
                .filter(|_| self.cfg.arch == "qwen4exp")
                .and_then(|k| prefix::edit_checkpoint(k, cache_n, self.exec.prefill_chunk_tokens()));
            if let Some(k) = edit_at {
                bounds.push(k);
            }
            if let Some(k) = linear_snap_at {
                bounds.push(k);
                bounds.sort_unstable();
                bounds.dedup();
            }
            bounds.push(prompt_len);
            if !self.exec.has_interruptible_prefill() {
                let chunk = self.exec.prefill_chunk_tokens().clamp(1, 64);
                let mut bounded = Vec::new();
                let mut start = cache_n;
                for end in bounds {
                    while end.saturating_sub(start) > chunk {
                        start += chunk;
                        bounded.push(start);
                    }
                    bounded.push(end);
                    start = end;
                }
                bounds = bounded;
            }
            for &seg_end in &bounds {
                if let Err(e) = req.control.check() {
                    self.pager.release(&pages);
                    return Err(e);
                }
                let is_last = seg_end == prompt_len;
                let seg = &tokens[seg_start..seg_end];
                req.control.set_prefill_boundary(true);
                let res: Result<(), EngineError> = if collect_mtp && seg_end > win_start {
                    match self.exec.forward_batch_collect_hiddens_tail(seg, seg_start, &pages, 256) {
                        Ok(h) => {
                            if h.len() == seg.len() {
                                let skip = win_start.saturating_sub(seg_start);
                                tail_rows.extend(h.into_iter().skip(skip));
                            } else {
                                rows_ok = false;
                            }
                            Ok(())
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    let out = if is_last {
                        Out {
                            logits: true,
                            hidden: use_mtp,
                        }
                    } else {
                        Out {
                            logits: false,
                            hidden: false,
                        }
                    };
                    // One token goes through the decode step, which records the drafter's rows only when asked to.
                    #[cfg(feature = "vulkan")]
                    self.exec.set_tap_steps(self.dflash.is_some());
                    let r = self.exec.forward_batch(seg, seg_start, &pages, out);
                    self.exec.set_tap_steps(false);
                    r
                };
                req.control.set_prefill_boundary(false);
                if let Err(e) = res {
                    self.pager.release(&pages);
                    return Err(e);
                }
                if let Err(e) = req.control.check() {
                    self.pager.release(&pages);
                    return Err(e);
                }
                if !is_last {
                    // Recurrent snapshots are keyed by page; the Qwen4 linear-state point need not be page-aligned.
                    if snap_points.contains(&seg_end) {
                        self.store_snapshot(&tokens, seg_end);
                    }
                    if linear_snap_at == Some(seg_end) || edit_at == Some(seg_end) {
                        match self.exec.export_linear_state() {
                            Ok(b) => {
                                let snap = b.map(|b| (tokens[..seg_end].to_vec(), b));
                                if edit_at == Some(seg_end) {
                                    self.linear_edit = snap;
                                } else {
                                    mid_snap = snap;
                                }
                            }
                            Err(e) => {
                                self.pager.release(&pages);
                                return Err(e);
                            }
                        }
                    }
                }
                seg_start = seg_end;
            }
            if collect_mtp && rows_ok && tail_rows.len() == prompt_len - win_start {
                let warm_start = drafting.trace.as_ref().map(|_| Instant::now());
                let n_rows = prompt_len - 1 - win_start;
                if let Some(m) = self.mtp.as_mut() {
                    if let Ok(n) = m.warmup_kv_batch(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos) {
                        mtp_pos += n;
                    }
                } else if self.native_mtp {
                    if let Ok(n) = self
                        .exec
                        .mtp_warm(&tail_rows[..n_rows], &tokens[win_start + 1..prompt_len], mtp_pos)
                    {
                        mtp_pos += n;
                    }
                }
                if let (Some(trace), Some(start)) = (&mut drafting.trace, warm_start) {
                    trace.warmup_ms = start.elapsed().as_secs_f64() * 1000.;
                }
            }
        }
        let pending_snap = if !has_images && !self.rec_ok && end_snap_arch(&self.cfg.arch) && prompt_len > 1 {
            match self.exec.export_linear_state() {
                Ok(b) => b.map(|b| (tokens[..prompt_len].to_vec(), b)),
                Err(e) => {
                    self.pager.release(&pages);
                    return Err(e);
                }
            }
        } else {
            mid_snap
        };
        #[cfg(feature = "vulkan")]
        let use_dflash = if let Some(df) = self.dflash.as_mut() {
            let taps = self.exec.take_layer_taps();
            let feat_dim = df.target_layers().len() * self.cfg.n_embd;
            let n_tapped = taps.len().checked_div(feat_dim).unwrap_or(0);
            let prefix_ok = df.try_reuse_prefix(&tokens[..cache_n]);
            if !has_images
                && !req.json_mode
                && req.thinking.is_none()
                && req.logprobs.is_none()
                && self.verify_cap > 0
                && prefix_ok
                && n_tapped > 0
            {
                let pos0 = prompt_len.saturating_sub(n_tapped);
                match df.inject(&taps, &tokens[pos0..pos0 + n_tapped], pos0, n_tapped) {
                    Ok(()) => true,
                    Err(e) => {
                        eprintln!("raptor: dflash inject failed ({e}); disabling for this turn");
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(feature = "vulkan"))]
        let use_dflash = false;
        let prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        if let Some(trace) = &mut drafting.trace {
            trace.prefill_layers = crate::expert_cache::counter_read_scope(|| self.exec.expert_cache_layers()).unwrap_or_default();
        }
        let prefill_eval_n = prompt_len - cache_n;
        if Self::live_stats_enabled() {
            let secs = prompt_ms / 1000.0;
            eprintln!(
                "[speed] prefill: {} tok in {:.2}s = {:.1} tok/s{}",
                prefill_eval_n,
                secs,
                if secs > 0.0 { prefill_eval_n as f64 / secs } else { 0.0 },
                if cache_n > 0 {
                    format!(" (cache {} tok)", cache_n)
                } else {
                    String::new()
                }
            );
        }

        // Register full prompt pages in Radix tree right away. Hybrid models without recurrent-state
        // snapshots never reuse a prefix, so registering would only pin pages until evicted.
        if has_images {
            if !self.cfg.is_hybrid {
                self.pager.insert_prefix(&cache_keys, &pages);
            }
        } else if !self.cfg.is_hybrid || self.rec_ok {
            self.pager.insert_prefix(&tokens, &pages);
        }

        let mut sampler = Sampler::new(req.sampler.clone());
        for &t in &tokens {
            sampler.accept(t);
        }
        let in_think = self.prompt_in_think(&tokens);
        let json_g = req
            .json_mode
            .then(|| JsonGate::new(in_think, self.tokenizer.token_id("</think>"), req.json_schema.as_deref()));
        let think_gov = req
            .thinking
            .as_ref()
            .and_then(|tc| ThinkingGovernor::for_model(&self.tokenizer, &tokens, tc.max_tokens));

        let hidden = if use_mtp { self.exec.hidden().to_vec() } else { Vec::new() };
        let st = SoloState {
            tokens,
            eval_len: prompt_len,
            pages,
            has_images,
            cache_keys,
            prompt_len,
            dropped,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            first_token_at: None,
            t_dec: Instant::now(),
            sampler,
            detok: IncrementalDetokenizer::new(),
            json_g,
            think_gov,
            stopf: StopFilter::new(&req.stop),
            gen_tokens: Vec::new(),
            full_text: String::new(),
            logits: self.exec.logits().to_vec(),
            lp_out: Vec::new(),
            forced_tok: None,
            use_mtp,
            mtp_pos,
            hidden: Some(hidden),
            counts: Default::default(),
            mtp_drafted: 0,
            mtp_accepted: 0,
            drafting,
            drive_prior: self.raptor.as_ref().and_then(super::speculation_mask::DrivePrior::start),
            use_dflash,
            pending_snap,
        };
        if self.cfg.canvas.is_some() {
            return self.decode_canvas(req, st, on_chunk).map(Box::new).map(Generated::Done);
        }
        self.decode_solo(req, st, on_chunk, yield_now)
    }

    /// The decode loop of the single-request path, with the end of the generation.
    fn decode_solo<F>(
        &mut self,
        req: &GenRequest,
        st: SoloState,
        mut on_chunk: F,
        yield_now: Option<&dyn Fn() -> bool>,
    ) -> Result<Generated, EngineError>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let SoloState {
            mut tokens,
            mut eval_len,
            mut pages,
            has_images,
            cache_keys,
            prompt_len,
            dropped,
            cache_n,
            prefill_eval_n,
            prompt_ms,
            mut first_token_at,
            t_dec,
            mut sampler,
            mut detok,
            mut json_g,
            mut think_gov,
            mut stopf,
            mut gen_tokens,
            mut full_text,
            logits: mut logits_buf,
            mut lp_out,
            mut forced_tok,
            use_mtp,
            mut mtp_pos,
            hidden,
            mut counts,
            mut mtp_drafted,
            mut mtp_accepted,
            mut drafting,
            mut drive_prior,
            mut use_dflash,
            pending_snap,
        } = st;
        let mut device_sample_pending = false;
        // Cleared once a step has given the hidden row that MTP drafts start from.
        let mut no_hidden = hidden.is_none();
        let mut hidden_buf = hidden.unwrap_or_default();
        self.exec.set_tap_steps(use_dflash);
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
            df.gate.new_turn();
        }
        let mut progress = Self::live_stats_enabled().then(|| DecodeProgress {
            started: Instant::now(),
            last: gen_tokens.len(),
            totals: [mtp_drafted, mtp_accepted, 0, 0],
        });
        let mut finish = FinishReason::Length;
        // Set when the recurrent state ran past the kept tokens and could not be rolled back (an early exit right
        // after a verify): the end state then must not be offered for in-place reuse.
        let mut linear_dirty = false;
        let pure_greedy = req.sampler.temperature <= 0.0
            && (req.sampler.repeat_penalty - 1.0).abs() < 1e-6
            && req.sampler.presence_penalty == 0.0
            && req.sampler.frequency_penalty == 0.0
            && json_g.is_none()
            && think_gov.is_none()
            && req.logprobs.is_none()
            && !use_mtp;
        let prof_mtp = std::env::var("RAPTOR_MTP_PROFILE").is_ok();
        let mtp_fill_gaps = std::env::var("RAPTOR_MTP_NOFILL").is_err();
        // Greedy MTP drafts per step (chained through the drafter's own hidden state).
        let (mut chain_ema, mut mtp_step) = (0.6f32, 0usize);
        let n_drafts = if self.native_mtp || self.mtp.as_ref().is_some_and(|m| m.has_gpu()) {
            super::mtp_draft_depth().min(self.verify_cap.max(1))
        } else {
            1
        };
        // MTP verification may use device-side argmax when sampling is plain greedy.
        let verify_greedy = req.sampler.temperature <= 0.0
            && (req.sampler.repeat_penalty - 1.0).abs() < 1e-6
            && req.sampler.presence_penalty == 0.0
            && req.sampler.frequency_penalty == 0.0
            && json_g.is_none()
            && think_gov.is_none()
            && req.logprobs.is_none();
        let (mut ms_draft, mut ms_v2, mut ms_rej) = (0.0f64, 0.0f64, 0.0f64);
        // Prompt-lookup drafting for models without an MTP drafter: propose the tokens that
        // followed the most recent earlier occurrence of the current n-gram, verified by the same
        // batched pass as MTP drafts (lossless). Backs off while proposals keep being rejected.
        let use_draft = self.draft.is_some();
        let grammar_drafts = std::env::var("RAPTOR_GRAMMAR_DRAFTS").is_ok_and(|v| v == "1");
        let logprob_drafts = std::env::var("RAPTOR_LOGPROBS_DRAFTS").is_ok_and(|v| v == "1");
        let thinking_drafts = std::env::var("RAPTOR_THINKING_DRAFTS").is_ok_and(|v| v == "1");
        let mut use_lookup = self.mtp.is_none()
            && !self.native_mtp
            && (!req.json_mode || (grammar_drafts && !use_draft && !use_dflash && self.exec.self_drafts() == 0))
            && (req.thinking.is_none() || (thinking_drafts && !use_draft && !use_dflash && self.exec.self_drafts() == 0))
            && (req.logprobs.is_none() || (logprob_drafts && !use_draft && !use_dflash && self.exec.self_drafts() == 0))
            && (self.prompt_lookup || use_draft || use_dflash || self.exec.self_drafts() > 0)
            && self.verify_cap > 0;
        let mut use_self = self.exec.self_drafts() > 0;
        let block_rows = if verify_greedy
            && self.prompt_lookup
            && !has_images
            && !use_draft
            && !use_dflash
            && !use_self
            && self.mtp.is_none()
            && self.verify_cap > 0
            && req.logprobs.is_none()
        {
            self.exec.lookup_block_rows()
        } else {
            0
        };
        let mut numbered_sources: Vec<_> = if block_rows >= 64 && dropped == 0 {
            req.numbered_lookup_sources
                .iter()
                .map(|text| self.tokenizer.encode(text, false, false))
                .collect()
        } else {
            Vec::new()
        };
        let mut block_retry = 0;
        // Keep the existing sampler, grammar, external drafter and image contracts.
        // The recurrent checkpoint path can only return argmax rows.
        let route = self.raptor.as_ref().and_then(|d| d.route(&req.prompt, &self.tokenizer));
        let constrained = route.is_some() && json_g.is_some();
        let drive_with_model = std::env::var("RAPTOR_DRIVE_DRAFT_MODEL").is_ok_and(|v| v == "1")
            && self.mtp.is_none()
            && !self.native_mtp
            && !req.json_mode
            && req.thinking.is_none()
            && req.logprobs.is_none();
        let mut drive_cap = if self.raptor.is_some()
            && self.prompt_lookup
            && !has_images
            && (!use_draft || drive_with_model)
            && !use_dflash
            && !use_self
            && (req.logprobs.is_none() || logprob_drafts)
            && (!req.json_mode || (grammar_drafts && constrained))
            && (req.thinking.is_none() || thinking_drafts)
        {
            self.verify_cap.min(5)
        } else {
            0
        };
        let (mut drive_wait, mut drive_misses) = (0usize, 0u32);
        let mut drive_gate = crate::draft_gate::DraftGate::default();
        drive_gate.new_turn();
        let (mut drive_proposed, mut drive_kept) = (0usize, 0usize);
        // Drafts also where plain steps are faster (to compare the two).
        let self_always = ["RAPTOR_SELF_DRAFT", "RAPTOR_ZAYA_DRAFT"]
            .iter()
            .any(|k| std::env::var(k).is_ok_and(|v| v == "always"));
        let lookup_cap = self.draft_cap.min(self.verify_cap);
        // Experiments are bounded by the already reserved verifier. Never allocate
        // more snapshots or activate a source that the request disabled.
        let fixed = crate::draft_gate::fixed_depth()
            .filter(|_| self.native_mtp && use_mtp && verify_greedy && !has_images)
            .map(|k| k.min(n_drafts));
        let greedy_lookup = use_lookup && self.prompt_lookup && !has_images && verify_greedy && !use_self && !use_draft && !use_dflash;
        let ranked = greedy_lookup && std::env::var("RAPTOR_RANKED_LOOKUP").is_ok_and(|s| s == "1");
        let recycle = greedy_lookup && !ranked && crate::lookup::Successors::enabled(std::env::var_os("RAPTOR_RECYCLE_MISS").as_deref());
        let mut successors = None;
        let mut suffix = None;
        let auto = crate::draft_gate::automatic()
            && (use_mtp || use_lookup)
            && fixed.is_none()
            && !has_images
            && !use_draft
            && !use_dflash
            && !use_self
            && !constrained
            && block_rows == 0
            && !ranked
            && (self.native_mtp || self.mtp.is_none());
        let mut native_cost = crate::draft_gate::DepthGate::configured();
        let mut lookup_cost = crate::draft_gate::DepthGate::default();
        let mut drive_cost = crate::draft_gate::DepthGate::configured();
        let mut previous: Option<(Instant, DraftBreakdown)> = None;
        let (mut lk_miss, mut lk_cool) = (0u32, 0u32);
        self.lookup_gate.new_turn();
        self.self_gate.new_turn();
        let mut lk_k = LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1);
        let (mut lk_total_drafted, mut lk_total_accepted) = (0usize, 0usize);

        // Set when the run moves to a slot, with the recurrent-state slot of a hybrid model.
        let mut handed_over: Option<Option<usize>> = None;
        let mut yield_now = yield_now;

        macro_rules! fail_decode {
            ($error:expr) => {{
                let error = $error;
                let tail = drain_visible_tail(&mut detok, &mut stopf);
                if !tail.is_empty() {
                    let _ = on_chunk(0, &tail);
                }
                self.pager.release(&pages);
                return Err(error);
            }};
        }

        'gen: while gen_tokens.len() < req.max_tokens && tokens.len() < self.max_ctx {
            if let Err(e) = req.control.check() {
                fail_decode!(e);
            }
            if let Some(trace) = &mut drafting.trace {
                trace.finish(counts, false);
            }
            // A completed nonterminal step advanced one anchor plus its emitted prefix.
            // Measure only once, after all rollback and catch-up work.
            if let Some((started, before)) = previous.take() {
                let secs = started.elapsed().as_secs_f64();
                if counts.native.proposed > before.native.proposed {
                    let emitted = counts.native.emitted - before.native.emitted;
                    native_cost.observe(counts.native.proposed - before.native.proposed, emitted, secs);
                    // The competing path for a pack is native prediction when available.
                    drive_cost.observe(0, 0, secs / (1 + emitted) as f64);
                } else if counts.lookup.proposed > before.lookup.proposed {
                    lookup_cost.observe(
                        counts.lookup.proposed - before.lookup.proposed,
                        counts.lookup.emitted - before.lookup.emitted,
                        secs,
                    );
                } else if counts.drive.proposed > before.drive.proposed {
                    drive_cost.observe(
                        counts.drive.proposed - before.drive.proposed,
                        counts.drive.emitted - before.drive.emitted,
                        secs,
                    );
                } else if counts.other.proposed == before.other.proposed {
                    native_cost.observe(0, 0, secs);
                    lookup_cost.observe(0, 0, secs);
                    drive_cost.observe(0, 0, secs);
                }
            }
            // Not before the first token: the request that waits would only delay it.
            if !gen_tokens.is_empty() && yield_now.is_some_and(|y| y()) {
                if !self.cfg.is_hybrid {
                    handed_over = Some(None);
                    break;
                }
                let moved = match self.acquire_rec_slot() {
                    Ok(Some(id)) => self
                        .exec
                        .slot_state_save(id)
                        .map(|()| Some(id))
                        .inspect_err(|_| self.release_rec_slot(id)),
                    other => other,
                };
                match moved {
                    Ok(Some(id)) => {
                        handed_over = Some(Some(id));
                        break;
                    }
                    // No memory for another sequence: the waiting request gets its turn after this one.
                    Ok(None) => yield_now = None,
                    Err(e) => {
                        fail_decode!(e);
                    }
                }
            }
            // Raw model logits for the log-probabilities, taken before grammar masks and sampling.
            let raw_logits = req.logprobs.map(|_| logits_buf.clone());
            let validate_device_sample = std::mem::take(&mut device_sample_pending);
            let next_tok = if let Some(ft) = forced_tok.take() {
                ft
            } else if let Some(forced) = think_gov.as_mut().and_then(|g| g.forced_next()) {
                forced
            } else {
                let device = if validate_device_sample {
                    match self.exec.validate_device_sample(sampler.params(), sampler.peek_draw()) {
                        Ok(token) => token,
                        Err(e) if e.is_device_lost() => fail_decode!(e),
                        Err(e) => {
                            eprintln!("raptor: experimental device sampler unavailable: {e}");
                            None
                        }
                    }
                } else {
                    None
                };
                if let Some(jg) = &json_g {
                    jg.mask_logits(&self.tokenizer, &mut logits_buf);
                }
                let reference = sampler.sample(&mut logits_buf);
                if let Some(device) = device {
                    if device != reference {
                        eprintln!("raptor: experimental device sampler disagreed with reference");
                    }
                }
                reference
            };
            if let (Some(k), Some(raw)) = (req.logprobs, &raw_logits) {
                lp_out.push(token_logprob(&self.tokenizer, raw, next_tok, k));
            }

            if self.tokenizer.is_eog(next_tok) {
                finish = FinishReason::Stop;
                break;
            }
            sampler.accept(next_tok);
            if let Some(tg) = &mut think_gov {
                tg.observe(next_tok);
            }
            let bytes = self.tokenizer.token_bytes_ref(next_tok);
            if let Some(jg) = &mut json_g {
                jg.observe(next_tok, bytes);
            }
            let piece = detok.push(bytes);
            first_token_at.get_or_insert_with(Instant::now);
            if let Some(trace) = &mut drafting.trace {
                trace.emitted_target();
            }
            gen_tokens.push(next_tok);
            if let Some(progress) = &mut progress {
                progress.record(gen_tokens.len(), [mtp_drafted, mtp_accepted, lk_total_drafted, lk_total_accepted]);
            }
            tokens.push(next_tok);
            if let Some(reason) = emit_token(&mut stopf, &mut full_text, next_tok, &piece, &mut on_chunk) {
                finish = reason;
                break;
            }
            if gen_tokens.len() >= req.max_tokens {
                break;
            }
            if tokens.len() >= self.max_ctx {
                let shift_on = std::env::var("RAPTOR_CONTEXT_SHIFT").map(|v| v != "0").unwrap_or(true);
                // A server reply ends where a slot would end it, except with a drafter of its own.
                let as_slot = yield_now.is_some() && self.draft.is_none() && !self.has_dflash();
                if !shift_on || as_slot || self.cfg.is_hybrid || has_images || self.max_ctx < 64 {
                    break;
                }
                // Only an unchanged, page-aligned head can retain its original KV; the moved tail
                // depends on both the removed history and its new positions and must be evaluated again.
                let keep_head = (self.max_ctx / 8).clamp(4, 256);
                let drop_n = (self.max_ctx / 4).max(16);
                let tail_start = (keep_head + drop_n).min(tokens.len().saturating_sub(1));
                let mut shifted = Vec::with_capacity(self.max_ctx);
                shifted.extend_from_slice(&tokens[..keep_head]);
                shifted.extend_from_slice(&tokens[tail_start..]);
                let dropped = tokens.len() - shifted.len();
                eprintln!(
                    "raptor: context shift at {} tokens (dropped {dropped}, kept head={keep_head} + tail={})",
                    tokens.len(),
                    shifted.len() - keep_head
                );
                if let Err(e) = req.control.check() {
                    fail_decode!(e);
                }
                let compatible = std::env::var("RAPTOR_CONTEXT_REUSE_HEAD").is_ok_and(|v| v == "1")
                    && matches!(self.cfg.arch.as_str(), "llama" | "qwen2" | "qwen3" | "muse-glimmer")
                    && self.swa.is_none()
                    && !self.linear_reuse()
                    && !use_mtp
                    && self.draft.is_none()
                    && !self.has_dflash();
                let retained = prefix::shift_retained_head(keep_head, eval_len, pages.len(), compatible);
                let retained_pages = retained / PAGE_TOKENS;
                self.pager.release(&pages[retained_pages..]);
                pages.truncate(retained_pages);
                for p in 0..shifted.len() {
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, p) {
                        fail_decode!(e);
                    }
                }
                if let Err(e) = self.exec.forward_batch(
                    &shifted[retained..],
                    retained,
                    &pages,
                    Out {
                        logits: true,
                        hidden: false,
                    },
                ) {
                    fail_decode!(e);
                }
                if let Err(e) = req.control.check() {
                    fail_decode!(e);
                }
                logits_buf.copy_from_slice(self.exec.logits());
                eval_len = shifted.len();
                suffix = None;
                numbered_sources.clear();
                successors = None;
                tokens = shifted;
                continue 'gen;
            }

            let pos = tokens.len() - 1;
            // Multi-draft greedy MTP: draft n tokens (chained), verify all in one batch, accept the
            // longest prefix the target model agrees with, roll recurrent state back to it.
            // Adaptive: a chained draft costs a drafter pass plus a verify row, so it is only used
            // while later drafts are being accepted often enough (EMA of P(draft k+1 | draft k)),
            // with a periodic probe to notice when acceptance recovers.
            mtp_step += 1;
            let ema_thresh = if self.native_mtp { 0.65 } else { 0.5 };
            let t_step = Instant::now();
            if auto {
                previous = Some((t_step, counts));
            }
            let room = req
                .max_tokens
                .saturating_sub(gen_tokens.len() + 1)
                .min(self.max_ctx.saturating_sub(tokens.len() + 1));
            let fallback = fixed.unwrap_or_else(|| crate::draft_gate::chain_depth(n_drafts, chain_ema, ema_thresh, mtp_step));
            let window = if auto && self.native_mtp { self.exec.expert_window() } else { None };
            let limit = crate::draft_gate::safe_depth(n_drafts.min(room), window);
            let nd = if auto && self.native_mtp && use_mtp && !no_hidden && room >= 3 && req.max_tokens >= 16 {
                native_cost.choose(limit, fallback, pos, true)
            } else {
                fallback.min(limit)
            };
            // A first draft already written to the drafter KV by the multi-draft path when that path
            // falls through (chain or verify unavailable): the 2-token path reuses it instead of
            // drafting the same pair again at the next slot.
            let mut pre_draft: Option<u32> = None;
            // Drafting with DFlash only while it is faster than going without (`DraftGate`).
            #[cfg(feature = "vulkan")]
            let dflash_now = use_dflash && self.dflash.as_ref().is_some_and(|d| d.gate.draft_now());
            #[cfg(not(feature = "vulkan"))]
            let dflash_now = false;
            let self_now = use_self && (self_always || self.self_gate.draft_now());
            let drafter_now = dflash_now || self_now;
            let lookup_now = use_lookup && !use_mtp && (self.prompt_lookup || use_draft || drafter_now) && {
                if drafter_now {
                    true
                } else if lk_cool > 0 {
                    lk_cool -= 1;
                    false
                } else {
                    true
                }
            };
            let mtp_now = use_mtp && !std::mem::take(&mut no_hidden);
            let mut decision = drafting.trace.as_mut().and_then(|trace| trace.begin(t_step, tokens.len(), counts));
            if let Some(d) = &mut decision {
                if mtp_now && nd > 0 {
                    d.eligible.push(if self.native_mtp { "native" } else { "other" });
                    d.requested = nd;
                    d.reason = "unavailable";
                } else if use_mtp {
                    d.reason = if !mtp_now {
                        "no_hidden"
                    } else if room == 0 {
                        "budget"
                    } else if limit == 0 {
                        "expert_cache"
                    } else {
                        "cost_gate"
                    };
                }
                if lookup_now {
                    d.eligible.push(if use_draft || drafter_now { "other" } else { "lookup" });
                } else if use_lookup {
                    d.reason = "cooldown";
                }
            }
            let mut drive_attribution = None;
            let mut drive_scan_ms = 0.0;
            let mut drive_abstain = None;
            let constrained_drive = drive_cap >= 2 && (req.thinking.is_some() || req.logprobs.is_some());
            let mut span = if (mtp_now || use_lookup || constrained || constrained_drive) && (block_rows > 0 || drive_cap >= 2) {
                let room = (req.max_tokens - gen_tokens.len()).min(self.max_ctx - tokens.len());
                let rows = if gen_tokens.len() >= block_retry { block_rows } else { 0 };
                let copy = crate::lookup::block_draft(&tokens, prompt_len, rows.min(room));
                let numbered = if copy.is_none() && dropped == 0 {
                    crate::lookup::numbered_block_draft(&numbered_sources, &gen_tokens, rows.min(room))
                } else {
                    None
                };
                let drive = self
                    .raptor
                    .as_ref()
                    .filter(|_| drive_cap >= 2 && gen_tokens.len() >= drive_wait && drive_gate.draft_now());
                if let Some(d) = &mut decision {
                    if rows >= 64 && room >= 64 && !d.eligible.contains(&"lookup") {
                        d.eligible.push("lookup");
                    }
                    if numbered.is_some() {
                        d.eligible.push("numbered_lookup");
                    }
                    if drive.is_some() && room > 1 {
                        d.eligible.push("drive");
                    }
                }
                choose_span(
                    copy.or(numbered),
                    room,
                    |cap| {
                        let d = drive?;
                        let native = mtp_now.then_some((counts.native.accepted, counts.native.proposed));
                        if cap == 0 || (route.is_none() && cap < 2) {
                            drive_abstain = Some(profile::DriveAbstainReason::NoVerifyCapacity);
                            return None;
                        }
                        if native.is_some_and(|(hits, trials)| trials < 4 || hits * 4 >= trials * 3) {
                            drive_abstain = Some(profile::DriveAbstainReason::NativePreferred);
                            return None;
                        }
                        if drive_prior.as_mut().is_some_and(|prior| !prior.allow_warm_start()) {
                            drive_abstain = Some(profile::DriveAbstainReason::CostGate);
                            return None;
                        }
                        let started = Instant::now();
                        let proposal = if let Some(route) = &route {
                            d.predict_attributed(&tokens, route, cap, &self.tokenizer)
                        } else {
                            d.propose_attributed(&tokens, cap, native)
                        };
                        drive_scan_ms += started.elapsed().as_secs_f64() * 1000.0;
                        if proposal.is_none() {
                            drive_abstain = Some(profile::DriveAbstainReason::NoMatchingRule);
                        }
                        proposal.and_then(|proposal| {
                            drive_attribution = Some(proposal.attribution);
                            (!proposal.tokens.is_empty()).then_some(proposal.tokens)
                        })
                    },
                    drive_cap,
                )
            } else {
                None
            };
            drafting.drive_scan_ms += drive_scan_ms;
            if auto {
                if let Some((ids, true)) = &mut span {
                    let cap = crate::draft_gate::safe_depth(ids.len(), window);
                    ids.truncate(drive_cost.choose(cap, cap, pos, false));
                    if ids.is_empty() {
                        span = None;
                        drive_abstain = Some(profile::DriveAbstainReason::CostGate);
                    }
                }
            }
            if let Some(reason) = drive_abstain {
                let mut observed = profile::DraftProfile::default();
                observed.record_drive_abstain(reason);
                for (reason, count) in observed.drive_abstain_reasons {
                    *drafting.drive_abstain_reasons.entry(reason).or_default() += count;
                }
            }
            if let Some(d) = &mut decision {
                if block_rows > 0 || drive_cap >= 2 {
                    d.lookup_ms = t_step.elapsed().as_secs_f64() * 1000.;
                }
                if let Some((ids, drive)) = &span {
                    d.requested = if *drive {
                        drive_cap.min(
                            (req.max_tokens - gen_tokens.len())
                                .min(self.max_ctx - tokens.len())
                                .saturating_sub(1),
                        )
                    } else {
                        ids.len()
                    };
                }
            }
            let from_drive = matches!(span, Some((_, true)));
            let wide = span.is_some();
            let lookup_now = lookup_now || wide;
            use crate::raptor::policy::Source;
            let selected = crate::raptor::policy::select(&[
                (Source::Lookup, wide && !from_drive),
                (Source::Drive, from_drive),
                (Source::Native, mtp_now && nd >= 2 && !wide),
                (Source::Dflash, lookup_now && !wide && dflash_now),
                (Source::DraftModel, lookup_now && !wide && !drafter_now && use_draft),
                (Source::Lookup, lookup_now && !wide),
            ]);
            if selected.is_some() {
                let t0 = Instant::now();
                let mut drafts: Vec<u32> = if lookup_now { Vec::new() } else { Vec::with_capacity(nd) };
                let mut draft_dists: Vec<Vec<(u32, f32)>> = Vec::new();
                if let Some((proposal, _)) = span {
                    drafts = proposal;
                    // Flush pending MTP pairs and record the current pair before switching to lookup.
                    if mtp_now && self.dr_draft(&hidden_buf, next_tok, mtp_pos).is_some() {
                        mtp_pos += 1;
                    }
                } else if lookup_now {
                    let eff_cap = if !drafter_now && !use_draft { lk_k } else { lookup_cap };
                    let k = eff_cap
                        .min(req.max_tokens.saturating_sub(gen_tokens.len() + 1))
                        .min(self.max_ctx.saturating_sub(tokens.len() + 1));
                    #[cfg(feature = "vulkan")]
                    if dflash_now {
                        if let Some(df) = self.dflash.as_mut() {
                            // Steps without drafts since the last one: the drafter catches up.
                            let taps = self.exec.take_layer_taps();
                            let n = (taps.len() / (df.target_layers().len() * self.cfg.n_embd)).min(pos);
                            if let Err(e) = df.inject(&taps, &tokens[pos - n..pos], pos - n, n) {
                                eprintln!("raptor: dflash inject failed ({e}); disabling for this turn");
                                use_dflash = false;
                            }
                            let dtemp = if verify_greedy { 0.0 } else { req.sampler.temperature };
                            match df.draft_sampled(next_tok, pos, k, dtemp) {
                                Ok((d, dists)) => {
                                    drafts = d;
                                    draft_dists = dists;
                                }
                                Err(e) => {
                                    eprintln!("raptor: dflash draft failed ({e}); disabling for this turn");
                                    use_dflash = false;
                                }
                            }
                        }
                    }
                    if self_now {
                        // Near a full KV cache the drafting pass makes do with the pages there are.
                        let reach = (pos + self.exec.self_draft_reach()).min(self.max_ctx - 1);
                        let _ = ensure_page(&mut self.pager, &mut pages, reach);
                        match self.exec.self_draft(next_tok, pos, k, &pages) {
                            Ok(d) => drafts = d,
                            Err(e) => {
                                eprintln!("raptor: drafting failed ({e}); disabling for this turn");
                                use_self = false;
                            }
                        }
                    }
                    if !drafter_now {
                        drafts = match self.draft.as_mut() {
                            Some(d) => d.draft_tokens(&tokens, k),
                            None => {
                                let (mut ids, len) = if ranked && k > 0 {
                                    suffix.get_or_insert_with(crate::lookup::SuffixIndex::new).propose(&tokens, k)
                                } else if recycle && k > 0 {
                                    successors.get_or_insert_with(crate::lookup::Successors::new).propose(&tokens, k)
                                } else {
                                    lookup_draft(&tokens, k)
                                };
                                // A recycled singleton must clear the same gate as the weakest
                                // ordinary match. It still goes through full target verification.
                                let recycled = recycle && len == 0 && !ids.is_empty();
                                let mut worth = self.lookup_gate.worth(if recycled { 3 } else { len });
                                if auto && worth && !ids.is_empty() {
                                    let keep = lookup_cost.choose(ids.len(), ids.len(), pos, false);
                                    worth = keep > 0;
                                    if worth {
                                        ids.truncate(keep);
                                    }
                                }
                                if let Some(d) = &mut decision {
                                    d.requested = k;
                                    d.recycled = recycled;
                                    d.lookup_ms += t0.elapsed().as_secs_f64() * 1000.;
                                    d.reason = if k == 0 {
                                        "budget"
                                    } else if ids.is_empty() {
                                        "no_match"
                                    } else if !worth {
                                        "cost_gate"
                                    } else {
                                        "unavailable"
                                    };
                                }
                                if worth {
                                    ids
                                } else {
                                    Vec::new()
                                }
                            }
                        };
                    }
                } else if let Some(d) = self.dr_draft(&hidden_buf, next_tok, mtp_pos) {
                    mtp_pos += 1;
                    drafts.push(d);
                    if let Some(event) = &mut decision {
                        event.position_ms.push(t0.elapsed().as_secs_f64() * 1000.);
                    }
                    while drafts.len() < nd {
                        let start = decision.as_ref().map(|_| Instant::now());
                        // Speculative drafter KV slot (overwritten by the true pair if accepted).
                        match self.dr_chain(*drafts.last().unwrap(), mtp_pos + drafts.len() - 1) {
                            Some(d) => {
                                if let (Some(event), Some(start)) = (&mut decision, start) {
                                    event.position_ms.push(start.elapsed().as_secs_f64() * 1000.);
                                }
                                drafts.push(d)
                            }
                            None => break,
                        }
                    }
                }
                ms_draft += t0.elapsed().as_secs_f64() * 1000.0;
                if let Some(governor) = &think_gov {
                    drafts.truncate(super::speculation_mask::thinking_prefix(governor, &drafts));
                }
                let masks = if let Some(gate) = &json_g {
                    match gate.draft_masks(&self.tokenizer, &drafts, logits_buf.len()) {
                        Some((eligible, masks)) => {
                            drafts.truncate(eligible);
                            Some(masks)
                        }
                        None => {
                            drafts.clear();
                            None
                        }
                    }
                } else {
                    None
                };
                if drafts.len() >= if lookup_now { 1 } else { 2 } {
                    let nd = drafts.len();
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos + nd) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                    let mut vtoks = Vec::with_capacity(nd + 1);
                    vtoks.push(next_tok);
                    vtoks.extend_from_slice(&drafts);
                    let t2 = Instant::now();
                    // Greedy: device argmax per position. Sampled: full logits per position; each
                    // position's token is sampled from the target model's own logits (one draw per
                    // token, as without MTP) and the draft is kept while it equals that sample.
                    let res = if verify_greedy {
                        self.exec
                            .forward_verify_argmax(&vtoks, pos, &pages)
                            .map(|o| o.map(|(v, hs)| (v, Vec::new(), hs)))
                    } else {
                        self.exec
                            .forward_verify_logits(&vtoks, pos, &pages)
                            .map(|o| o.map(|(ls, hs)| (Vec::new(), ls, hs)))
                    };
                    let res = res.and_then(|rows| req.control.check().map(|()| rows));
                    match res {
                        Ok(Some((v, mut ls, mut hs))) => {
                            let raw_rows = req.logprobs.map(|_| ls.clone());
                            if let Some(masks) = &masks {
                                if !super::speculation_mask::apply_target_masks(&mut ls, masks) {
                                    fail_decode!(EngineError::Backend("invalid grammar verification rows".into()));
                                }
                            }
                            let source = if from_drive {
                                &mut counts.drive
                            } else if wide || (lookup_now && !drafter_now && !use_draft) {
                                &mut counts.lookup
                            } else {
                                counts.mtp(!lookup_now && self.native_mtp)
                            };
                            ms_v2 += source.verified(nd, t2);
                            let profile_source = if from_drive {
                                &mut drafting.drive
                            } else if wide {
                                &mut drafting.lookup
                            } else if !lookup_now {
                                &mut drafting.mtp
                            } else if self_now {
                                &mut drafting.self_draft
                            } else if dflash_now {
                                &mut drafting.dflash
                            } else if use_draft {
                                &mut drafting.model
                            } else {
                                &mut drafting.lookup
                            };
                            let mut step = profile_source.verified(t_step, t2, nd);
                            mtp_drafted += nd;
                            if from_drive {
                                drive_proposed += nd;
                                self.raptor.as_mut().unwrap().stats.proposed += nd as u64;
                            }
                            if lookup_now && !from_drive && !drafter_now && !use_draft {
                                lk_total_drafted += nd;
                            }
                            let mut acc = 0usize;
                            // Token chosen at position acc (argmax, rejection-sampled against DFlash Q, or target sample).
                            let pick = |ls: &mut Vec<Vec<f32>>, i: usize, sampler: &mut crate::sampler::Sampler| -> (u32, bool) {
                                if verify_greedy {
                                    (v[i], v[i] == drafts[i])
                                } else if i < draft_dists.len() {
                                    sampler.verify_draft(&mut ls[i], drafts[i], &draft_dists[i])
                                } else {
                                    let tok = sampler.sample(&mut ls[i]);
                                    (tok, tok == drafts[i])
                                }
                            };
                            let (mut chosen, mut accepted) = pick(&mut ls, 0, &mut sampler);
                            while acc < nd && accepted {
                                if acc >= 1 && !wide {
                                    chain_ema = 0.9 * chain_ema + 0.1;
                                }
                                let dt = drafts[acc];
                                if let (Some(k), Some(raw)) = (req.logprobs, &raw_rows) {
                                    lp_out.push(token_logprob(&self.tokenizer, &raw[acc], dt, k));
                                }
                                mtp_accepted += 1;
                                source.accepted += 1;
                                if from_drive {
                                    drive_kept += 1;
                                    self.raptor.as_mut().unwrap().stats.accepted += 1;
                                }
                                eval_len = pos + 2 + acc;
                                if self.tokenizer.is_eog(dt) {
                                    if from_drive {
                                        if let Some(prior) = &mut drive_prior {
                                            prior.verified(nd, acc + 1);
                                        }
                                        let _ = drafting.drive_positions.observe(nd, acc + 1);
                                        if let Some(attribution) = drive_attribution {
                                            let _ = drafting.drive_attribution.observe(attribution, nd, acc + 1);
                                        }
                                    }
                                    // The verify ran the EOG (row acc + 1) but it is not kept: back to row acc.
                                    let restore = Instant::now();
                                    linear_dirty |= !self.rollback_verify(acc);
                                    source.restored(restore);
                                    finish = FinishReason::Stop;
                                    break 'gen;
                                }
                                sampler.accept(dt);
                                if let Some(g) = &mut think_gov {
                                    g.observe(dt);
                                }
                                let b2 = self.tokenizer.token_bytes_ref(dt);
                                if let Some(g) = &mut json_g {
                                    g.observe(dt, b2);
                                }
                                let p2 = detok.push(b2);
                                step.accept();
                                gen_tokens.push(dt);
                                source.emitted += 1;
                                if !wide {
                                    if let Some(progress) = &mut progress {
                                        progress.record(gen_tokens.len(), [mtp_drafted, mtp_accepted, lk_total_drafted, lk_total_accepted]);
                                    }
                                }
                                tokens.push(dt);
                                let early = emit_token(&mut stopf, &mut full_text, dt, &p2, &mut on_chunk);
                                if let Some(f) = early {
                                    if from_drive {
                                        if let Some(prior) = &mut drive_prior {
                                            prior.verified(nd, acc + 1);
                                        }
                                        let _ = drafting.drive_positions.observe(nd, acc + 1);
                                        if let Some(attribution) = drive_attribution {
                                            let _ = drafting.drive_attribution.observe(attribution, nd, acc + 1);
                                        }
                                    }
                                    // Rows after this draft (acc + 1) were verified but are not kept.
                                    if acc + 1 < nd {
                                        let restore = Instant::now();
                                        linear_dirty |= !self.rollback_verify(acc + 1);
                                        source.restored(restore);
                                    }
                                    finish = f;
                                    break 'gen;
                                }
                                if !wide && mtp_fill_gaps && self.dr_warm(&hs[acc], dt, mtp_pos) {
                                    mtp_pos += 1;
                                }
                                acc += 1;
                                if acc < nd {
                                    (chosen, accepted) = pick(&mut ls, acc, &mut sampler);
                                }
                            }
                            if from_drive {
                                if let Some(prior) = &mut drive_prior {
                                    prior.verified(nd, acc);
                                }
                                let _ = drafting.drive_positions.observe(nd, acc);
                                if let Some(attribution) = drive_attribution {
                                    let _ = drafting.drive_attribution.observe(attribution, nd, acc);
                                }
                            }
                            if lookup_now {
                                if !from_drive && !drafter_now && !use_draft {
                                    lk_total_accepted += acc;
                                }
                                if from_drive {
                                    // Bad matches cost more on MoE because rejection may need replay.
                                    if acc * 2 < nd {
                                        drive_misses = (drive_misses + 1).min(5);
                                        let delay = if self.raptor.as_ref().unwrap().target.moe { 16 } else { 4 };
                                        drive_wait = gen_tokens.len() + (delay << drive_misses);
                                    } else {
                                        drive_misses = 0;
                                    }
                                } else if wide {
                                    if acc < nd / 2 {
                                        block_retry = gen_tokens.len() + 32;
                                    }
                                    if prof_mtp {
                                        eprintln!("[mtp-profile] block accepted={acc}/{nd}");
                                    }
                                } else if !drafter_now {
                                    if acc == 0 {
                                        // A rejected proposal turned a fast decode step into a verify
                                        // step: back off exponentially (4..32 steps) while they keep missing.
                                        lk_miss += 1;
                                        lk_cool = 2u32 << lk_miss.min(4);
                                        lk_k = LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1);
                                    } else {
                                        lk_miss = 0;
                                        lk_cool = 0;
                                        if !use_draft {
                                            if acc == nd {
                                                lk_k = (lk_k + 2).min(lookup_cap);
                                            } else {
                                                lk_k = (acc + 1).clamp(LOOKUP_MAX_DRAFTS.min(lookup_cap).max(1), lookup_cap);
                                            }
                                        }
                                    }
                                }
                            }
                            #[cfg(feature = "vulkan")]
                            if use_dflash {
                                if let Some(df) = self.dflash.as_mut() {
                                    let taps = self.exec.take_layer_taps();
                                    let feat_dim = df.target_layers().len() * self.cfg.n_embd;
                                    // Rows of earlier steps without drafts, then the verified ones, of which the first
                                    // `acc + 1` stay.
                                    let rows = taps.len() / feat_dim;
                                    if let Some(before) = rows.checked_sub(vtoks.len()).map(|n| n.min(pos)) {
                                        let n = before + acc + 1;
                                        let mut toks = tokens[pos - before..pos].to_vec();
                                        toks.extend_from_slice(&vtoks[..acc + 1]);
                                        if let Err(e) = df.inject(&taps[..n * feat_dim], &toks, pos - before, n) {
                                            eprintln!("raptor: dflash inject failed ({e}); disabling");
                                            use_dflash = false;
                                        }
                                    }
                                    let secs = t_step.elapsed().as_secs_f64();
                                    if dflash_now {
                                        df.gate.drafted_step(secs, acc + 1);
                                    } else {
                                        df.gate.plain_step(secs, acc + 1);
                                    }
                                }
                            }
                            if use_self {
                                let secs = t_step.elapsed().as_secs_f64();
                                if self_now {
                                    self.self_gate.drafted_step(secs, acc + 1);
                                } else {
                                    self.self_gate.plain_step(secs, acc + 1);
                                }
                            }
                            if !wide && acc >= 1 && acc < nd {
                                chain_ema *= 0.9; // a chained draft after an accepted one was rejected
                            }
                            if acc < nd {
                                eval_len = pos + 1 + acc;
                                let t3 = Instant::now();
                                if let Err(e) = self.exec.restore_recurrent_to(acc) {
                                    self.pager.release(&pages);
                                    return Err(e);
                                }
                                ms_rej += source.restored(t3);
                            }
                            if wide && mtp_now && mtp_fill_gaps && acc > 0 {
                                if let Ok(n) = self.exec.mtp_warm(&hs[..acc], &drafts[..acc], mtp_pos) {
                                    mtp_pos += n;
                                }
                            }
                            if acc < nd || verify_greedy {
                                // Rejected draft (its position's token was already chosen), or
                                // greedy with all drafts accepted (argmax of the last row).
                                if let Some(raw) = &raw_rows {
                                    logits_buf.clone_from(&raw[acc]);
                                }
                                forced_tok = Some(if acc < nd { chosen } else { v[nd] });
                            } else {
                                // Sampled, all drafts accepted: sample the last row next iteration.
                                logits_buf = raw_rows.map_or_else(|| std::mem::take(&mut ls[nd]), |mut raw| std::mem::take(&mut raw[nd]));
                            }
                            hidden_buf = std::mem::take(&mut hs[acc]);
                            // Include rejection, restore and MTP catch-up in the price of a pack step.
                            if from_drive {
                                drive_gate.drafted_step(t_step.elapsed().as_secs_f64(), acc + 1);
                            } else {
                                drive_gate.plain_step(t_step.elapsed().as_secs_f64(), acc + 1);
                            }
                            if lookup_now && !wide && !drafter_now && !use_draft {
                                self.lookup_gate.drafted_step(t_step.elapsed().as_secs_f64(), acc + 1);
                            }
                            continue;
                        }
                        Ok(None) => {
                            drive_cap = 0;
                            use_lookup = false;
                        }
                        Err(e) => {
                            self.pager.release(&pages);
                            return Err(e);
                        }
                    }
                }
                if lookup_now {
                    pre_draft = None;
                } else {
                    pre_draft = drafts.first().copied();
                }
            }
            // Real 2-token batched speculative MTP verify when greedy + MTP drafter available
            if mtp_now && nd > 0 {
                let t0 = Instant::now();
                let draft_tok = pre_draft.or_else(|| {
                    let dt = self.dr_draft(&hidden_buf, next_tok, mtp_pos)?;
                    mtp_pos += 1;
                    Some(dt)
                });
                ms_draft += t0.elapsed().as_secs_f64() * 1000.0;
                if let Some(dt) = draft_tok {
                    if let Some(d) = &mut decision {
                        if pre_draft.is_none() {
                            d.position_ms.push(t0.elapsed().as_secs_f64() * 1000.);
                        }
                    }
                    let source = counts.mtp(self.native_mtp);
                    if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos + 1) {
                        self.pager.release(&pages);
                        return Err(e);
                    }
                    let t2 = Instant::now();
                    // Plain greedy: argmax on the device, no logits download / CPU sampling.
                    if verify_greedy {
                        match self
                            .exec
                            .forward_verify2_argmax([next_tok, dt], pos, &pages)
                            .and_then(|rows| req.control.check().map(|()| rows))
                        {
                            Ok(Some(([v1, v2], [h0, h1]))) => {
                                mtp_drafted += 1;
                                ms_v2 += source.verified(1, t2);
                                let mut step = drafting.mtp.verified(t_step, t2, 1);
                                if v1 == dt {
                                    mtp_accepted += 1;
                                    source.accepted += 1;
                                    eval_len = pos + 2;
                                    if self.tokenizer.is_eog(dt) {
                                        // The verify ran the EOG but it is not kept: back to the state after next_tok.
                                        let restore = Instant::now();
                                        linear_dirty |= !self.rollback_verify(0);
                                        source.restored(restore);
                                        finish = FinishReason::Stop;
                                        break;
                                    }
                                    sampler.accept(dt);
                                    let b2 = self.tokenizer.token_bytes_ref(dt);
                                    let p2 = detok.push(b2);
                                    step.accept();
                                    gen_tokens.push(dt);
                                    source.emitted += 1;
                                    if let Some(progress) = &mut progress {
                                        progress.record(gen_tokens.len(), [mtp_drafted, mtp_accepted, lk_total_drafted, lk_total_accepted]);
                                    }
                                    tokens.push(dt);
                                    if let Some(reason) = emit_token(&mut stopf, &mut full_text, dt, &p2, &mut on_chunk) {
                                        finish = reason;
                                        break;
                                    }
                                    forced_tok = Some(v2);
                                    // Feed the accepted pair (hidden after next_tok, draft) to the
                                    // drafter's KV so its context has no gap.
                                    if mtp_fill_gaps && self.dr_warm(&h0, dt, mtp_pos) {
                                        mtp_pos += 1;
                                    }
                                    hidden_buf = h1;
                                } else {
                                    eval_len = pos + 1;
                                    let t3 = Instant::now();
                                    if let Err(e) = self.exec.restore_recurrent() {
                                        self.pager.release(&pages);
                                        return Err(e);
                                    }
                                    ms_rej += source.restored(t3);
                                    forced_tok = Some(v1);
                                    hidden_buf = h0;
                                }
                                drive_gate.plain_step(t_step.elapsed().as_secs_f64(), 1 + usize::from(v1 == dt));
                                continue;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                self.pager.release(&pages);
                                return Err(e);
                            }
                        }
                    }
                    match self
                        .exec
                        .forward_verify2([next_tok, dt], pos, &pages)
                        .and_then(|rows| req.control.check().map(|()| rows))
                    {
                        Ok(Some(([mut l0, l1], [h0, h1]))) => {
                            mtp_drafted += 1;
                            ms_v2 += source.verified(1, t2);
                            let mut step = drafting.mtp.verified(t_step, t2, 1);
                            let v1 = sampler.sample(&mut l0);
                            if v1 == dt {
                                // ACCEPTED! Emit draft token immediately and carry forward (l1, h1)!
                                mtp_accepted += 1;
                                source.accepted += 1;
                                eval_len = pos + 2;
                                if self.tokenizer.is_eog(dt) {
                                    let restore = Instant::now();
                                    linear_dirty |= !self.rollback_verify(0);
                                    source.restored(restore);
                                    finish = FinishReason::Stop;
                                    break;
                                }
                                sampler.accept(dt);
                                let b2 = self.tokenizer.token_bytes_ref(dt);
                                let p2 = detok.push(b2);
                                step.accept();
                                gen_tokens.push(dt);
                                source.emitted += 1;
                                if let Some(progress) = &mut progress {
                                    progress.record(gen_tokens.len(), [mtp_drafted, mtp_accepted, lk_total_drafted, lk_total_accepted]);
                                }
                                tokens.push(dt);
                                if let Some(reason) = emit_token(&mut stopf, &mut full_text, dt, &p2, &mut on_chunk) {
                                    finish = reason;
                                    break;
                                }
                                logits_buf = l1;
                                if mtp_fill_gaps && self.dr_warm(&h0, dt, mtp_pos) {
                                    mtp_pos += 1;
                                }
                                hidden_buf = h1;
                                drive_gate.plain_step(t_step.elapsed().as_secs_f64(), 2);
                                continue;
                            } else {
                                // REJECTED: restore exact post-next_tok recurrent state (zero re-forward!)
                                eval_len = pos + 1;
                                let t3 = Instant::now();
                                if let Err(e) = self.exec.restore_recurrent() {
                                    self.pager.release(&pages);
                                    return Err(e);
                                }
                                ms_rej += source.restored(t3);
                                forced_tok = Some(v1);
                                hidden_buf = h0;
                                drive_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                                continue;
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            self.pager.release(&pages);
                            return Err(e);
                        }
                    }
                }
            }

            if let Err(e) = ensure_page(&mut self.pager, &mut pages, pos) {
                self.pager.release(&pages);
                return Err(e);
            }
            let _plain = drafting.plain.step(t_step);
            if pure_greedy {
                let argmax = match self.exec.forward_argmax(next_tok, pos, &pages) {
                    Ok(token) => token,
                    Err(e) => fail_decode!(e),
                };
                if let Some(tok) = argmax {
                    eval_len = pos + 1;
                    forced_tok = Some(tok);
                    self.lookup_gate.plain_step(t_step.elapsed().as_secs_f64());
                    drive_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                    self.self_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                    #[cfg(feature = "vulkan")]
                    if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
                        df.gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
                    }
                    continue;
                }
            }
            if let Err(e) = self.exec.forward(
                next_tok,
                pos,
                &pages,
                Out {
                    logits: true,
                    hidden: use_mtp,
                },
            ) {
                self.pager.release(&pages);
                return Err(e);
            }
            eval_len = pos + 1;
            logits_buf.copy_from_slice(self.exec.logits());
            device_sample_pending = std::env::var("RAPTOR_EXPERIMENTAL_DEVICE_SAMPLER").as_deref() == Ok("1")
                && req.logprobs.is_none()
                && json_g.is_none()
                && think_gov.is_none()
                && req.thinking.is_none()
                && !use_mtp
                && !use_dflash
                && !use_lookup
                && !use_self
                && !use_draft
                && drive_cap == 0
                && req.sampler.repeat_penalty == 1.0
                && req.sampler.presence_penalty == 0.0
                && req.sampler.frequency_penalty == 0.0;
            self.lookup_gate.plain_step(t_step.elapsed().as_secs_f64());
            drive_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
            self.self_gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
            #[cfg(feature = "vulkan")]
            if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
                df.gate.plain_step(t_step.elapsed().as_secs_f64(), 1);
            }
            if use_mtp {
                hidden_buf.clear();
                hidden_buf.extend_from_slice(self.exec.mtp_hidden());
            }
        }

        if let Err(e) = req.control.check() {
            if let Some(Some(id)) = handed_over {
                self.release_rec_slot(id);
            }
            fail_decode!(e);
        }
        if let Some(trace) = &mut drafting.trace {
            trace.finish(counts, true);
            if handed_over.is_some() {
                trace.handoff();
            }
        }
        // The last steps went without drafts: the drafter gets them now, or it could not reuse this prefix next turn.
        #[cfg(feature = "vulkan")]
        if let Some(df) = self.dflash.as_mut().filter(|_| use_dflash) {
            let taps = self.exec.take_layer_taps();
            let n = (taps.len() / (df.target_layers().len() * self.cfg.n_embd)).min(eval_len);
            // `tokens` lacks an accepted end-of-turn token that `eval_len` counts; no rows are left then.
            if let Some(toks) = tokens.get(eval_len - n..eval_len) {
                if let Err(e) = df.inject(&taps, toks, eval_len - n, n) {
                    eprintln!("raptor: dflash inject failed ({e})");
                }
            }
        }
        self.exec.set_tap_steps(false);

        if let Some(rec_slot) = handed_over {
            debug_assert_eq!(eval_len, tokens.len());
            let mut park_snap = None;
            if rec_slot.is_some() && !self.rec_ok {
                // As in `prepare_slot`: the working state no longer belongs to this sequence. `close_slot` parks it, with
                // the turn-start snapshot that the end of this function would keep, so the next turn still resumes.
                self.linear_cached.clear();
                let keep = self
                    .linear_snap
                    .take()
                    .filter(|(st, _)| turn_snap_arch(&self.cfg.arch) && tokens.starts_with(st));
                self.linear_edit = None;
                park_snap = Some(pending_snap.or(keep));
            }
            let mtp_ok = rec_slot.is_some() && use_mtp && !hidden_buf.is_empty() && self.slot_mtp_ok(req);
            return Ok(Generated::Slot(Box::new(ActiveSlot {
                max_tokens: req.max_tokens,
                stopf,
                eval_len,
                pages,
                pager_epoch: self.pager_epoch,
                logits: logits_buf,
                sampler,
                detok,
                json_g,
                think_gov,
                gen_tokens,
                full_text,
                finish,
                prompt_len,
                dropped,
                cache_n,
                prefill_eval_n,
                prompt_ms,
                first_token_at,
                t_dec,
                done: false,
                rec_slot,
                swa_lease: self.swa_solo.take(),
                swa_written: if mtp_drafted > 0 { tokens.len() + MAX_VERIFY_SPAN } else { 0 },
                tokens,
                lp_k: req.logprobs,
                logprobs: lp_out,
                rope_delta: 0,
                cache_keys: Vec::new(),
                mtp_ok,
                mtp_paused: false,
                solo_mtp_pos: use_mtp.then_some(mtp_pos),
                mtp_h: if mtp_ok { hidden_buf } else { Vec::new() },
                mtp_pos: if mtp_ok { mtp_pos } else { 0 },
                mtp_gate: if mtp_ok { super::slots::slot_gate() } else { None },
                mtp_ema: 0.80,
                mtp_step: 0,
                forced_tok,
                counts,
                mtp_drafted,
                mtp_accepted,
                drafting,
                drive_prior,
                drive_prompt: req.prompt.clone(),
                control: req.control.clone(),
                park_snap,
            })));
        }

        // Text still held by the detokenizer (incomplete UTF-8) or the stop filter (a possible
        // stop-sequence start) is released unless a stop sequence ended the generation.
        if !stopf.stopped() {
            let (mut tail, _) = stopf.push(&detok.flush());
            tail.push_str(&stopf.flush());
            if !tail.is_empty() {
                full_text.push_str(&tail);
                let _ = on_chunk(0, &tail);
            }
        }

        // Only cache tokens whose forward pass actually populated the KV cache!
        if has_images {
            let upto = eval_len.min(tokens.len());
            if upto > prompt_len && !self.cfg.is_hybrid {
                let mut keys = cache_keys.clone();
                keys.extend_from_slice(&tokens[prompt_len..upto]);
                self.pager.insert_prefix(&keys, &pages);
            }
        } else if !self.cfg.is_hybrid {
            self.pager.insert_prefix(&tokens[..eval_len.min(tokens.len())], &pages);
        } else if !self.rec_ok && self.linear_reuse() {
            // A failed rollback leaves the live state past the kept tokens: offer only the prompt snapshot.
            if !linear_dirty {
                self.linear_cached = tokens[..eval_len.min(tokens.len())].to_vec();
            }
            // The sliding-window ring is only intact for the snapshot position while the generation
            // stayed within its slack (n_swa + 16 + chunk; 256 is below every executor's).
            // A request that resumed at (or rewrote) the previous turn-start snapshot's prefix, but took no snapshot
            // of its own, keeps that one: the position-indexed KV below it holds the same tokens again. Regenerating
            // a reply sends the same prompt, which resumes at the snapshot and so has no later point to take.
            let keep = self
                .linear_snap
                .take()
                .filter(|(st, _)| turn_snap_arch(&self.cfg.arch) && tokens.len() >= st.len() && tokens[..st.len()] == st[..]);
            if eval_len.saturating_sub(prompt_len) <= 256 || self.cfg.arch != "inkling2_loop" {
                // Repeated suffix edits resume at the earlier point. Retain
                // it when the regenerated assistant boundary replaces it.
                if self.cfg.arch == "qwen4exp" && self.linear_edit.is_none() && pending_snap.is_some() {
                    self.linear_edit = keep;
                    self.linear_snap = pending_snap;
                } else {
                    self.linear_snap = pending_snap.or(keep);
                }
            }
            if dropped == 0 && finish != FinishReason::Cancelled && self.cfg.arch == "qwen4exp" {
                if let Some((prefix, state)) = self.linear_snap.as_ref().filter(|(prefix, _)| cache_n < prefix.len()) {
                    if let Err(err) = self.exec.save_disk_prefix(&self.model_revision, prefix, state) {
                        eprintln!("raptor: Qwen disk prefix could not be saved: {err}");
                    }
                }
            }
        }
        self.pager.release(&pages);
        // Keep the ring lease so a continuation of this sequence can adopt it (image prompts cannot). A verify may
        // have written up to `MAX_VERIFY_SPAN` rejected positions past the kept tokens.
        if let Some(l) = self.swa_solo.take() {
            match (&mut self.swa, has_images) {
                (Some((_, leases)), false) => {
                    let keep = tokens[..eval_len.min(tokens.len())].to_vec();
                    let written = keep.len() + if mtp_drafted > 0 { MAX_VERIFY_SPAN } else { 0 };
                    leases.retain_written(l, keep, written);
                }
                _ => self.swa_end(Some(l), None),
            }
        }

        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        if prof_mtp {
            if self.raptor.is_some() {
                eprintln!("[raptor-drive] accepted={drive_kept}/{drive_proposed}");
            }
            let gpu_ok = self.native_mtp || self.mtp.as_ref().map(|m| m.has_gpu()).unwrap_or(false);
            eprintln!(
                "[mtp-profile] lookup_drafted={lk_total_drafted} lookup_accepted={lk_total_accepted} gpu={gpu_ok} drafted={mtp_drafted} accepted={mtp_accepted} draft={ms_draft:.1}ms v2={ms_v2:.1}ms rej={ms_rej:.1}ms total={dec_ms:.1}ms"
            );
        }
        let timings = Timings {
            drafts: counts,
            prompt_n: prompt_len,
            dropped_tokens: dropped,
            cache_n,
            prompt_ms,
            prompt_per_second: if prompt_ms > 0.0 {
                prefill_eval_n as f64 / (prompt_ms / 1000.0)
            } else {
                0.0
            },
            predicted_n: gen_tokens.len(),
            predicted_ms: dec_ms,
            predicted_per_second: if dec_ms > 0.0 {
                gen_tokens.len() as f64 / (dec_ms / 1000.0)
            } else {
                0.0
            },
            mtp_drafted,
            mtp_accepted,
        };

        Ok(Generated::Done(Box::new(GenResult {
            drafting: Box::new(drafting),
            first_token_at,
            text: full_text,
            tokens: gen_tokens,
            logprobs: lp_out,
            finish_reason: finish,
            stop_sequence: stopf.matched().map(str::to_string),
            timings,
        })))
    }
}
