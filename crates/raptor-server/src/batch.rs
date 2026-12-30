//! Continuous multi-slot request batcher for `raptor-server`.
//! Concurrent requests targeting the same active pure-attention native model are dynamically
//! admitted into the active slot pool and decoded together via `NativeEngine::step_slots`
//! (`forward_multi_slot`) in a single batched Vulkan submit per decode step.
use crate::AppState;
use raptor_engine::{ActiveSlot, GenRequest, GenResult, Generated, NativeEngine, PendingSlot, TokenLogprob};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

/// Capacity of a request's streamed-token channel. When a client reads slower than the model
/// generates, the batcher would otherwise have to cancel the request once the channel is full
/// (it never blocks the GPU loop). tokio's bounded channel allocates its slots in small blocks as
/// they fill, so this costs nothing up front; pending tokens are short strings.
pub(crate) const TOKEN_CHANNEL_CAP: usize = 1 << 17;

pub const MAX_BATCH_SLOTS: usize = 8;

pub struct BatchJob {
    pub model_id: String,
    pub greq: GenRequest,
    pub token_tx: Option<mpsc::Sender<String>>,
    /// Per-token log-probabilities for streaming requests with `GenRequest::logprobs`. Sent as the
    /// engine produces them (single-slot decode: all at the end). Unbounded: at most `max_tokens` entries.
    pub lp_tx: Option<mpsc::UnboundedSender<TokenLogprob>>,
    pub done_tx: oneshot::Sender<Result<GenResult, String>>,
}

struct QueuedJob {
    job: BatchJob,
    trace: Option<crate::telemetry::Trace>,
    queued_at: Instant,
}

/// Limit each chunked prompt's evaluation between decode steps. Different chunk boundaries can change rounding.
fn prefill_chunk(native: usize) -> usize {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("RAPTOR_BATCH_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()));
    cap.map_or(native, |c: usize| c.clamp(1, native)).min(64)
}

// Combine short queued prompts within one native token budget. Never
// split a second prompt to fill leftover space or wait for arrivals.
fn admit_next(remaining: usize, budget: usize, elapsed: std::time::Duration) -> bool {
    remaining > 0 && remaining <= budget && elapsed < std::time::Duration::from_millis(50)
}

fn admitted_prefill(remaining: usize, budget: usize) -> usize {
    remaining.min(budget)
}

type JobParts = (
    GenRequest,
    Option<mpsc::Sender<String>>,
    Option<mpsc::UnboundedSender<TokenLogprob>>,
    oneshot::Sender<Result<GenResult, String>>,
);

/// The GPU went away: the caller drops the engine.
struct DeviceLost;

/// A request being decoded in a slot.
struct LiveJob {
    slot: ActiveSlot,
    greq: GenRequest,
    token_tx: Option<mpsc::Sender<String>>,
    lp_tx: Option<mpsc::UnboundedSender<TokenLogprob>>,
    lp_sent: usize,
    done_tx: oneshot::Sender<Result<GenResult, String>>,
}

pub struct BatchCoordinator {
    queue: Mutex<VecDeque<QueuedJob>>,
    /// Dropping the sender cancels this idle period, even if the timer has already fired.
    idle_timer: Mutex<Option<oneshot::Sender<()>>>,
    running: AtomicBool,
    /// The batcher is working on a request (from taking it off the queue until its answer is sent). A request that arrives
    /// while `running` but not `job_active` came after the previous one finished: a client sending turns back to back.
    job_active: AtomicBool,
    /// When a request last arrived while the batcher was already busy (ms since `epoch`, plus one;
    /// 0 = never). Hybrid models use it to decide between the single-request path and slots.
    last_overlap_ms: AtomicU64,
    epoch: Instant,
}

impl Default for BatchCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchCoordinator {
    pub fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            idle_timer: Mutex::new(None),
            running: AtomicBool::new(false),
            job_active: AtomicBool::new(false),
            last_overlap_ms: AtomicU64::new(0),
            epoch: Instant::now(),
        }
    }

    pub fn queue_len(&self) -> usize {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// How long after overlapping requests hybrid models keep using slots instead of the solo path.
    const OVERLAP_WINDOW_MS: u64 = 30_000;

    fn mark_overlap(&self) {
        self.last_overlap_ms
            .store(self.epoch.elapsed().as_millis() as u64 + 1, Ordering::Relaxed);
    }

    /// True when requests overlapped recently, so a lone request should still go through the slot path: only for
    /// engines that keep earlier turns for slots (`NativeEngine::solo_after_overlap`), as others move to a slot when
    /// needed. `RAPTOR_HYBRID_SOLO=1` turns this off (always solo when alone).
    fn recent_overlap(&self) -> bool {
        if Self::always_solo() {
            return false;
        }
        let at = self.last_overlap_ms.load(Ordering::Relaxed);
        at != 0 && (self.epoch.elapsed().as_millis() as u64 + 1).saturating_sub(at) < Self::OVERLAP_WINDOW_MS
    }

    fn always_solo() -> bool {
        static ALWAYS_SOLO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ALWAYS_SOLO.get_or_init(|| matches!(std::env::var("RAPTOR_HYBRID_SOLO").as_deref(), Ok("1" | "always")))
    }

    /// Whether a request for `model_id` is queued; `text_only` skips image requests (a hybrid model runs them alone, so
    /// they gain nothing from a slot).
    fn waiting(&self, model_id: &str, text_only: bool) -> bool {
        let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.iter()
            .any(|j| j.job.model_id == model_id && !(text_only && !j.job.greq.images.is_empty()))
    }

    /// Runs a request on the single-request path, from its prompt or, with `slot`, from where that slot is. Returns it as
    /// a slot again when another request arrived meanwhile (`hand_over`), or `None` when its answer was sent.
    fn run_solo(
        &self,
        st: &AppState,
        engine: &mut NativeEngine,
        model: &str,
        hand_over: bool,
        (greq, mut token_tx, lp_tx, done_tx): JobParts,
        slot: Option<ActiveSlot>,
    ) -> Result<Option<LiveJob>, DeviceLost> {
        let on_chunk = |_: u32, piece: &str| {
            if piece.is_empty() {
                return !token_tx.as_ref().map_or(done_tx.is_closed(), |tx| tx.is_closed());
            }
            if let Some(tx) = &mut token_tx {
                match tx.try_send(piece.to_string()) {
                    Ok(()) => true,
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        tracing::warn!(model, "SSE client channel full; cancelling slow stream");
                        false
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => false,
                }
            } else {
                !done_tx.is_closed()
            }
        };
        let hybrid = engine.cfg.is_hybrid;
        let yield_now = || hand_over && self.waiting(model, hybrid);
        let res = match slot {
            Some(slot) => engine.resume_solo(slot, &greq, on_chunk, &yield_now),
            None => engine.generate_yielding(&greq, on_chunk, &yield_now),
        };
        let res = match res {
            Ok(Generated::Slot(slot)) => {
                return Ok(Some(LiveJob {
                    slot: *slot,
                    greq,
                    token_tx,
                    lp_tx,
                    lp_sent: 0,
                    done_tx,
                }))
            }
            Ok(Generated::Done(gr)) => Ok(*gr),
            Err(e) => Err(e),
        };
        if let Ok(gr) = &res {
            st.tokens_generated_total
                .fetch_add(gr.timings.predicted_n as u64, Ordering::Relaxed);
            st.kv_radix_hits_total.fetch_add(gr.timings.cache_n as u64, Ordering::Relaxed);
            st.prompt_tokens_total
                .fetch_add((gr.timings.prompt_n + gr.timings.cache_n) as u64, Ordering::Relaxed);
        }
        let lost = res.as_ref().err().is_some_and(|e| e.is_device_lost());
        if let (Some(tx), Ok(gr)) = (&lp_tx, &res) {
            for l in &gr.logprobs {
                let _ = tx.send(l.clone());
            }
        }
        self.job_active.store(false, Ordering::Release);
        let _ = done_tx.send(res.map_err(|e| e.to_string()));
        if lost {
            Err(DeviceLost)
        } else {
            Ok(None)
        }
    }

    const MAX_QUEUE_DEPTH: usize = 128;

    pub fn submit(self: &Arc<Self>, st: Arc<AppState>, job: BatchJob) {
        self.submit_traced(st, job, None);
    }

    pub(crate) fn submit_traced(self: &Arc<Self>, st: Arc<AppState>, job: BatchJob, trace: Option<crate::telemetry::Trace>) {
        // Read before queueing: the loop may take this job and set the flag again before the check below.
        let busy = self.job_active.load(Ordering::Acquire);
        {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() >= Self::MAX_QUEUE_DEPTH {
                let _ = job.done_tx.send(Err("batch queue full".into()));
                return;
            }
            self.cancel_idle_timer();
            q.push_back(QueuedJob {
                job,
                trace,
                queued_at: Instant::now(),
            });
        }
        if self
            .running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let coord = Arc::clone(self);
            tokio::task::spawn_blocking(move || coord.run_loop(st));
        } else if busy {
            // The batcher was already working on a request: this one overlaps with it. (Between requests the loop
            // still runs for a moment after sending an answer; a client's next turn arriving then is not an overlap.)
            self.mark_overlap();
        }
    }

    pub(crate) fn cancel_idle_timer(&self) {
        self.idle_timer.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    fn arm_idle_timer(&self) -> oneshot::Receiver<()> {
        let (tx, rx) = oneshot::channel();
        *self.idle_timer.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
        rx
    }

    fn schedule_idle_shrink(&self, st: &Arc<AppState>) {
        let guard = st.native.blocking_lock();
        let Some(active) = guard.as_ref() else { return };
        let Some((_, grace_ms)) = active.engine.idle_shrink_target() else {
            return;
        };
        let Some(deadline) = Instant::now().checked_add(std::time::Duration::from_millis(grace_ms)) else {
            tracing::warn!(grace_ms, "raptor: idle shrink grace out of range");
            return;
        };
        // Serialize arming with submit, but never hold the queue while waiting for the engine.
        let mut cancelled = {
            let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            if !q.is_empty() {
                return;
            }
            self.arm_idle_timer()
        };
        let id = active.id.clone();
        let weak = Arc::downgrade(st);
        tracing::debug!(model = %id, grace_ms, "raptor: idle shrink grace scheduled");
        tokio::spawn(async move {
            tokio::select! {
                _ = &mut cancelled => return,
                _ = tokio::time::sleep_until(deadline.into()) => {}
            }
            let Some(st) = weak.upgrade() else { return };
            tokio::task::spawn_blocking(move || {
                let mut guard = st.native.blocking_lock();
                let Some(active) = guard.as_mut() else { return };
                // A submit can race the timeout, even finishing a whole turn before we get the lock.
                // Only the original, still-open receiver authorizes this shrink.
                if active.id != id || !st.batcher.claim_idle_timer(&mut cancelled) {
                    return;
                }
                // This task runs outside run_loop's panic guard. Never reuse a partially rebuilt engine.
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| active.engine.release_idle_context()));
                let Ok(result) = result else {
                    tracing::error!(model = %id, "raptor: idle shrink panicked; discarding engine");
                    st.forget_native_after_device_loss(&mut guard, &id);
                    return;
                };
                match result {
                    Ok(true) => tracing::info!(
                        model = %id, capacity = active.engine.kv_capacity(), "raptor: idle context released after grace"
                    ),
                    Ok(false) => return,
                    Err(e) if e.is_device_lost() => {
                        st.forget_native_after_device_loss(&mut guard, &id);
                        return;
                    }
                    Err(e) => tracing::warn!(model = %id, error = %e, "raptor: idle context release failed"),
                }
                st.cache_engine_status(&active.id, &active.engine);
            });
        });
    }

    fn claim_idle_timer(&self, cancelled: &mut oneshot::Receiver<()>) -> bool {
        let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !q.is_empty() || !matches!(cancelled.try_recv(), Err(oneshot::error::TryRecvError::Empty)) {
            return false;
        }
        self.cancel_idle_timer();
        true
    }

    fn run_loop(&self, st: Arc<AppState>) {
        // If the loop unwinds (engine panic), clear `running` so the next submit can respawn it instead of
        // leaving every later request queued forever, and drop the engine: its live slots and pending
        // prompts were lost mid-flight (leaked KV pages, recurrent slots, hybrid_pending), and the
        // tokio mutex does not poison, so the next request would otherwise run on corrupt state.
        struct RunningGuard<'a>(&'a AtomicBool, &'a Arc<AppState>);
        impl Drop for RunningGuard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    if let Ok(mut g) = self.1.native.try_lock() {
                        if let Some(a) = g.take() {
                            let id = a.id.clone();
                            // A second panic while unwinding would abort the process.
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(a)));
                            self.1.forget_native_after_device_loss(&mut g, &id);
                        }
                    }
                    self.0.store(false, Ordering::Release);
                }
            }
        }
        let _running_guard = RunningGuard(&self.running, &st);
        /// A request whose prompt is still being evaluated chunk by chunk between other slots' decode steps.
        struct PendingJob {
            slot: PendingSlot,
            greq: GenRequest,
            token_tx: Option<mpsc::Sender<String>>,
            lp_tx: Option<mpsc::UnboundedSender<TokenLogprob>>,
            done_tx: oneshot::Sender<Result<GenResult, String>>,
        }

        'serve: loop {
            let first = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                q.pop_front()
            };
            let Some(QueuedJob {
                job: first_job,
                trace: first_trace,
                queued_at: first_queued_at,
            }) = first
            else {
                self.job_active.store(false, Ordering::Release);
                self.schedule_idle_shrink(&st);
                self.running.store(false, Ordering::Release);
                // Double-check against a race between pop_front and store(false)
                if self.queue.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                    break;
                }
                if self
                    .running
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    break;
                }
                continue;
            };

            self.job_active.store(true, Ordering::Release);
            if first_job.done_tx.is_closed() {
                continue; // the client gave up while the job was queued
            }
            if let Err(e) = first_job.greq.control.check() {
                let _ = first_job.done_tx.send(Err(e.to_string()));
                continue;
            }
            let queue_wait_ms = first_queued_at.elapsed().as_secs_f64() * 1000.0;
            let target_model = first_job.model_id.clone();
            // `ensure_native` releases the load lock before this thread takes the engine lock again, so
            // a request for another model (or the idle watchdog) can swap or unload the model in
            // between. Load again instead of failing the request: each round either finds the model
            // resident or loads it, and a swap that outpaces us several times in a row is reported.
            let mut guard = st.native.blocking_lock();
            let mut attempts = 0;
            while guard.as_ref().map(|a| a.id.as_str()) != Some(target_model.as_str()) && attempts < 5 {
                if first_job.done_tx.is_closed() {
                    continue 'serve;
                }
                if let Err(e) = first_job.greq.control.check() {
                    let _ = first_job.done_tx.send(Err(e.to_string()));
                    continue 'serve;
                }
                attempts += 1;
                drop(guard);
                if first_job.done_tx.is_closed() {
                    continue 'serve;
                }
                if let Err(e) = first_job.greq.control.check() {
                    let _ = first_job.done_tx.send(Err(e.to_string()));
                    continue 'serve;
                }
                if let Some(entry) = st.find_model(&target_model) {
                    if first_job.done_tx.is_closed() {
                        continue 'serve;
                    }
                    if let Err(e) = first_job.greq.control.check() {
                        let _ = first_job.done_tx.send(Err(e.to_string()));
                        continue 'serve;
                    }
                    if let Err(e) = tokio::runtime::Handle::current().block_on(st.ensure_native(&entry)) {
                        let _ = first_job.done_tx.send(Err(e));
                        continue 'serve;
                    }
                } else {
                    guard = st.native.blocking_lock();
                    break;
                }
                guard = st.native.blocking_lock();
            }
            if first_job.done_tx.is_closed() {
                continue;
            }
            if let Err(e) = first_job.greq.control.check() {
                let _ = first_job.done_tx.send(Err(e.to_string()));
                continue;
            }
            let Some(active) = guard.as_mut() else {
                let _ = first_job.done_tx.send(Err("native engine not loaded".into()));
                continue;
            };
            if active.id != target_model {
                let _ = first_job.done_tx.send(Err(format!(
                    "model mismatch: requested '{target_model}' but '{}' is currently loaded",
                    active.id
                )));
                continue;
            }
            // MTP, prompt lookup, DFlash and draft models work on the single-request path: a lone request runs there and
            // moves to a slot as soon as another one arrives.
            let hybrid = active.engine.cfg.is_hybrid;
            let hand_over = active.engine.can_hand_over() && !Self::always_solo();
            let alone = active.engine.slots_only_when_concurrent(&first_job.greq)
                && ((hand_over && active.engine.solo_after_overlap()) || !self.recent_overlap())
                && !self.waiting(&target_model, false);
            let mut live: Vec<LiveJob> = Vec::new();
            if !active.engine.supports_multi_slot() || alone || active.engine.needs_solo(&first_job.greq) {
                if let Some(trace) = &first_trace {
                    trace.admission(queue_wait_ms, 1);
                    trace.engine_admitted(&active.engine);
                }
                let BatchJob {
                    greq,
                    token_tx,
                    lp_tx,
                    done_tx,
                    ..
                } = first_job;
                match self.run_solo(
                    &st,
                    &mut active.engine,
                    &target_model,
                    hand_over,
                    (greq, token_tx, lp_tx, done_tx),
                    None,
                ) {
                    Ok(Some(job)) => live.push(job),
                    Ok(None) => {
                        st.cache_engine_status(&active.id, &active.engine);
                        st.governor.blocking_lock().touch(&target_model, Instant::now());
                        continue;
                    }
                    Err(DeviceLost) => {
                        st.forget_native_after_device_loss(&mut guard, &target_model);
                        continue;
                    }
                }
            } else {
                match active.engine.open_slot(first_job.greq.clone()) {
                    Ok(slot) => {
                        if let Some(trace) = &first_trace {
                            trace.admission(queue_wait_ms, 1);
                            trace.engine_admitted(&active.engine);
                        }
                        live.push(LiveJob {
                            slot,
                            greq: first_job.greq,
                            token_tx: first_job.token_tx,
                            lp_tx: first_job.lp_tx,
                            lp_sent: 0,
                            done_tx: first_job.done_tx,
                        })
                    }
                    Err(e) => {
                        let _ = first_job.done_tx.send(Err(e.to_string()));
                        if e.is_device_lost() {
                            st.forget_native_after_device_loss(&mut guard, &target_model);
                        }
                        continue;
                    }
                }
            }

            // Continuous batching loop: admit newly arrived compatible jobs between every decode step!
            let mut pending: Vec<PendingJob> = Vec::new();
            let mut busy_at: Option<usize> = None;
            // Extract slots slice temporarily for step_slots
            let mut slots_tmp: Vec<ActiveSlot> = Vec::with_capacity(MAX_BATCH_SLOTS);
            let mut metas: Vec<(
                Option<mpsc::Sender<String>>,
                oneshot::Sender<Result<GenResult, String>>,
                Option<mpsc::UnboundedSender<TokenLogprob>>,
                usize,
                GenRequest,
            )> = Vec::with_capacity(MAX_BATCH_SLOTS);
            while !live.is_empty() || !pending.is_empty() {
                // Admit any queued jobs for the same model up to MAX_BATCH_SLOTS (avoiding HOL blocking)
                while live.len() + pending.len() < MAX_BATCH_SLOTS {
                    // No device memory was left for another hybrid sequence: do not re-tokenize the
                    // waiting prompt every decode step, wait until a running slot finishes.
                    if busy_at.is_some_and(|n| live.len() + pending.len() >= n) {
                        break;
                    }
                    busy_at = None;
                    // A pending hybrid prompt owns the executor's working recurrent state: nothing else that
                    // touches it (another prompt, an image request) may start until it completes.
                    if active.engine.chunked_prefill_exclusive() && !pending.is_empty() {
                        break;
                    }
                    let next_opt = {
                        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                        q.iter()
                            .position(|j| j.job.model_id == target_model)
                            // A request that must run solo (an image on a hybrid model) waits at the head of the
                            // queue until the running slots finish, then runs on the single-request path.
                            .filter(|&pos| !active.engine.needs_solo(&q[pos].job.greq))
                            .and_then(|pos| q.remove(pos).map(|j| (pos, j)))
                    };
                    let Some((qpos, QueuedJob { job, trace, queued_at })) = next_opt else {
                        break;
                    };
                    if job.done_tx.is_closed() {
                        continue; // the client gave up while the job was queued
                    }
                    if let Err(e) = job.greq.control.check() {
                        let _ = job.done_tx.send(Err(e.to_string()));
                        continue;
                    }
                    let queue_wait_ms = queued_at.elapsed().as_secs_f64() * 1000.0;
                    let BatchJob {
                        model_id,
                        greq,
                        token_tx,
                        lp_tx,
                        done_tx,
                    } = job;
                    // While other slots stream, evaluate this prompt in chunks between their decode steps.
                    if (!live.is_empty() || !pending.is_empty()) && active.engine.can_chunk_prefill(&greq) {
                        match active.engine.begin_slot_chunked(greq.clone()) {
                            Ok(mut slot) => {
                                if let Some(trace) = &trace {
                                    trace.admission(queue_wait_ms, live.len() + pending.len() + 1);
                                    trace.engine_admitted(&active.engine);
                                }
                                if !live.is_empty() {
                                    slot.defer_drafter();
                                }
                                pending.push(PendingJob {
                                    slot,
                                    greq,
                                    token_tx,
                                    lp_tx,
                                    done_tx,
                                });
                            }
                            Err(e @ (raptor_engine::EngineError::SlotsBusy | raptor_engine::EngineError::KvExhausted))
                                if matches!(e, raptor_engine::EngineError::SlotsBusy) || !(live.is_empty() && pending.is_empty()) =>
                            {
                                // No device memory / KV pages for another sequence: wait for a slot to finish (KV exhaustion only waits
                                // while other slots can free pages, otherwise it fails like before).
                                {
                                    // Back to its original queue position so other models' jobs ahead of it keep theirs.
                                    let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                                    let at = qpos.min(q.len());
                                    q.insert(
                                        at,
                                        QueuedJob {
                                            job: BatchJob {
                                                model_id,
                                                greq,
                                                token_tx,
                                                lp_tx,
                                                done_tx,
                                            },
                                            trace,
                                            queued_at,
                                        },
                                    );
                                }
                                busy_at = Some(live.len() + pending.len());
                                break;
                            }
                            Err(e) => {
                                let _ = done_tx.send(Err(e.to_string()));
                                if e.is_device_lost() {
                                    break;
                                }
                            }
                        }
                        continue;
                    }
                    match active.engine.open_slot(greq.clone()) {
                        Ok(slot) => {
                            if let Some(trace) = &trace {
                                trace.admission(queue_wait_ms, live.len() + pending.len() + 1);
                                trace.engine_admitted(&active.engine);
                            }
                            live.push(LiveJob {
                                slot,
                                greq,
                                token_tx,
                                lp_tx,
                                lp_sent: 0,
                                done_tx,
                            })
                        }
                        Err(e @ (raptor_engine::EngineError::SlotsBusy | raptor_engine::EngineError::KvExhausted))
                            if matches!(e, raptor_engine::EngineError::SlotsBusy) || !(live.is_empty() && pending.is_empty()) =>
                        {
                            // No device memory / KV pages for another sequence: wait for a slot to finish (KV exhaustion only waits
                            // while other slots can free pages, otherwise it fails like before).
                            {
                                // Back to its original queue position so other models' jobs ahead of it keep theirs.
                                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                                let at = qpos.min(q.len());
                                q.insert(
                                    at,
                                    QueuedJob {
                                        job: BatchJob {
                                            model_id,
                                            greq,
                                            token_tx,
                                            lp_tx,
                                            done_tx,
                                        },
                                        trace,
                                        queued_at,
                                    },
                                );
                            }
                            busy_at = Some(live.len() + pending.len());
                            break;
                        }
                        Err(e) => {
                            let _ = done_tx.send(Err(e.to_string()));
                            if e.is_device_lost() {
                                // Stop admitting: the next decode step fails with the same loss and
                                // runs the shared recovery (forget the engine, fail every live job).
                                break;
                            }
                        }
                    }
                }

                // One slot left and nobody waiting: back to the single-request path if the model drafts only there.
                if hand_over
                    && pending.is_empty()
                    && live.len() == 1
                    && active.engine.can_resume_solo(&live[0].slot, &live[0].greq)
                    && !self.waiting(&target_model, hybrid)
                {
                    if let Some(lj) = live.pop() {
                        let parts = (lj.greq, lj.token_tx, lj.lp_tx, lj.done_tx);
                        match self.run_solo(&st, &mut active.engine, &target_model, hand_over, parts, Some(lj.slot)) {
                            Ok(Some(job)) => live.push(job),
                            Ok(None) => {}
                            Err(DeviceLost) => {
                                st.forget_native_after_device_loss(&mut guard, &target_model);
                                continue 'serve;
                            }
                        }
                    }
                    continue;
                }

                // Finish each slot while its own logits are still current.
                let started = Instant::now();
                let chunk = prefill_chunk(active.engine.prefill_chunk_hint());
                let mut budget = chunk;
                while !pending.is_empty() {
                    if pending[0].done_tx.is_closed() {
                        let pj = pending.remove(0);
                        active.engine.abort_pending(pj.slot);
                    } else if let Err(e) = pending[0].greq.control.check() {
                        let pj = pending.remove(0);
                        active.engine.abort_pending(pj.slot);
                        let _ = pj.done_tx.send(Err(e.to_string()));
                    } else {
                        let remaining = pending[0].slot.remaining();
                        let admitted = admitted_prefill(remaining, budget);
                        budget -= admitted;
                        match active.engine.advance_prefill(&mut pending[0].slot, admitted) {
                            Ok(false) => break,
                            Ok(true) => {
                                let PendingJob {
                                    slot,
                                    greq,
                                    token_tx,
                                    lp_tx,
                                    done_tx,
                                } = pending.remove(0);
                                match active.engine.finish_slot(slot) {
                                    Ok(slot) => live.push(LiveJob {
                                        slot,
                                        greq,
                                        token_tx,
                                        lp_tx,
                                        lp_sent: 0,
                                        done_tx,
                                    }),
                                    Err(e) => {
                                        let _ = done_tx.send(Err(e.to_string()));
                                        if e.is_device_lost() {
                                            let msg = e.to_string();
                                            for pj in pending.drain(..) {
                                                active.engine.abort_pending(pj.slot);
                                                let _ = pj.done_tx.send(Err(msg.clone()));
                                            }
                                            if live.is_empty() {
                                                st.forget_native_after_device_loss(&mut guard, &target_model);
                                                continue 'serve;
                                            }
                                            // Live slots remain: their next decode step fails with the same
                                            // loss and runs the shared recovery.
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                let lost = e.is_device_lost();
                                // A failed evaluation may have left the executor inconsistent: fail this
                                // request, and on device loss every other pending one too.
                                let failed: Vec<PendingJob> = if lost {
                                    std::mem::take(&mut pending)
                                } else {
                                    vec![pending.remove(0)]
                                };
                                for pj in failed {
                                    active.engine.abort_pending(pj.slot);
                                    let _ = pj.done_tx.send(Err(msg.clone()));
                                }
                                if lost && live.is_empty() {
                                    st.forget_native_after_device_loss(&mut guard, &target_model);
                                    continue 'serve;
                                }
                            }
                        }
                    }
                    if !pending
                        .first()
                        .is_some_and(|p| admit_next(p.slot.remaining(), budget, started.elapsed()))
                    {
                        break;
                    }
                }
                if live.is_empty() {
                    continue; // only prompts still being evaluated: no decode step this round
                }

                for lj in live.drain(..) {
                    if let Err(e) = lj.greq.control.check() {
                        let tail = active.engine.abort_slot(lj.slot);
                        if let Some(tx) = lj.token_tx {
                            if !tail.is_empty() {
                                let _ = tx.try_send(tail);
                            }
                        }
                        let _ = lj.done_tx.send(Err(e.to_string()));
                        continue;
                    }
                    slots_tmp.push(lj.slot);
                    metas.push((lj.token_tx, lj.done_tx, lj.lp_tx, lj.lp_sent, lj.greq));
                }
                if slots_tmp.is_empty() {
                    continue;
                }

                let step_res = active.engine.step_slots(&mut slots_tmp, |idx, _tok, piece| {
                    if metas[idx].4.control.check().is_err() {
                        return false;
                    }
                    if piece.is_empty() {
                        return !metas[idx].1.is_closed();
                    }
                    if let Some(tx) = &metas[idx].0 {
                        match tx.try_send(piece.to_string()) {
                            Ok(()) => true,
                            Err(mpsc::error::TrySendError::Full(_)) => {
                                tracing::warn!(model = %target_model, slot = idx, "SSE client channel full; decoupling slow slot");
                                false
                            }
                            Err(mpsc::error::TrySendError::Closed(_)) => false,
                        }
                    } else {
                        !metas[idx].1.is_closed()
                    }
                });

                match step_res {
                    Ok(done_flags) => {
                        for ((slot, (token_tx, done_tx, lp_tx, mut lp_sent, greq)), is_done) in
                            slots_tmp.drain(..).zip(metas.drain(..)).zip(done_flags)
                        {
                            if let Err(e) = greq.control.check() {
                                let tail = active.engine.abort_slot(slot);
                                if let Some(tx) = token_tx {
                                    if !tail.is_empty() {
                                        let _ = tx.try_send(tail);
                                    }
                                }
                                let _ = done_tx.send(Err(e.to_string()));
                                continue;
                            }
                            if let Some(tx) = &lp_tx {
                                for l in &slot.logprobs()[lp_sent..] {
                                    let _ = tx.send(l.clone());
                                }
                                lp_sent = slot.logprobs().len();
                            }
                            if is_done {
                                let gr = active.engine.close_slot(slot);
                                st.tokens_generated_total
                                    .fetch_add(gr.timings.predicted_n as u64, Ordering::Relaxed);
                                st.kv_radix_hits_total.fetch_add(gr.timings.cache_n as u64, Ordering::Relaxed);
                                st.prompt_tokens_total
                                    .fetch_add((gr.timings.prompt_n + gr.timings.cache_n) as u64, Ordering::Relaxed);
                                let _ = done_tx.send(Ok(gr));
                            } else {
                                live.push(LiveJob {
                                    slot,
                                    greq,
                                    token_tx,
                                    lp_tx,
                                    lp_sent,
                                    done_tx,
                                });
                            }
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        for (slot, (tx, done_tx, _lp, _n, _greq)) in slots_tmp.drain(..).zip(metas.drain(..)) {
                            let tail = active.engine.abort_slot(slot);
                            if let Some(tx) = tx {
                                if !tail.is_empty() {
                                    let _ = tx.try_send(tail);
                                }
                            }
                            let _ = done_tx.send(Err(msg.clone()));
                        }
                        for pj in pending.drain(..) {
                            active.engine.abort_pending(pj.slot);
                            let _ = pj.done_tx.send(Err(msg.clone()));
                        }
                        if e.is_device_lost() {
                            st.forget_native_after_device_loss(&mut guard, &target_model);
                            continue 'serve;
                        }
                        break;
                    }
                }
            }
            st.cache_engine_status(&active.id, &active.engine);
            st.governor.blocking_lock().touch(&target_model, Instant::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancelled_while_waiting_for_native_lock_leaves_batcher_usable() {
        let st = AppState::new(crate::ServerConfig {
            models_dirs: vec![],
            ..Default::default()
        });
        let guard = st.native.lock().await;
        let control = raptor_engine::RequestControl::default();
        let greq = GenRequest {
            control: control.clone(),
            prompt: "test".into(),
            parse_special: false,
            max_tokens: 4,
            sampler: raptor_engine::SamplerParams::greedy(),
            stop: Vec::new(),
            json_mode: false,
            json_schema: None,
            logprobs: None,
            thinking: None,
            images: Vec::new(),
            numbered_lookup_sources: Vec::new(),
        };
        let (done_tx, done_rx) = oneshot::channel();
        st.batcher.submit(
            Arc::clone(&st),
            BatchJob {
                model_id: "missing-synthetic-model".into(),
                greq: greq.clone(),
                token_tx: None,
                lp_tx: None,
                done_tx,
            },
        );
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while !st.batcher.job_active.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("batcher did not dequeue the job");
        control.cancel();
        drop(guard);
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), done_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.unwrap_err(), raptor_engine::EngineError::Cancelled.to_string());
        assert!(st.native.lock().await.is_none());

        let (done_tx, done_rx) = oneshot::channel();
        st.batcher.submit(
            Arc::clone(&st),
            BatchJob {
                model_id: "missing-synthetic-model".into(),
                greq: GenRequest {
                    control: Default::default(),
                    ..greq
                },
                token_tx: None,
                lp_tx: None,
                done_tx,
            },
        );
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), done_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.unwrap_err(), "native engine not loaded");
    }

    #[test]
    fn short_prompts_share_bounded_prefill_budget() {
        use std::time::Duration;
        assert!(admit_next(64, 64, Duration::ZERO));
        assert!(!admit_next(65, 64, Duration::ZERO));
        assert!(!admit_next(1, 0, Duration::ZERO));
        assert!(!admit_next(1, 64, Duration::from_millis(50)));
    }

    #[test]
    fn admitted_prefill_never_exceeds_the_remaining_budget() {
        assert_eq!(admitted_prefill(4096, 9), 9);
        assert_eq!(admitted_prefill(4, 9), 4);
        assert_eq!(admitted_prefill(4096, 0), 0);
    }

    #[test]
    fn long_prefill_leaves_decode_a_turn_between_budgets() {
        let mut remaining = 16_384;
        let mut decoded = 0;
        let budget = 64;
        while remaining > 0 {
            let evaluated = admitted_prefill(remaining, budget);
            assert!(evaluated <= budget);
            remaining -= evaluated;
            decoded += 1;
            if remaining > 0 {
                assert!(decoded * budget <= 16_384);
            }
        }
        assert_eq!(decoded, 256);
    }

    #[test]
    fn idle_timer_is_single_use() {
        let c = BatchCoordinator::new();
        let mut timer = c.arm_idle_timer();
        assert!(c.claim_idle_timer(&mut timer));
        assert!(!c.claim_idle_timer(&mut timer));
    }

    #[test]
    fn submit_cancels_an_expired_timer_before_engine_lock() {
        let c = BatchCoordinator::new();
        let mut timer = c.arm_idle_timer();
        c.cancel_idle_timer();
        assert!(!c.claim_idle_timer(&mut timer));
    }

    #[test]
    fn stale_timer_cannot_claim_a_later_idle_period() {
        let c = BatchCoordinator::new();
        let mut old = c.arm_idle_timer();
        let mut new = c.arm_idle_timer();
        assert!(!c.claim_idle_timer(&mut old));
        assert!(c.claim_idle_timer(&mut new));
    }

    #[test]
    fn overlap_window_is_sticky_but_expires() {
        let c = BatchCoordinator::new();
        assert!(!c.recent_overlap(), "no overlap seen yet: lone hybrid requests stay solo");
        c.mark_overlap();
        assert!(c.recent_overlap(), "right after an overlap, lone requests use slots");
        // Same coordinator, but its clock started 100 s ago and the overlap happened at its start.
        let old = BatchCoordinator {
            epoch: Instant::now() - std::time::Duration::from_secs(100),
            ..BatchCoordinator::new()
        };
        old.last_overlap_ms.store(1, Ordering::Relaxed);
        assert!(!old.recent_overlap(), "an overlap older than the window no longer counts");
    }
}
