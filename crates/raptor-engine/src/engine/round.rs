//! One synchronous round borrows an executor. A request retains its own policy
//! state across callbacks. No callback or pointer escapes the call to drive().
use crate::EngineError;

// Shared action codes with generation.blood.
pub(super) const ANCHOR: usize = 0;
pub(super) const SHIFT: usize = 1;
pub(super) const PROPOSE: usize = 2;
pub(super) const PAIR: usize = 3;
pub(super) const PLAIN: usize = 4;

#[derive(Default)]
#[repr(C)]
pub(super) struct Round {
    pub generated: usize,
    pub context: usize,
    pub remaining: usize,
    pub room: usize,
    pub head: usize,
    pub tail: usize,
    pub step: usize,
    pub lookup_width: usize,
    lookup_cool: usize,
    lookup_miss: usize,
    pub block_retry: usize,
    pub drive_wait: usize,
    drive_misses: usize,
    pub phase: usize,
    pub shift: bool,
    pub pair: bool,
    pub fallback: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct DraftInputs {
    pub depth: usize,
    pub cap: usize,
    pub block: usize,
    pub drive: usize,
    pub native_hits: usize,
    pub native_trials: usize,
    pub enabled: bool,
    pub mtp: bool,
    pub hidden: bool,
    pub lookup: bool,
    pub draft: bool,
    pub active: bool,
    pub constrained: bool,
    pub limited: bool,
    pub route: bool,
}

#[repr(C)]
#[derive(Debug, Default, PartialEq)]
pub(super) struct DraftPlan {
    pub width: usize,
    pub block: usize,
    pub drive: usize,
    pub mtp: bool,
    pub lookup: bool,
    pub chain: bool,
    pub scan: bool,
    pub drive_ready: bool,
    pub no_capacity: bool,
    pub prefer_native: bool,
}

#[cfg(feature = "blood")]
#[repr(C)]
struct Outcome {
    drive: bool,
    moe: bool,
    wide: bool,
    active: bool,
    external: bool,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_generate(
        step: unsafe extern "C" fn(*mut (), &mut Round) -> bool,
        ctx: *mut (),
        r: &mut Round,
        limit: usize,
        capacity: usize,
    ) -> bool;
    fn raptor_draft_plan(r: &mut Round, input: &DraftInputs, output: &mut DraftPlan);
    fn raptor_feedback(r: &mut Round, emitted: usize, kept: usize, proposed: usize, input: &Outcome, minimum: usize, cap: usize);
}

impl Round {
    pub fn plan(&mut self, input: DraftInputs) -> DraftPlan {
        #[cfg(feature = "blood")]
        {
            let mut output = DraftPlan::default();
            unsafe { raptor_draft_plan(self, &input, &mut output) };
            crate::blood::check_trap();
            output
        }
        #[cfg(not(feature = "blood"))]
        self.plan_reference(input)
    }

    #[cfg(any(test, not(feature = "blood")))]
    fn plan_reference(&mut self, input: DraftInputs) -> DraftPlan {
        let mut lookup = input.enabled && !input.mtp && (input.lookup || input.draft || input.active);
        if lookup && !input.active && self.lookup_cool > 0 {
            self.lookup_cool -= 1;
            lookup = false;
        }
        let mtp = input.mtp && input.hidden;
        self.pair = mtp && input.depth > 0;
        let drive = self.room.min(input.drive);
        DraftPlan {
            mtp,
            lookup,
            drive,
            width: self.room.min(if input.active || input.draft {
                input.cap
            } else {
                self.lookup_width
            }),
            chain: mtp && input.depth >= 2,
            scan: (mtp || input.enabled || input.constrained || (input.drive >= 2 && input.limited))
                && (input.block > 0 || input.drive >= 2),
            block: if self.generated >= self.block_retry {
                input.block.min(self.room + 1)
            } else {
                0
            },
            drive_ready: input.drive >= 2 && self.generated >= self.drive_wait,
            no_capacity: drive == 0 || (!input.route && drive < 2),
            prefer_native: mtp && (input.native_trials < 4 || input.native_hits * 4 >= input.native_trials * 3),
        }
    }

    pub fn feedback(
        &mut self,
        emitted: usize,
        kept: usize,
        proposed: usize,
        drive: bool,
        moe: bool,
        wide: bool,
        active: bool,
        external: bool,
        minimum: usize,
        cap: usize,
    ) {
        #[cfg(feature = "blood")]
        {
            unsafe {
                raptor_feedback(
                    self,
                    emitted,
                    kept,
                    proposed,
                    &Outcome {
                        drive,
                        moe,
                        wide,
                        active,
                        external,
                    },
                    minimum,
                    cap,
                )
            };
            crate::blood::check_trap();
        }
        #[cfg(not(feature = "blood"))]
        if drive {
            if kept * 2 < proposed {
                self.drive_misses = (self.drive_misses + 1).min(5);
                self.drive_wait = emitted + ((if moe { 16 } else { 4 }) << self.drive_misses);
            } else {
                self.drive_misses = 0;
            }
        } else if wide {
            if kept < proposed / 2 {
                self.block_retry = emitted + 32;
            }
        } else if !active {
            if kept == 0 {
                self.lookup_miss = (self.lookup_miss + 1).min(4);
                self.lookup_cool = 2 << self.lookup_miss;
                self.lookup_width = minimum;
            } else {
                self.lookup_miss = 0;
                self.lookup_cool = 0;
                if !external {
                    self.lookup_width = if kept == proposed {
                        (self.lookup_width + 2).min(cap)
                    } else {
                        (kept + 1).clamp(minimum, cap)
                    };
                }
            }
        }
    }
}

#[cfg(feature = "blood")]
pub(super) fn execute<T, F: FnMut(&mut T) -> Result<bool, EngineError>>(
    run: &mut F,
    launch: impl FnOnce(unsafe extern "C" fn(*mut (), &mut T) -> bool, *mut ()) -> bool,
) -> Result<(), EngineError> {
    struct Context<'a, F> {
        run: &'a mut F,
        error: Option<EngineError>,
        panic: Option<Box<dyn std::any::Any + Send>>,
    }
    unsafe extern "C" fn step<T, F: FnMut(&mut T) -> Result<bool, EngineError>>(ptr: *mut (), round: &mut T) -> bool {
        // SAFETY: the driver invokes this synchronously, once per action,
        // on the originating thread with the matching monomorphized callback.
        let context = unsafe { &mut *ptr.cast::<Context<'_, F>>() };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (context.run)(round))) {
            Ok(Ok(next)) => next,
            Ok(Err(e)) => {
                context.error = Some(e);
                false
            }
            Err(e) => {
                context.panic = Some(e);
                false
            }
        }
    }
    let mut ctx = Context {
        run,
        error: None,
        panic: None,
    };
    // The Blood ABI represents function and data addresses as 64-bit words.
    // This library is built only on native 64-bit targets.
    let valid = crate::blood::checked(launch(step::<T, F>, std::ptr::from_mut(&mut ctx).cast()));
    if let Some(e) = ctx.panic {
        std::panic::resume_unwind(e);
    }
    if let Some(e) = ctx.error {
        return Err(e);
    }
    if !valid {
        return Err(EngineError::Backend("invalid progress in Blood execution".into()));
    }
    Ok(())
}

pub(super) fn drive<F>(
    generated: usize,
    context: usize,
    limit: usize,
    capacity: usize,
    lookup_width: usize,
    mut run: F,
) -> Result<(), EngineError>
where
    F: FnMut(&mut Round) -> Result<bool, EngineError>,
{
    let mut r = Round {
        generated,
        context,
        lookup_width,
        ..Default::default()
    };
    #[cfg(feature = "blood")]
    {
        execute(&mut run, |step, ctx| unsafe { raptor_generate(step, ctx, &mut r, limit, capacity) })?;
    }
    #[cfg(not(feature = "blood"))]
    while r.generated < limit && r.context < capacity {
        r.remaining = limit - r.generated - 1;
        r.room = r.remaining.min(capacity - r.context - 1).saturating_sub(1);
        r.step += 1;
        r.head = 0;
        r.tail = 0;
        if capacity >= 64 && r.context + 1 == capacity && r.remaining > 0 {
            r.head = (capacity / 8).clamp(4, 256);
            r.tail = (r.head + (capacity / 4).max(16)).min(capacity - 1);
        }
        r.phase = ANCHOR;
        r.fallback = false;
        r.pair = false;
        r.shift = false;
        if !run(&mut r)? || r.generated >= limit {
            break;
        }
        if r.context >= capacity {
            if r.head == 0 || !r.shift {
                break;
            }
            r.phase = SHIFT;
            if !run(&mut r)? {
                break;
            }
            continue;
        }
        r.phase = PROPOSE;
        if !run(&mut r)? {
            break;
        }
        if r.fallback && r.pair {
            r.phase = PAIR;
            r.fallback = false;
            if !run(&mut r)? {
                break;
            }
        }
        if r.fallback {
            r.phase = PLAIN;
            r.fallback = false;
            if !run(&mut r)? {
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resumes_after_shift_and_obeys_budget() {
        let mut seen = vec![];
        drive(0, 63, 4, 64, 3, |r| {
            match r.phase {
                ANCHOR => {
                    seen.push((r.context, r.room, r.remaining));
                    r.generated += 1;
                    r.context += 1;
                    r.shift = true;
                }
                SHIFT => r.context -= r.tail - r.head,
                PROPOSE => {}
                _ => panic!("unexpected action"),
            }
            Ok(true)
        })
        .unwrap();
        assert_eq!(seen, [(63, 0, 3), (48, 1, 2), (49, 0, 1), (50, 0, 0)]);
    }
    #[test]
    fn stops_on_error_and_does_not_run_at_limit() {
        drive(3, 5, 3, 64, 1, |_| panic!("exhausted")).unwrap();
        let err = drive(0, 5, 3, 64, 1, |_| Err(EngineError::Backend("sentinel".into())));
        assert!(matches!(err,Err(EngineError::Backend(message)) if message=="sentinel"));
    }
}

/// One sampled draw must see every previously committed token. Preselected
/// IDs instead need only a single Emit for the entire matching prefix.
#[derive(Debug)]
pub(super) enum Operation {
    Draw(usize),
    Emit(std::ops::Range<usize>),
}

pub(super) enum Observation {
    Drawn(u32, bool),
    Sent,
    EndOfGeneration(usize),
    Stopped(usize),
}

#[repr(C)]
#[derive(Debug, Default, PartialEq)]
pub(super) struct Commit {
    pub accepted: usize,
    pub kept: usize,
    pub next: u32,
    pub forced: bool,
    pub rollback: bool,
    pub stopped: bool,
    pub ema: f32,
}

#[cfg(feature = "blood")]
#[repr(C)]
struct RowWindow {
    start: usize,
    end: usize,
    token: u32,
    accepted: bool,
    stopped: bool,
    eog: bool,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_commit_rows(
        process: unsafe extern "C" fn(*mut (), &mut RowWindow) -> bool,
        ctx: *mut (),
        draft: *const u32,
        len: usize,
        picks: *const u32,
        n: usize,
        wide: bool,
        result: &mut Commit,
    ) -> bool;
}

#[cfg(feature = "blood")]
pub(super) fn verify<F: FnMut(Operation) -> Observation>(
    drafts: &[u32],
    picks: Option<&[u32]>,
    wide: bool,
    ema: f32,
    mut run: F,
) -> Option<Commit> {
    struct Context<'a, F> {
        run: &'a mut F,
        panic: Option<Box<dyn std::any::Any + Send>>,
    }
    unsafe extern "C" fn process<F: FnMut(Operation) -> Observation>(ptr: *mut (), rows: &mut RowWindow) -> bool {
        // SAFETY: the synchronous call below holds the only access to this
        // context. Never unwind through Blood, including on a stream panic.
        let ctx = unsafe { &mut *ptr.cast::<Context<'_, F>>() };
        let span = rows.start..rows.end;
        let operation = if span.is_empty() {
            Operation::Draw(rows.start)
        } else {
            Operation::Emit(span.clone())
        };
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (ctx.run)(operation))) {
            Ok(Observation::Drawn(token, accepted)) if span.is_empty() => {
                rows.token = token;
                rows.accepted = accepted;
            }
            Ok(Observation::Sent) if !span.is_empty() => {}
            Ok(o @ (Observation::EndOfGeneration(i) | Observation::Stopped(i))) if span.contains(&i) => {
                rows.stopped = true;
                rows.eog = matches!(o, Observation::EndOfGeneration(_));
                rows.end = i + 1;
            }
            Ok(_) => return false,
            Err(e) => {
                ctx.panic = Some(e);
                return false;
            }
        }
        true
    }
    if picks.is_some_and(<[u32]>::is_empty) {
        return None;
    }
    let picks = picks.unwrap_or_default();
    let mut result = Commit { ema, ..Default::default() };
    let mut ctx = Context {
        run: &mut run,
        panic: None,
    };
    // SAFETY: both ID slices stay immutable, the callback has no access to
    // result, and no pointer is retained beyond this call.
    let valid = crate::blood::checked(unsafe {
        raptor_commit_rows(
            process::<F>,
            std::ptr::from_mut(&mut ctx).cast(),
            drafts.as_ptr(),
            drafts.len(),
            picks.as_ptr(),
            picks.len(),
            wide,
            &mut result,
        )
    });
    if let Some(e) = ctx.panic {
        std::panic::resume_unwind(e);
    }
    valid.then_some(result)
}

#[cfg(not(feature = "blood"))]
pub(super) use verify_reference as verify;

#[cfg(any(test, not(feature = "blood")))]
pub(super) fn verify_reference(
    drafts: &[u32],
    picks: Option<&[u32]>,
    wide: bool,
    ema: f32,
    mut run: impl FnMut(Operation) -> Observation,
) -> Option<Commit> {
    if drafts.is_empty() {
        return None;
    }
    let mut c = Commit { ema, ..Default::default() };
    for (i, &draft) in drafts.iter().enumerate() {
        let (chosen, accepted) = if let Some(ids) = picks {
            let id = *ids.get(i)?;
            (id, id == draft)
        } else if let Observation::Drawn(id, keep) = run(Operation::Draw(i)) {
            (id, keep)
        } else {
            return None;
        };
        if !accepted {
            c.rollback = true;
            c.forced = true;
            c.next = chosen;
            if i > 0 && !wide {
                c.ema *= 0.9;
            }
            return Some(c);
        }
        if i > 0 && !wide {
            c.ema = 0.9 * c.ema + 0.1;
        }
        c.accepted += 1;
        match run(Operation::Emit(i..i + 1)) {
            Observation::Sent => c.kept += 1,
            Observation::Stopped(at) if at == i => {
                c.kept += 1;
                c.stopped = true;
                c.rollback = c.kept < drafts.len();
                return Some(c);
            }
            Observation::EndOfGeneration(at) if at == i => {
                c.stopped = true;
                c.rollback = true;
                return Some(c);
            }
            _ => return None,
        }
    }
    if let Some(ids) = picks {
        c.forced = true;
        c.next = *ids.get(drafts.len())?;
    }
    Some(c)
}

#[cfg(all(test, feature = "blood"))]
mod commit_tests {
    use super::*;

    #[test]
    fn batched_and_sampled_commits_match_reference() {
        for n in [1, 2, 3, 7, 15, 63] {
            let drafts: Vec<u32> = (0..n as u32).collect();
            for mismatch in 0..=n {
                let mut picks = drafts[..mismatch].to_vec();
                picks.push(999);
                for direct in [false, true] {
                    for wide in [false, true] {
                        for eog in [false, true] {
                            for stop in [0, n / 2, n - 1, n] {
                                let run = |blood: bool| {
                                    let mut emitted = Vec::new();
                                    let mut draws = Vec::new();
                                    let mut stream = |op| match op {
                                        Operation::Draw(i) => {
                                            assert_eq!(i, emitted.len());
                                            draws.push(i);
                                            Observation::Drawn(picks[i], i != mismatch)
                                        }
                                        Operation::Emit(range) => {
                                            for i in range {
                                                if i == stop && eog {
                                                    return Observation::EndOfGeneration(i);
                                                }
                                                emitted.push(i);
                                                if i == stop {
                                                    return Observation::Stopped(i);
                                                }
                                            }
                                            Observation::Sent
                                        }
                                    };
                                    let ids = direct.then_some(picks.as_slice());
                                    let result = if blood {
                                        verify(&drafts, ids, wide, 0.6, &mut stream)
                                    } else {
                                        verify_reference(&drafts, ids, wide, 0.6, &mut stream)
                                    };
                                    (result.unwrap(), emitted, draws)
                                };
                                assert_eq!(run(true), run(false), "{n} {mismatch} {direct} {wide} {eog} {stop}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn malformed_verification_does_not_emit_and_panics_are_rethrown() {
        for ids in [&[][..], &[1][..], &[1, 2][..]] {
            assert!(verify(&[1, 2], Some(ids), false, 0.6, |_| panic!("malformed")).is_none());
        }
        let unwound = std::panic::catch_unwind(|| verify(&[1], None, false, 0.6, |_| panic!("sentinel")));
        assert_eq!(unwound.unwrap_err().downcast_ref::<&str>(), Some(&"sentinel"));
        // A rejection-sampled residual can equal the proposal. Honor the
        // sampler's acceptance flag and leave the rejected row uncommitted.
        let retry = verify(&[1], None, false, 0.6, |_| Observation::Drawn(1, false)).unwrap();
        assert!(retry.rollback && retry.forced && retry.next == 1 && retry.kept == 0);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Prefill {
    pub cached: usize,
    pub length: usize,
    pub linear: usize,
    pub edit: usize,
    pub native_chunk: usize,
    pub interruptible: bool,
    pub mtp: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Segment {
    pub start: usize,
    pub end: usize,
    pub tail: usize,
    pub last: bool,
    pub collect: bool,
    pub recurrent: bool,
    pub linear: bool,
    pub edit: bool,
}

#[cfg(feature = "blood")]
pub(super) fn prefill(
    request: Prefill,
    snapshots: &[usize],
    mut submit: impl FnMut(&mut Segment) -> Result<bool, EngineError>,
) -> Result<(), EngineError> {
    unsafe extern "C" {
        fn raptor_prefill(
            submit: unsafe extern "C" fn(*mut (), &mut Segment) -> bool,
            ctx: *mut (),
            request: &Prefill,
            snapshots: *const usize,
            count: usize,
        ) -> bool;
    }
    // SAFETY: snapshots and request are immutable until the final synchronous
    // submission. The executor never sees the scheduler's internal cursor.
    execute(&mut submit, |step, ctx| unsafe {
        raptor_prefill(step, ctx, &request, snapshots.as_ptr(), snapshots.len())
    })
}

#[cfg(not(feature = "blood"))]
pub(super) use prefill_reference as prefill;

#[cfg(any(not(feature = "blood"), test))]
pub(super) fn prefill_reference(
    request: Prefill,
    snapshots: &[usize],
    mut submit: impl FnMut(&mut Segment) -> Result<bool, EngineError>,
) -> Result<(), EngineError> {
    let mut bounds = snapshots.to_vec();
    bounds.extend([request.edit, request.linear].into_iter().filter(|&point| point != 0));
    bounds.sort_unstable();
    bounds.dedup();
    bounds.push(request.length);
    let tail = request.length.saturating_sub(256).max(request.cached);
    let mut start = request.cached;
    let chunk = if request.interruptible {
        request.length
    } else {
        request.native_chunk.clamp(1, 64)
    };
    for bound in bounds {
        while start < bound {
            let end = start + chunk.min(bound - start);
            let mut segment = Segment {
                start,
                end,
                tail,
                last: end == request.length,
                collect: request.mtp && request.length - request.cached >= 2 && end > tail,
                recurrent: snapshots.contains(&end),
                linear: request.linear == end,
                edit: request.edit == end,
            };
            if !submit(&mut segment)? {
                return Ok(());
            }
            start = end;
        }
    }
    Ok(())
}

#[cfg(all(feature = "blood", test))]
mod schedule_tests {
    use super::*;

    #[test]
    fn prefill_matches_reference_across_cache_checkpoints_and_kernel_limits() {
        for native_chunk in [0, 1, 16, 63, 64, 4096] {
            for interruptible in [false, true] {
                for mtp in [false, true] {
                    for length in [2, 3, 256, 257, 258, 513, 2048] {
                        let snapshots: Vec<_> = [17, 33, 127, 129, 257, 512].into_iter().filter(|&n| n < length).collect();
                        let request = Prefill {
                            cached: 1,
                            length,
                            native_chunk,
                            interruptible,
                            mtp,
                            linear: if length > 129 { 129 } else { 0 },
                            edit: if length > 129 { 64 } else { 0 },
                        };
                        let mut expected = vec![];
                        let mut actual = vec![];
                        prefill_reference(request, &snapshots, |s| {
                            expected.push(*s);
                            Ok(true)
                        })
                        .unwrap();
                        prefill(request, &snapshots, |s| {
                            actual.push(*s);
                            Ok(true)
                        })
                        .unwrap();
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn prefill_error_stops_immediately_and_allows_retry() {
        let request = Prefill {
            cached: 1,
            length: 1000,
            native_chunk: 128,
            interruptible: false,
            mtp: true,
            linear: 129,
            edit: 64,
        };
        assert!(prefill(request, &[33, 32], |_| panic!("invalid bounds")).is_err());
        let mut seen = vec![];
        let result = prefill(request, &[33], |s| {
            seen.push(s.end);
            if seen.len() == 2 {
                return Err(EngineError::Backend("cancelled".into()));
            }
            Ok(true)
        });
        assert!(matches!(result,Err(EngineError::Backend(reason)) if reason=="cancelled"));
        assert_eq!(seen, [33, 64]);
        prefill(request, &[33], |s| {
            seen.push(s.end);
            Ok(true)
        })
        .unwrap();
        assert_eq!(seen[2], 33);
        assert_eq!(seen.last(), Some(&1000));
    }

    #[test]
    fn source_plans_preserve_cooldown_and_native_preference() {
        for flags in 0..512 {
            for room in [0, 1, 2, 7, 63, 127] {
                let init = || Round {
                    generated: room,
                    room,
                    lookup_width: 3,
                    lookup_cool: 1,
                    block_retry: 5,
                    drive_wait: 2,
                    ..Default::default()
                };
                let (mut actual, mut expected) = (init(), init());
                for native_hits in [0, 2, 3, 4, 7] {
                    let inputs = DraftInputs {
                        depth: room.min(3),
                        cap: 15,
                        block: 80,
                        drive: 5,
                        native_hits,
                        native_trials: 4,
                        enabled: flags & 1 != 0,
                        mtp: flags & 2 != 0,
                        hidden: flags & 4 != 0,
                        lookup: flags & 8 != 0,
                        draft: flags & 16 != 0,
                        active: flags & 32 != 0,
                        constrained: flags & 64 != 0,
                        limited: flags & 128 != 0,
                        route: flags & 256 != 0,
                    };
                    assert_eq!(actual.plan(inputs), expected.plan_reference(inputs));
                    assert_eq!((actual.pair, actual.lookup_cool), (expected.pair, expected.lookup_cool));
                }
            }
        }
    }

    #[test]
    fn proposal_fallback_and_cancel_order() {
        for stop in [ANCHOR, PROPOSE, PAIR, PLAIN] {
            let mut seen = vec![];
            drive(0, 1, 10, 100, 3, |r| {
                seen.push(r.phase);
                if r.phase == stop {
                    return Ok(false);
                }
                match r.phase {
                    ANCHOR => {
                        r.generated += 1;
                        r.context += 1;
                    }
                    PROPOSE => {
                        r.pair = true;
                        r.fallback = true;
                    }
                    PAIR => r.fallback = true,
                    _ => panic!("unexpected action"),
                }
                Ok(true)
            })
            .unwrap();
            let mut expected = vec![ANCHOR, PROPOSE, PAIR, PLAIN];
            expected.truncate(expected.iter().position(|&x| x == stop).unwrap() + 1);
            assert_eq!(seen, expected);
        }
    }
}
