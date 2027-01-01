//! Plans borrow metadata alone. Device state and token storage stay with the slots.
use super::{ActiveSlot, PAGE_TOKENS};

#[derive(Clone, Copy, Default, Debug, PartialEq)]
#[repr(C)]
pub(super) struct SlotPlan {
    at: usize,
    generated: usize,
    limit: usize,
    epoch: u64,
    pub needed: usize,
    pub done: bool,
    pub invalid: bool,
    pub sample: bool,
    pub forward: bool,
}

#[derive(Default, Debug, PartialEq)]
#[repr(C)]
pub(super) struct Segment {
    pub index: usize,
    pub end: usize,
    pub hidden: usize,
    pub snapshot: bool,
    pub last: bool,
}

#[derive(Default, Debug, PartialEq)]
#[repr(C)]
pub(super) struct SlotDraft {
    pub step: usize,
    pub depth: usize,
    pub room: usize,
    pub tune: bool,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_plan_slots(rows: *mut SlotPlan, len: usize, capacity: usize, epoch: u64, page: usize) -> usize;
    fn raptor_next_segment(bounds: *const usize, n: usize, at: usize, length: usize, budget: usize, mtp: bool, out: &mut Segment);
    fn raptor_slot_draft(
        limit: usize,
        generated: usize,
        capacity: usize,
        length: usize,
        width: usize,
        ema: f32,
        gate: bool,
        out: &mut SlotDraft,
    );
}

pub(super) fn plan(slots: &[ActiveSlot], rows: &mut [SlotPlan], capacity: usize, epoch: u64) -> usize {
    for (slot, row) in slots.iter().zip(rows.iter_mut()) {
        *row = SlotPlan {
            at: slot.tokens.len(),
            generated: slot.gen_tokens.len(),
            limit: slot.max_tokens,
            epoch: slot.pager_epoch,
            done: slot.done,
            ..Default::default()
        };
    }
    schedule(rows, capacity, epoch)
}

fn schedule(rows: &mut [SlotPlan], capacity: usize, epoch: u64) -> usize {
    #[cfg(feature = "blood")]
    {
        crate::blood::checked(unsafe { raptor_plan_slots(rows.as_mut_ptr(), rows.len(), capacity, epoch, PAGE_TOKENS) })
    }
    #[cfg(not(feature = "blood"))]
    reference(rows, capacity, epoch)
}

#[cfg(any(test, not(feature = "blood")))]
fn reference(rows: &mut [SlotPlan], capacity: usize, epoch: u64) -> usize {
    let mut live = 0;
    for r in rows.iter_mut().filter(|r| !r.done) {
        live += 1;
        r.invalid = r.epoch != epoch;
        r.sample = r.generated < r.limit && r.at < capacity;
        r.forward = r.sample && r.generated + 1 < r.limit && r.at + 1 < capacity;
        if r.forward {
            r.needed = r.at / PAGE_TOKENS + 1;
        }
    }
    live
}

pub(super) fn segment(bounds: &[usize], index: usize, at: usize, length: usize, budget: usize, mtp: bool) -> Segment {
    let mut p = Segment {
        index,
        ..Default::default()
    };
    #[cfg(feature = "blood")]
    {
        unsafe { raptor_next_segment(bounds.as_ptr(), bounds.len(), at, length, budget, mtp, &mut p) };
        crate::blood::check_trap();
    }
    #[cfg(not(feature = "blood"))]
    {
        while bounds.get(p.index).is_some_and(|&b| b <= at) {
            p.index += 1;
        }
        p.end = at.saturating_add(budget.max(1)).min(bounds.get(p.index).copied().unwrap_or(length));
        p.last = p.end == length;
        p.snapshot = !p.last && bounds.get(p.index) == Some(&p.end);
        if mtp {
            p.hidden = p.end.saturating_sub(at.max(length.saturating_sub(256)));
        }
    }
    p
}

pub(super) fn draft(
    step: usize,
    limit: usize,
    generated: usize,
    capacity: usize,
    length: usize,
    width: usize,
    ema: f32,
    gate: bool,
) -> SlotDraft {
    let mut p = SlotDraft {
        step,
        ..Default::default()
    };
    #[cfg(feature = "blood")]
    {
        unsafe { raptor_slot_draft(limit, generated, capacity, length, width, ema, gate, &mut p) };
        crate::blood::check_trap();
    }
    #[cfg(not(feature = "blood"))]
    {
        p.step += 1;
        p.room = limit.saturating_sub(generated + 1).min(capacity.saturating_sub(length + 1));
        p.tune = gate && p.room >= 3 && limit >= 16;
        if gate || step.is_multiple_of(16) || ema >= 0.55 {
            p.depth = p.room.min(if ema >= 0.80 { width.min(3) } else { 1 });
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_rows_match_reference() {
        for ctx in [0, 1, 16, 17, 33, 999] {
            let mut rows: Vec<_> = (0..99)
                .map(|at| SlotPlan {
                    at,
                    generated: at / 3,
                    limit: 25,
                    epoch: (at % 2) as u64,
                    done: at % 7 == 3,
                    ..Default::default()
                })
                .collect();
            let mut expected = rows.clone();
            assert_eq!(schedule(&mut rows, ctx, 1), reference(&mut expected, ctx, 1));
            assert_eq!(rows, expected);
        }
    }
    #[test]
    fn chunk_bounds_and_draft_probes() {
        for at in 0..513 {
            for budget in [0, 1, 64, usize::MAX] {
                let p = segment(&[12, 300, 513], 0, at, 513, budget, true);
                let next = if at < 12 {
                    12
                } else if at < 300 {
                    300
                } else {
                    513
                };
                assert_eq!(p.end, at.saturating_add(budget.max(1)).min(next));
                assert_eq!(p.hidden, p.end.saturating_sub(257.max(at)));
                assert_eq!(p.snapshot, p.end == next && next < 513);
            }
            for ema in [0.0, 0.54, 0.55, 0.79, 0.8, 1.0] {
                for gate in [true, false] {
                    let p = draft(at, 80, 11, 513, at, 4, ema, gate);
                    let room = 68.min(513usize.saturating_sub(at + 1));
                    let want = if !gate && at % 16 != 0 && ema < 0.55 {
                        0
                    } else if ema >= 0.8 {
                        3
                    } else {
                        1
                    };
                    assert_eq!((p.step, p.depth, p.tune), (at + 1, want.min(room), gate && room >= 3));
                }
            }
        }
    }
}

#[repr(C)]
#[derive(Default)]
pub(super) struct Action {
    pub index: usize,
    pub needed: usize,
    pub op: u32,
    pub ready: bool,
}

pub(super) const DRAIN: u32 = 0;
pub(super) const INVALID: u32 = 1;
pub(super) const SAMPLE: u32 = 2;
pub(super) const RESERVE: u32 = 3;
pub(super) const EXHAUSTED: u32 = 4;
pub(super) const SHORTEN: u32 = 5;

pub(super) fn execute(
    rows: &[SlotPlan],
    live: usize,
    mut act: impl FnMut(&mut Action) -> Result<bool, super::EngineError>,
) -> Result<(), super::EngineError> {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_execute_slots(
                fp: unsafe extern "C" fn(*mut (), &mut Action) -> bool,
                ctx: *mut (),
                rows: *const SlotPlan,
                len: usize,
                live: usize,
            ) -> bool;
        }
        super::round::execute(&mut act, |fp, ctx| unsafe {
            raptor_execute_slots(fp, ctx, rows.as_ptr(), rows.len(), live)
        })
    }
    #[cfg(not(feature = "blood"))]
    {
        for (index, row) in rows.iter().enumerate() {
            if row.done {
                continue;
            }
            let mut call = |op| {
                let mut action = Action {
                    index,
                    needed: row.needed,
                    op,
                    ready: false,
                };
                act(&mut action)?;
                Ok::<_, super::EngineError>(action.ready)
            };
            if row.invalid {
                call(INVALID)?;
                break;
            }
            if !row.sample {
                call(DRAIN)?;
                continue;
            }
            if !call(SAMPLE)? {
                continue;
            }
            if !row.forward {
                call(DRAIN)?;
            } else if !call(RESERVE)? {
                call(if live < 2 { EXHAUSTED } else { SHORTEN })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn batch_dispatch_keeps_emission_order_and_handles_pressure() {
    let active = SlotPlan {
        sample: true,
        forward: true,
        needed: 7,
        ..Default::default()
    };
    let rows = [
        SlotPlan { done: true, ..active },
        active,
        active,
        SlotPlan { sample: false, ..active },
        SlotPlan { invalid: true, ..active },
    ];
    let mut trace = Vec::new();
    let last = SlotPlan { forward: false, ..active };
    execute(&[last], 1, |a| {
        trace.push((a.index, a.op));
        a.ready = true;
        Ok(true)
    })
    .unwrap();
    assert_eq!(trace, [(0, SAMPLE), (0, DRAIN)]);
    trace.clear();
    execute(&rows, 4, |a| {
        trace.push((a.index, a.op));
        if a.op == INVALID {
            return Err(super::EngineError::KvExhausted);
        }
        a.ready = a.index == 2 && a.op == SAMPLE;
        Ok(true)
    })
    .unwrap_err();
    assert_eq!(
        trace,
        [(1, SAMPLE), (2, SAMPLE), (2, RESERVE), (2, SHORTEN), (3, DRAIN), (4, INVALID)]
    );
    trace.clear();
    execute(&[active], 1, |a| {
        trace.push((a.index, a.op));
        a.ready = a.op == SAMPLE;
        if a.op == EXHAUSTED {
            return Err(super::EngineError::KvExhausted);
        }
        Ok(true)
    })
    .unwrap_err();
    assert_eq!(trace, [(0, SAMPLE), (0, RESERVE), (0, EXHAUSTED)]);
}
