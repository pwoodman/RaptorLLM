use super::{DepthGate, DraftLength, Mean};

// The Blood package uses fixed-width 64-bit counts on supported hosts.
#[derive(Debug, Default)]
#[repr(C)]
pub(crate) struct DraftGate {
    plain_time: f64,
    plain_tokens: f64,
    draft_time: f64,
    draft_tokens: f64,
    steps: usize,
    remaining: usize,
    pause: usize,
    vendor: bool,
}

#[repr(C)]
struct Mode {
    realized: bool,
    native: bool,
}

#[derive(Default)]
#[repr(C)]
struct VerifyCost {
    rounds: usize,
    time: f64,
    tokens: f64,
}

#[derive(Default)]
#[repr(C)]
pub(crate) struct VendorWidths {
    full: VerifyCost,
    short: VerifyCost,
    prefer_short: bool,
}

unsafe extern "C" {
    fn raptor_vendor_turn(gate: &mut DraftGate);
    fn raptor_vendor_depth(widths: &VendorWidths, cap: usize) -> usize;
    fn raptor_vendor_observe(widths: &mut VendorWidths, gate: &mut DraftGate, depth: usize, secs: f64, tokens: usize);
    fn raptor_turn(gate: &mut DraftGate);
    fn raptor_step(gate: &mut DraftGate, drafted: bool, secs: f64, tokens: usize);
    fn raptor_length(accepted: &mut f32, at: usize, n: usize, pos: usize, cap: usize) -> usize;
    fn raptor_safe_depth(cap: usize, slots: usize, used: usize) -> usize;
    fn raptor_chain_depth(cap: usize, accept: f32, threshold: f32, step: usize) -> usize;
    fn raptor_observe(
        cost: *mut Mean,
        costs: usize,
        positions: *mut Mean,
        len: usize,
        realized: bool,
        depth: usize,
        accepted: usize,
        secs: f64,
    );
    fn raptor_choose(
        cost: *const Mean,
        costs: usize,
        positions: *const Mean,
        len: usize,
        mode: &Mode,
        cap: usize,
        fallback: usize,
        steps: usize,
        selected: &mut usize,
    ) -> usize;
    #[cfg(test)]
    fn raptor_rate(cost: *const Mean, costs: usize, positions: *const Mean, len: usize, realized: bool, k: usize) -> f64;
}

use crate::blood::{check_trap, checked};

impl VendorWidths {
    pub fn depth(&self, cap: usize) -> usize {
        checked(unsafe { raptor_vendor_depth(self, cap) })
    }

    pub fn observe(&mut self, gate: &mut DraftGate, depth: usize, secs: f64, tokens: usize) {
        unsafe { raptor_vendor_observe(self, gate, depth, secs, tokens) };
        check_trap();
    }
}

impl DraftGate {
    pub fn draft_now(&self) -> bool {
        self.remaining == 0
    }
    pub fn new_turn(&mut self) {
        unsafe { raptor_turn(self) };
        check_trap();
    }
    pub fn vendor_turn(&mut self) {
        unsafe { raptor_vendor_turn(self) };
        check_trap();
    }
    pub fn plain_step(&mut self, secs: f64, tokens: usize) {
        unsafe { raptor_step(self, false, secs, tokens) };
        check_trap();
    }
    pub fn drafted_step(&mut self, secs: f64, tokens: usize) {
        unsafe { raptor_step(self, true, secs, tokens) };
        check_trap();
    }
}

impl DraftLength {
    pub fn next(&mut self, pos: usize, cap: usize) -> usize {
        let (at, n) = self.last.unwrap_or((pos, 0));
        let width = checked(unsafe { raptor_length(&mut self.accepted, at, n, pos, cap) });
        self.last = Some((pos, width));
        width
    }
}

pub(crate) fn safe_depth(cap: usize, window: Option<(usize, usize)>) -> usize {
    window.map_or(cap, |(slots, used)| checked(unsafe { raptor_safe_depth(cap, slots, used) }))
}

pub(crate) fn chain_depth(cap: usize, accept: f32, threshold: f32, step: usize) -> usize {
    checked(unsafe { raptor_chain_depth(cap, accept, threshold, step) })
}

impl DepthGate {
    pub(crate) fn observe(&mut self, depth: usize, accepted: usize, secs: f64) {
        unsafe {
            raptor_observe(
                self.cost.as_mut_ptr(),
                self.cost.len(),
                self.position.as_mut_ptr(),
                self.position.len(),
                self.realized,
                depth,
                accepted,
                secs,
            )
        };
        check_trap();
    }

    #[cfg(test)]
    pub(super) fn rate(&self, k: usize) -> Option<f64> {
        let rate = checked(unsafe {
            raptor_rate(
                self.cost.as_ptr(),
                self.cost.len(),
                self.position.as_ptr(),
                self.position.len(),
                self.realized,
                k,
            )
        });
        (rate > 0.).then_some(rate)
    }

    pub(super) fn choose_width(&mut self, cap: usize, fallback: usize, native: bool) -> usize {
        checked(unsafe {
            raptor_choose(
                self.cost.as_ptr(),
                self.cost.len(),
                self.position.as_ptr(),
                self.position.len(),
                &Mode {
                    realized: self.realized,
                    native,
                },
                cap,
                fallback,
                self.steps,
                &mut self.selected,
            )
        })
    }
}
