//! Safe entry points for the in-process Blood decode library.
//!
//! ABI declarations mirror the generated OUT_DIR/raptor.h. All buffers are
//! borrowed synchronously. Each writable argument has a unique owner for the
//! duration of the call. Blood retains no addresses. The generation driver may call a synchronous Rust executor step.
use crate::lookup::LookupGate;
pub(crate) mod pager;

unsafe extern "C" {
    fn raptor_lookup(tokens: *const u32, len: usize, matched: &mut usize) -> usize;
    fn raptor_block(source: *const u32, len: usize, suffix: *const u32, n: usize) -> usize;
    fn raptor_lookup_turn(g: &mut LookupGate);
    fn raptor_lookup_worth(g: &LookupGate, length: usize) -> bool;
    fn raptor_lookup_step(g: &mut LookupGate, secs: f64, tokens: usize);
    fn raptor_argmax(logits: *const f32, len: usize) -> u32;
    #[cfg(feature = "vulkan")]
    fn raptor_propose(scores: *mut f32, len: usize, temp: f32, cutoff: f32, first: bool, likely: &mut f32, rng: &mut u64) -> usize;
}

pub(crate) use raptor_blood::{check_trap, checked};

pub(crate) fn lookup_draft(tokens: &[u32], k: usize) -> (Vec<u32>, usize) {
    if k == 0 {
        return (Vec::new(), 0);
    }
    let mut matched = 0;
    let end = checked(unsafe { raptor_lookup(tokens.as_ptr(), tokens.len(), &mut matched) });
    let tail = &tokens[end..];
    (tail[..tail.len().min(k)].to_vec(), matched)
}

pub(crate) fn block_from_source<'a>(source: &'a [u32], suffix: &[u32], rows: usize) -> Option<&'a [u32]> {
    let end = checked(unsafe { raptor_block(source.as_ptr(), source.len(), suffix.as_ptr(), suffix.len()) });
    let tail = &source[end..];
    (tail.len() >= 63).then(|| &tail[..tail.len().min(rows - 1)])
}

impl LookupGate {
    pub fn new_turn(&mut self) {
        unsafe { raptor_lookup_turn(self) };
        check_trap();
    }
    pub fn worth(&self, len: usize) -> bool {
        checked(unsafe { raptor_lookup_worth(self, len) })
    }
    pub fn plain_step(&mut self, secs: f64) {
        unsafe { raptor_lookup_step(self, secs, 0) };
        check_trap();
    }
    pub fn drafted_step(&mut self, secs: f64, tokens: usize) {
        unsafe { raptor_lookup_step(self, secs, tokens) };
        check_trap();
    }
}

pub(super) fn argmax(logits: &[f32]) -> u32 {
    checked(unsafe { raptor_argmax(logits.as_ptr(), logits.len()) })
}

#[cfg(feature = "vulkan")]
pub(super) mod dflash;

#[cfg(feature = "vulkan")]
pub(super) fn propose(scores: &mut [f32], temp: f32, cutoff: f32, first: bool, likely: &mut f32, state: &mut u64) -> usize {
    checked(unsafe { raptor_propose(scores.as_mut_ptr(), scores.len(), temp, cutoff, first, likely, state) })
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Edge {
    from: u32,
    next: u32,
    count: u32,
}

unsafe extern "C" {
    fn raptor_mask(row: *mut f32, len: usize, bits: *const u64, words: usize);
    fn raptor_prefix(drafts: *const u32, len: usize, targets: *const u32, rows: usize) -> usize;
    fn raptor_successor(table: *mut Edge, slots: usize, indexed: &mut usize, history: *const u32, len: usize) -> usize;
    fn raptor_suffix(
        ids: *const u32,
        len: usize,
        heads: *mut usize,
        buckets: usize,
        prev: *mut usize,
        window: usize,
        indexed: &mut usize,
        output: *mut u32,
        cap: usize,
        matched: &mut usize,
    ) -> usize;
}

pub(super) fn mask(row: &mut [f32], bits: &[u64]) {
    unsafe { raptor_mask(row.as_mut_ptr(), row.len(), bits.as_ptr(), bits.len()) };
    check_trap();
}

pub(crate) fn prefix(drafts: &[u32], targets: &[u32]) -> usize {
    checked(unsafe { raptor_prefix(drafts.as_ptr(), drafts.len(), targets.as_ptr(), targets.len()) })
}

pub(super) fn successor(table: &mut [Edge], indexed: &mut usize, history: &[u32]) -> Option<u32> {
    let id = checked(unsafe { raptor_successor(table.as_mut_ptr(), table.len(), indexed, history.as_ptr(), history.len()) });
    id.try_into().ok()
}

pub(super) fn suffix(ids: &[u32], cap: usize, heads: &mut [usize], prev: &mut [usize], indexed: &mut usize) -> (Vec<u32>, usize) {
    let mut result = [0; 8];
    let mut matched = 0;
    let len = checked(unsafe {
        raptor_suffix(
            ids.as_ptr(),
            ids.len(),
            heads.as_mut_ptr(),
            heads.len(),
            prev.as_mut_ptr(),
            prev.len(),
            indexed,
            result.as_mut_ptr(),
            cap.min(result.len()),
            &mut matched,
        )
    });
    (result[..len].to_vec(), matched)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{splitmix64, Sampler, SamplerParams};

    #[test]
    fn sampler_streams_stay_independent_across_worker_threads() {
        let workers: Vec<_> = (1..=8)
            .map(|seed| {
                std::thread::spawn(move || {
                    let mut reference = seed;
                    let mut sampler = Sampler::new(SamplerParams {
                        seed,
                        top_k: 3,
                        top_p: 1.0,
                        temperature: 1.,
                        ..Default::default()
                    });
                    for _ in 0..128 {
                        let draw = (splitmix64(&mut reference) >> 40) as f32 / 16777216.;
                        let expected = if draw <= 1. / 3. {
                            0
                        } else if draw <= 2. / 3. {
                            1
                        } else {
                            2
                        };
                        assert_eq!(sampler.sample(&mut [0., 0., 0.]), expected);
                        assert_eq!(sampler.state(), reference);
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn selector_accumulates_confidence_from_first_row_without_pruning_it() {
        let mut state = 42;
        let mut likely = 1.;
        assert_eq!(propose(&mut [0., 0.], 0., 0.6, true, &mut likely, &mut state), 0);
        assert_eq!(likely, 0.5);
        assert_eq!(propose(&mut [0., 0.], 0.6, 0.3, false, &mut likely, &mut state), 2);
        assert_eq!(state, 42);
    }

    #[test]
    fn rejection_draws_only_from_retained_residual_mass() {
        let mut sampler = Sampler::new(SamplerParams {
            seed: 42,
            temperature: 1.,
            top_k: 1,
            ..Default::default()
        });
        let mut reference = 42;
        assert_eq!(sampler.verify_draft(&mut [0., 1.], 0, &[(0, 1.)]), (1, false));
        splitmix64(&mut reference);
        splitmix64(&mut reference);
        assert_eq!(sampler.state(), reference);
        assert_eq!(sampler.verify_draft(&mut [0., 1.], 1, &[(1, 1.)]), (1, true));
        splitmix64(&mut reference);
        assert_eq!(sampler.state(), reference);
    }
}
