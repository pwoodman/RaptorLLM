//! Request-local storage for the Blood sampler. No Rust tuple crosses the ABI.
use super::Sampler;

#[repr(C)]
struct Sampling {
    k: usize,
    temp: f32,
    top_p: f32,
    min_p: f32,
    repeat: f32,
    presence: f32,
    frequency: f32,
}

#[repr(C)]
pub(super) struct Proposal {
    id: u32,
    mass: f32,
}

unsafe extern "C" {
    fn raptor_decode_rows_v2(
        data: *mut f32,
        len: usize,
        width: usize,
        params: &Sampling,
        history: *const u32,
        history_len: usize,
        recent: *mut u32,
        count: usize,
        ids: *mut u32,
        capacity: usize,
        scores: *mut f32,
        score_count: usize,
        q: *const Proposal,
        q_len: usize,
        proposed: u32,
        draft: *const u32,
        n: usize,
        output: *mut u32,
        rows: usize,
        state: &mut u64,
        accepted: &mut bool,
    ) -> usize;
}

impl Sampler {
    fn decode_rows(&mut self, logits: &mut [f32], width: usize, draft: &[u32], proposed: u32, output: &mut [u32]) -> (usize, bool) {
        let p = &self.p;
        let params = Sampling {
            k: p.top_k,
            temp: p.temperature,
            top_p: p.top_p,
            min_p: p.min_p,
            repeat: p.repeat_penalty,
            presence: p.presence_penalty,
            frequency: p.frequency_penalty,
        };
        let n = if !p.temperature.is_finite() || p.temperature <= 0. {
            0
        } else if (1..=1024).contains(&p.top_k) {
            p.top_k.min(width)
        } else {
            width
        };
        self.ids.resize(n, 0);
        self.w_buf.resize(n, 0.);
        let limit = if p.repeat_penalty != 1. || p.frequency_penalty != 0. || p.presence_penalty != 0. {
            p.repeat_last_n
        } else {
            0
        };
        let history = &self.recent[self.recent.len().saturating_sub(limit)..];
        self.penalty_buf.resize(limit.min(history.len() + draft.len()), 0);
        let mut accepted = false;
        // SAFETY: all arrays belong to separate live buffers and are lent only for this call.
        let count = crate::blood::checked(unsafe {
            raptor_decode_rows_v2(
                logits.as_mut_ptr(),
                logits.len(),
                width,
                &params,
                history.as_ptr(),
                history.len(),
                self.penalty_buf.as_mut_ptr(),
                self.penalty_buf.len(),
                self.ids.as_mut_ptr(),
                n,
                self.w_buf.as_mut_ptr(),
                n,
                self.draft_buf.as_ptr(),
                self.draft_buf.len(),
                proposed,
                draft.as_ptr(),
                draft.len(),
                output.as_mut_ptr(),
                output.len(),
                &mut self.state,
                &mut accepted,
            )
        });
        assert!((1..=output.len()).contains(&count), "invalid Blood sampling dimensions");
        (count, accepted)
    }

    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        self.draft_buf.clear();
        let mut output = [0];
        self.decode_rows(logits, logits.len(), &[], 0, &mut output);
        output[0]
    }

    pub fn verify_draft(&mut self, logits: &mut [f32], draft_tok: u32, draft_dist: &[(u32, f32)]) -> (u32, bool) {
        if logits.is_empty() {
            return (0, draft_tok == 0);
        }
        self.draft_buf.clear();
        self.draft_buf.extend(draft_dist.iter().map(|&(id, mass)| Proposal { id, mass }));
        let mut output = [0];
        let (_, accepted) = self.decode_rows(logits, logits.len(), &[], draft_tok, &mut output);
        (output[0], accepted)
    }

    #[cfg(all(test, feature = "vulkan"))]
    pub(crate) fn verify_rows(&mut self, logits: &mut [f32], width: usize, draft: &[u32]) -> Vec<u32> {
        self.draft_buf.clear();
        let mut out = vec![0; draft.len() + 1];
        let (n, _) = self.decode_rows(logits, width, draft, 0, &mut out);
        out.truncate(n);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SamplerParams;

    #[test]
    fn blood_matches_portable_sampling_and_rng() {
        let logits: Vec<f32> = (0..2053).map(|i| ((i * 109) % 2053) as f32 / 290.).collect();
        for (k, top_p, min_p) in [
            (1, 1., 0.),
            (40, 0.95, 0.),
            (65, 0.85, 0.),
            (1024, 1., 0.),
            (1025, 0.8, 0.),
            (0, 0.96, 0.),
            (0, 1., 0.15),
            (0, 1., 0.),
        ] {
            let params = SamplerParams {
                seed: 42,
                top_k: k,
                top_p,
                min_p,
                repeat_penalty: 1.02,
                frequency_penalty: 0.2,
                ..Default::default()
            };
            let mut a = Sampler::new(params.clone());
            let mut b = Sampler::new(params);
            for round in 0..32 {
                let x = a.sample(&mut logits.clone());
                let y = b.sample_reference(&mut logits.clone());
                assert_eq!((x, a.state()), (y, b.state()), "round {round} k={k} p={top_p} min={min_p}");
                a.accept(x);
                b.accept(y);
                let q = [(x, 0.5), (17, 0.5)];
                assert_eq!(
                    a.verify_draft(&mut logits.clone(), x, &q),
                    b.verify_reference(&mut logits.clone(), x, &q)
                );
                assert_eq!(a.state(), b.state());
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn penalty_windows_match_serial_draws_without_committing_drafts() {
        for window in [0, 1, 3, 64] {
            for temperature in [0., 0.6] {
                for mismatch in 0..=5 {
                    let p = SamplerParams {
                        seed: 12,
                        top_k: 3,
                        temperature,
                        repeat_last_n: window,
                        repeat_penalty: 1.4,
                        presence_penalty: 0.2,
                        frequency_penalty: 0.5,
                        ..Default::default()
                    };
                    let mut serial = Sampler::new(p.clone());
                    let mut packed = Sampler::new(p);
                    for id in [0, 1, 0, 0] {
                        serial.accept(id);
                        packed.accept(id);
                    }
                    let history = packed.recent.clone();
                    let row = [1.2, 1., 0.9, -0.2];
                    let mut logits = row.repeat(6);
                    let mut expected = vec![];
                    let mut drafts = [0; 5];
                    for i in 0..6 {
                        let mut input = row;
                        let id = serial.sample_reference(&mut input);
                        expected.push(id);
                        if i == 5 {
                            break;
                        }
                        if i == mismatch {
                            drafts[i] = (id + 1) % 4;
                            break;
                        }
                        drafts[i] = id;
                        serial.accept(id);
                    }
                    assert_eq!(packed.verify_rows(&mut logits, 4, &drafts), expected);
                    assert_eq!(packed.state(), serial.state());
                    assert_eq!(packed.recent, history);
                    assert_eq!(&logits[4 * expected.len()..], row.repeat(6 - expected.len()));
                }
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn verifier_stops_at_mismatch_and_draws_bonus_only_after_full_match() {
        for draft in [[0, 1], [0, 0], [1, 0]] {
            let mut sampler = Sampler::new(SamplerParams {
                seed: 123,
                top_k: 1,
                ..Default::default()
            });
            let mut reference = Sampler::new(sampler.params().clone());
            let mut rows = [1., 0., 0., 1., 1., 0.];
            let mut expected = vec![];
            for (i, row) in rows.chunks_exact_mut(2).enumerate() {
                let tok = reference.sample_reference(row);
                expected.push(tok);
                if draft.get(i) != Some(&tok) {
                    break;
                }
            }
            assert_eq!(sampler.verify_rows(&mut rows, 2, &draft), expected);
            assert_eq!(sampler.state(), reference.state());
        }
    }
}
