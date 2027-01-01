//! Apply precomputed grammar masks to speculative target rows.

pub(super) struct DrivePrior {
    store: crate::raptor::policy::PriorStore,
    ticket: Option<crate::raptor::policy::PriorTicket>,
    warm: Option<WarmStart>,
}

struct WarmStart {
    remaining: usize,
}

impl WarmStart {
    fn new(prior: Option<crate::raptor::policy::Prior>, enabled: bool) -> Option<Self> {
        prior
            .filter(|p| enabled && p.observations > 0 && p.ema.is_finite() && p.ema >= 0.0 && p.ema < 0.25)
            .map(|_| Self { remaining: 16 })
    }

    fn allow(&mut self) -> bool {
        if self.remaining == 0 {
            return true;
        }
        self.remaining -= 1;
        self.remaining.is_multiple_of(4)
    }
}

impl DrivePrior {
    pub(super) fn start(drafter: &crate::raptor::Drafter) -> Option<Self> {
        let store = drafter.prior_store.as_ref()?.clone();
        match store.start(&drafter.target.fingerprint, &drafter.pack_key) {
            Ok((ticket, prior)) => Some(Self {
                store,
                ticket: Some(ticket),
                warm: WarmStart::new(prior, std::env::var("RAPTOR_DRIVE_PRIOR_WARM_START").as_deref() == Ok("1")),
            }),
            Err(e) => {
                eprintln!("raptor: Drive prior unavailable: {e}");
                None
            }
        }
    }

    pub(super) fn verified(&mut self, proposed: usize, accepted: usize) {
        if let Some(ticket) = &mut self.ticket {
            if let Err(e) = ticket.verified(proposed, accepted) {
                eprintln!("raptor: Drive prior observation rejected: {e}");
            } else {
                self.warm = None;
            }
        }
    }

    pub(super) fn allow_warm_start(&mut self) -> bool {
        self.warm.as_mut().is_none_or(WarmStart::allow)
    }
}

impl Drop for DrivePrior {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            if let Err(e) = self.store.complete(ticket) {
                eprintln!("raptor: Drive prior update failed: {e}");
            }
        }
    }
}

pub(super) fn thinking_prefix(governor: &raptor_tok::ThinkingGovernor, drafts: &[u32]) -> usize {
    let mut trial = governor.clone();
    let mut eligible = 0;
    for &id in drafts {
        if trial.forced_next().is_some() {
            break;
        }
        trial.observe(id);
        eligible += 1;
    }
    eligible
}

/// Reject malformed masks before changing any logits.
pub(super) fn apply_target_masks(rows: &mut [Vec<f32>], masks: &[Vec<u64>]) -> bool {
    if rows.len() != masks.len() || rows.iter().zip(masks).any(|(row, mask)| mask.len() != row.len().div_ceil(64)) {
        return false;
    }
    for (row, mask) in rows.iter_mut().zip(masks) {
        #[cfg(feature = "blood")]
        crate::blood::mask(row, mask);
        #[cfg(not(feature = "blood"))]
        for (id, logit) in row.iter_mut().enumerate() {
            if mask[id / 64] & (1u64 << (id % 64)) == 0 {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{apply_target_masks, thinking_prefix, WarmStart};

    #[test]
    fn prior_warm_start_is_bounded_and_probes() {
        use crate::raptor::policy::Prior;
        let low = Prior { ema: 0.1, observations: 3 };
        assert!(WarmStart::new(None, true).is_none());
        assert!(WarmStart::new(Some(low), false).is_none());
        assert!(WarmStart::new(Some(Prior { ema: 0.5, observations: 3 }), true).is_none());
        assert!(WarmStart::new(
            Some(Prior {
                ema: f64::NAN,
                observations: 3
            }),
            true
        )
        .is_none());
        let mut warm = WarmStart::new(Some(low), true).unwrap();
        for i in 0..16 {
            assert_eq!(warm.allow(), i % 4 == 3);
        }
        assert!(warm.allow());
    }

    #[test]
    fn thinking_probe_stops_before_forced_transition_without_mutating_live_state() {
        let mut governor = raptor_tok::ThinkingGovernor::new(10, 11, 2).starting_in_thinking(true);
        assert_eq!(thinking_prefix(&governor, &[20, 21, 22]), 2);
        assert_eq!(thinking_prefix(&governor, &[20, 11, 22]), 3);
        assert_eq!(governor.forced_next(), None);
        governor.observe(20);
        governor.observe(21);
        assert_eq!(thinking_prefix(&governor, &[22]), 0);
        assert_eq!(governor.forced_next(), Some(11));
    }

    #[test]
    fn masks_each_draft_and_bonus_row_independently() {
        let mut rows = vec![vec![1.0; 65], vec![2.0; 65], vec![3.0; 65]];
        let masks = vec![vec![1, 1], vec![2, 0], vec![0, 1]];
        assert!(apply_target_masks(&mut rows, &masks));
        assert_eq!(rows[0][0], 1.0);
        assert_eq!(rows[0][64], 1.0);
        assert_eq!(rows[0][1], f32::NEG_INFINITY);
        assert_eq!(rows[1][1], 2.0);
        assert_eq!(rows[1][64], f32::NEG_INFINITY);
        assert_eq!(rows[2][64], 3.0);
        assert_eq!(rows[2][0], f32::NEG_INFINITY);
    }

    #[test]
    fn malformed_masks_leave_all_rows_untouched() {
        let original = vec![vec![1.0; 65], vec![2.0; 65]];
        let mut rows = original.clone();
        assert!(!apply_target_masks(&mut rows, &[vec![u64::MAX; 2]]));
        assert_eq!(rows, original);
        assert!(!apply_target_masks(&mut rows, &[vec![u64::MAX; 2], vec![u64::MAX]]));
        assert_eq!(rows, original);
    }
}
