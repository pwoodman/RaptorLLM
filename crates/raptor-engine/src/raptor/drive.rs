//! Borrowed views of a Drive pack, a request's bindings and the tokenizer.
//! The sorted index is built once. No Rust layout or pointer survives a call.
use super::policy::{Attribution, Proposal, RouteKind};
use crate::blood::{check_trap, checked};

#[repr(C)]
struct Rule {
    start: usize,
    split: usize,
    end: usize,
    ordinal: u32,
    profile: u32,
}

#[repr(C)]
#[derive(Default)]
struct Hit {
    start: usize,
    count: usize,
    ordinal: u32,
    profile: u32,
}

unsafe extern "C" {
    fn raptor_drive_index(rows: *mut Rule, n: usize, arena: *const u32, len: usize);
    fn raptor_drive_legacy(
        rows: *const Rule,
        n: usize,
        arena: *const u32,
        len: usize,
        history: *const u32,
        tokens: usize,
        cap: usize,
        minimum: usize,
        native: bool,
        hits: usize,
        trials: usize,
        hit: &mut Hit,
    ) -> bool;
    fn raptor_drive_predict(
        rows: *const Rule,
        n: usize,
        arena: *const u32,
        len: usize,
        bindings: *const Rule,
        count: usize,
        values: *const u32,
        size: usize,
        history: *const u32,
        tokens: usize,
        profile: u32,
        caps: *const u8,
        domains: usize,
        cap: usize,
        data: *const u8,
        bytes: usize,
        offsets: *const u32,
        vocab: usize,
        eog: *const u32,
        stops: usize,
        hit: &mut Hit,
    ) -> u32;
}

pub(super) struct Table {
    rows: Vec<Rule>,
    arena: Vec<u32>,
}

impl Hit {
    fn proposal(&self, source: &[u32], profile: u8, kind: RouteKind) -> Proposal {
        Proposal {
            tokens: source[self.start..][..self.count].to_vec(),
            attribution: Attribution {
                route_profile: profile,
                matched_profile: self.profile as u8,
                rule_id: (kind == RouteKind::Rule).then_some(self.ordinal),
                kind,
            },
        }
    }
}

impl Table {
    pub(super) fn new(pairs: &[(Vec<u32>, Vec<u32>)], profiles: &[u8], sorted: bool) -> Self {
        let mut arena = Vec::with_capacity(pairs.iter().map(|(k, v)| k.len() + v.len()).sum());
        let mut rows = Vec::with_capacity(pairs.len());
        for (i, (key, value)) in pairs.iter().enumerate() {
            let start = arena.len();
            arena.extend_from_slice(key);
            let split = arena.len();
            arena.extend_from_slice(value);
            rows.push(Rule {
                start,
                split,
                end: arena.len(),
                ordinal: i as u32,
                profile: profiles.get(i).copied().unwrap_or(0).into(),
            });
        }
        if sorted {
            unsafe { raptor_drive_index(rows.as_mut_ptr(), rows.len(), arena.as_ptr(), arena.len()) };
            check_trap();
        }
        Self { rows, arena }
    }

    pub(super) fn bytes(&self) -> usize {
        self.arena.capacity() * size_of::<u32>() + self.rows.capacity() * size_of::<Rule>()
    }

    pub(super) fn legacy(&self, tokens: &[u32], cap: usize, minimum: usize, native: Option<(usize, usize)>) -> Option<Proposal> {
        let (hits, trials) = native.unwrap_or_default();
        let mut hit = Hit::default();
        checked(unsafe {
            raptor_drive_legacy(
                self.rows.as_ptr(),
                self.rows.len(),
                self.arena.as_ptr(),
                self.arena.len(),
                tokens.as_ptr(),
                tokens.len(),
                cap,
                minimum,
                native.is_some(),
                hits,
                trials,
                &mut hit,
            )
        })
        .then(|| hit.proposal(&self.arena, 0, RouteKind::Rule))
    }

    pub(super) fn predict(&self, tokens: &[u32], hints: &Hints, caps: &[u8; 4], cap: usize, vocab: (&[u8], &[u32])) -> Option<Proposal> {
        let mut hit = Hit::default();
        let bindings = &hints.bindings;
        let (data, offsets) = vocab;
        let source = checked(unsafe {
            raptor_drive_predict(
                self.rows.as_ptr(),
                self.rows.len(),
                self.arena.as_ptr(),
                self.arena.len(),
                bindings.rows.as_ptr(),
                bindings.rows.len(),
                bindings.arena.as_ptr(),
                bindings.arena.len(),
                tokens.as_ptr(),
                tokens.len(),
                hints.profile.into(),
                caps.as_ptr(),
                caps.len(),
                cap,
                data.as_ptr(),
                data.len(),
                offsets.as_ptr(),
                offsets.len(),
                hints.eog.as_ptr(),
                hints.eog.len(),
                &mut hit,
            )
        });
        Some(match source {
            0 => return None,
            1 => hit.proposal(&bindings.arena, hints.profile, RouteKind::Binding),
            2 => hit.proposal(tokens, hints.profile, RouteKind::Local),
            3 => hit.proposal(&self.arena, hints.profile, RouteKind::Rule),
            _ => unreachable!("invalid Drive source"),
        })
    }
}

pub(super) struct Hints {
    pub profile: u8,
    pub bindings: Table,
    pub eog: Vec<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_ordinal_profile_priority_and_filtering() {
        let pairs = vec![
            (vec![1, 2], vec![2]),
            (vec![1, 2], vec![1]),
            (vec![1, 2], vec![0]),
            (vec![1, 2], vec![3, 4, 1]),
            (vec![2, 1], vec![3, 5, 2]),
            (vec![0, 1], vec![3, 6, 2]),
            (vec![0, 2], vec![2, 7]),
        ];
        let pack = Table::new(&pairs, &[13, 1, 0, 13, 13, 13, 2], true);
        let data = b"xyz(9])=\"";
        let run = |profile, history: &[u32], bindings: &[(Vec<u32>, Vec<u32>)]| {
            let hints = Hints {
                profile,
                bindings: Table::new(bindings, &[], false),
                eog: vec![1],
            };
            pack.predict(history, &hints, &[5, 3, 1, 1], 5, (data, &[0, 1, 2, 3, 4, 5, 6, 7, 9]))
        };
        let pred = run(13, &[1, 2], &[]).unwrap();
        assert_eq!(pred.attribution.rule_id, Some(3));
        assert_eq!(pred.tokens, [3]);
        assert_eq!(run(13, &[4, 1, 2], &[]).unwrap().tokens, [3, 4]);
        assert_eq!(run(13, &[2, 1], &[]).unwrap().tokens, [3]);
        assert_eq!(run(13, &[0, 1], &[]).unwrap().tokens, [3, 6, 2]);
        assert!(run(14, &[1, 2], &[]).is_none()); // parent predicts EOG, no fallback
        assert_eq!(run(31, &[1, 2], &[]).unwrap().tokens, [0]);
        assert_eq!(run(21, &[0, 2], &[]).unwrap().tokens, [2, 7]);
        let bound = run(13, &[1, 2], &[(vec![1, 2], vec![7]), (vec![1, 2], vec![5])]).unwrap();
        assert_eq!(bound.tokens, [7]);
        assert_eq!(bound.attribution.kind, RouteKind::Binding);
        assert_eq!(bound.attribution.rule_id, None);
    }
}
