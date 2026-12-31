//! Prompt-lookup drafts: the tokens that followed an earlier occurrence of the latest ones, and when they are worth a try.

/// The longest match that is told apart; a copied passage reaches it soon.
#[cfg(any(test, not(feature = "blood")))]
const MAX_MATCH: usize = 32;

/// Opt-in verification width, including the already chosen token. Allocate at load time.
#[cfg(feature = "vulkan")]
pub(crate) fn block_rows() -> usize {
    if std::env::var("RAPTOR_PROMPT_LOOKUP").is_ok_and(|v| v == "0") {
        return 0;
    }
    match std::env::var("RAPTOR_LOOKUP_BLOCK").as_deref() {
        Ok("64") => 64,
        Ok("128") => 128,
        Ok("256") => 256,
        _ => 0,
    }
}

/// Only speculate large blocks inside a passage already present in this request.
/// A short, accidental n-gram is expensive when verification streams the MoE layers.
pub(crate) fn block_draft(tokens: &[u32], prompt_len: usize, rows: usize) -> Option<&[u32]> {
    // Leave a short tail for chat delimiters, trailing whitespace and the final
    // sampling decision. Never extend a prompt match into the generated answer.
    let source_end = prompt_len.saturating_sub(16);
    if rows < BLOCK_MIN_ROWS || source_end < BLOCK_MATCH + BLOCK_MIN_ROWS - 1 || tokens.len() < prompt_len + BLOCK_MATCH {
        return None;
    }
    let recent = &tokens[source_end.saturating_sub(32 * 1024)..source_end];
    let suffix = &tokens[tokens.len() - BLOCK_MATCH..];
    block_from_source(recent, suffix, rows)
}

const BLOCK_MATCH: usize = 16;
const BLOCK_MIN_ROWS: usize = 64;

#[cfg(not(feature = "blood"))]
fn block_from_source<'a>(source: &'a [u32], suffix: &[u32], rows: usize) -> Option<&'a [u32]> {
    let start = source.windows(BLOCK_MATCH).rposition(|s| s == suffix)?;
    let tail = &source[start + BLOCK_MATCH..];
    (tail.len() >= BLOCK_MIN_ROWS - 1).then(|| &tail[..tail.len().min(rows - 1)])
}

/// Search independent excerpts, most recent first, once the answer supplies a
/// full anchor. The caller verifies the resulting tokens with the target.
pub(crate) fn numbered_block_draft<'a>(sources: &'a [Vec<u32>], generated: &[u32], rows: usize) -> Option<&'a [u32]> {
    if rows < BLOCK_MIN_ROWS || generated.len() < BLOCK_MATCH {
        return None;
    }
    let suffix = &generated[generated.len() - BLOCK_MATCH..];
    sources.iter().find_map(|source| block_from_source(source, suffix, rows))
}

#[cfg(not(feature = "blood"))]
/// Finds the most recent earlier occurrence of the longest suffix n-gram (6-gram, then 4-gram for precision on repetitive
/// code/JSON, falling back to 3-gram; shorter matches are too noisy) of `tokens`. Returns up to `k` tokens that followed it
/// and how many tokens before them match, at most `MAX_MATCH`.
pub(crate) fn lookup_draft(tokens: &[u32], k: usize) -> (Vec<u32>, usize) {
    const WINDOW: usize = 32 * 1024;
    let len = tokens.len();
    if k == 0 || len < 4 {
        return (Vec::new(), 0);
    }
    // Every 6- or 4-gram also ends in the last three tokens. Scan their shared
    // endpoint once, keeping the newest match in each tier. The start of a
    // winning n-gram must lie inside the window even if its left extension does not.
    let lo = len.saturating_sub(WINDOW);
    let mut best = None;
    let mut need = 3;
    let last = tokens[len - 1];
    let mut high = len;
    while high > lo + 3 {
        let low = high.saturating_sub(64).max(lo + 3);
        // Slice membership can skip a whole chunk of unrelated tokens at once.
        if tokens[high - 2] == last || tokens[low - 1..high - 1].contains(&last) {
            for end in (low..high).rev() {
                if tokens[end - 1] != last || tokens[end - 3..end - 1] != tokens[len - 3..len - 1] {
                    continue;
                }
                if need >= 4 && (end < lo + 4 || tokens[end - 4] != tokens[len - 4]) {
                    continue;
                }
                let same = tokens[..end - 3].iter().rev().zip(tokens[..len - 3].iter().rev());
                let matched = 3 + same.take(MAX_MATCH - 3).take_while(|(a, b)| a == b).count();
                let available = matched.min(end - lo);
                if available >= need {
                    if available >= 6 {
                        return (tokens[end..][..k.min(len - end)].to_vec(), matched);
                    }
                    best = Some((end, matched));
                    need = if available >= 4 { 6 } else { 4 };
                }
            }
        }
        high = low;
    }
    match best {
        Some((end, matched)) => (tokens[end..][..k.min(len - end)].to_vec(), matched),
        None => (Vec::new(), 0),
    }
}

#[cfg(test)]
#[path = "lookup/recency.rs"]
mod recency;

/// A bounded, request-local fallback for greedy lookup misses.
/// Only observe tokens already committed by the caller. A slot collision or a
/// contradictory successor starts a new run of evidence.
pub(crate) struct Successors {
    #[cfg(not(feature = "blood"))]
    entries: Box<[(u32, u32, u32)]>,
    #[cfg(feature = "blood")]
    entries: Box<[crate::blood::Edge]>,
    indexed: usize,
}

impl Successors {
    const SIZE: usize = 1024;

    pub fn enabled(setting: Option<&std::ffi::OsStr>) -> bool {
        setting.is_none_or(|value| value == "1")
    }

    pub fn new() -> Self {
        Self {
            entries: vec![Default::default(); Self::SIZE].into_boxed_slice(),
            indexed: 0,
        }
    }

    /// The caller discards this table on context shift or handoff. Repeated
    /// queries at the same position never reinforce a tentative prediction.
    pub fn propose(&mut self, history: &[u32], room: usize) -> (Vec<u32>, usize) {
        let (mut chain, matched) = lookup_draft(history, room);
        if room > 0 && chain.is_empty() && !history.is_empty() {
            #[cfg(feature = "blood")]
            chain.extend(crate::blood::successor(&mut self.entries, &mut self.indexed, history));
            #[cfg(not(feature = "blood"))]
            {
                for pair in history[self.indexed.saturating_sub(1)..].windows(2) {
                    let (from, next) = (pair[0], pair[1]);
                    let slot = &mut self.entries[from as usize % Self::SIZE];
                    if (slot.0, slot.1) == (from, next) {
                        slot.2 = (slot.2 + 1).min(3);
                    } else {
                        *slot = (from, next, 1);
                    }
                }
                self.indexed = history.len();
                let id = history[history.len() - 1];
                let (from, next, count) = self.entries[id as usize % Self::SIZE];
                if from == id && count == 3 {
                    chain.push(next);
                }
            }
        }
        (chain, matched)
    }
}

#[cfg(test)]
fn original_lookup(tokens: &[u32], k: usize) -> (Vec<u32>, usize) {
    const WINDOW: usize = 32 * 1024;
    let len = tokens.len();
    if k == 0 || len < 4 {
        return (Vec::new(), 0);
    }
    let lo = len.saturating_sub(WINDOW);
    for n in [6usize, 4usize, 3usize] {
        if len < n + 1 {
            continue;
        }
        let suffix = &tokens[len - n..];
        let s0 = suffix[0];
        let s_last = suffix[n - 1];
        // Candidate start `i` has tokens[i..i+n] == suffix and at least one token after it.
        let mut i = len - n - 1;
        loop {
            if tokens[i] == s0 && tokens[i + n - 1] == s_last && tokens[i..i + n] == *suffix {
                let from = i + n;
                let take = k.min(len - from);
                if take > 0 {
                    let same = tokens[..i].iter().rev().zip(tokens[..len - n].iter().rev());
                    let more = same.take(MAX_MATCH - n).take_while(|(a, b)| a == b).count();
                    return (tokens[from..from + take].to_vec(), n + more);
                }
            }
            if i == lo {
                break;
            }
            i -= 1;
        }
    }
    (Vec::new(), 0)
}

/// Request-local chains of previous three-token suffixes. Store offsets only.
/// Hash collisions may shorten the search but never count as evidence.
pub(crate) struct SuffixIndex {
    heads: Vec<usize>,
    prev: Vec<usize>,
    indexed: usize,
}

impl SuffixIndex {
    const WINDOW: usize = 32768;
    const BUCKETS: usize = 8192;
    #[cfg(not(feature = "blood"))]
    const SCAN: usize = 64;

    pub fn new() -> Self {
        Self {
            heads: vec![0; Self::BUCKETS],
            prev: vec![0; Self::WINDOW],
            indexed: 3,
        }
    }

    #[cfg(not(feature = "blood"))]
    fn bucket(ids: &[u32], end: usize) -> usize {
        ids[end - 3..end]
            .iter()
            .fold(0usize, |h, &id| h.wrapping_mul(16777619) ^ id as usize)
            % Self::BUCKETS
    }

    #[cfg(feature = "blood")]
    pub fn propose(&mut self, ids: &[u32], cap: usize) -> (Vec<u32>, usize) {
        crate::blood::suffix(ids, cap, &mut self.heads, &mut self.prev, &mut self.indexed)
    }

    #[cfg(not(feature = "blood"))]
    /// The caller invalidates on a context shift. Only index positions with a committed successor.
    pub fn propose(&mut self, ids: &[u32], cap: usize) -> (Vec<u32>, usize) {
        let end = ids.len();
        if cap == 0 || end < 4 {
            return (Vec::new(), 0);
        }
        let lo = end.saturating_sub(Self::WINDOW).max(3);
        for at in self.indexed.max(lo)..end {
            let bucket = Self::bucket(ids, at);
            self.prev[at % Self::WINDOW] = std::mem::replace(&mut self.heads[bucket], at);
        }
        self.indexed = end;
        let mut at = self.heads[Self::bucket(ids, end)];
        let mut matches = [(0usize, 0usize); Self::SCAN];
        let mut n = 0;
        for _ in 0..Self::SCAN {
            if at < lo {
                break;
            }
            let len = ids[..at]
                .iter()
                .rev()
                .zip(ids.iter().rev())
                .take(MAX_MATCH)
                .take_while(|(x, y)| x == y)
                .count();
            if len >= 3 {
                matches[n] = (at, len);
                n += 1;
            }
            at = self.prev[at % Self::WINDOW];
        }
        // Rank exact continuation prefixes by support, then suffix length and recency.
        // Narrow the witnesses at each position so the chain always occurred together.
        let mut result = Vec::new();
        let mut matched = 0;
        for i in 0..cap.min(8) {
            let candidates = &matches[..n];
            let Some((_, len, at)) = candidates
                .iter()
                .filter(|&&(p, _)| p + i < end)
                .map(|&(p, l)| {
                    let support = candidates.iter().filter(|&&(q, _)| ids.get(q + i) == Some(&ids[p + i])).count();
                    (support, l, p)
                })
                .max()
            else {
                break;
            };
            let id = ids[at + i];
            if i == 0 {
                matched = len;
            }
            result.push(id);
            let mut keep = 0;
            for j in 0..n {
                if ids.get(matches[j].0 + i) == Some(&id) {
                    matches[keep] = matches[j];
                    keep += 1;
                }
            }
            n = keep;
        }
        (result, matched)
    }
}

/// Decides which matches are worth verifying. A verify costs little more than a plain step on a dense model in VRAM, but
/// about three of them on a MoE model with experts in host memory (Cascade-3 on 12 GB), where most short matches lose time.
/// So steps are timed, and the more time drafts have lost, the longer a match has to be. A copied passage has long matches
/// after a few tokens and wins the time back.
#[derive(Debug)]
#[repr(C)]
pub(crate) struct LookupGate {
    /// Seconds of a plain step, 0 until one was timed.
    plain: f64,
    /// What a verify costs, in plain steps.
    cost: f64,
    /// Plain steps lost to drafts lately, negative when they saved time.
    owed: f64,
}

impl Default for LookupGate {
    fn default() -> Self {
        Self {
            plain: 0.0,
            cost: 1.0,
            owed: 0.0,
        }
    }
}

#[cfg(not(feature = "blood"))]
impl LookupGate {
    /// A verify up to this many plain steps long may go wrong now and then.
    const CHEAP: f64 = 1.25;
    /// The most plain steps that good drafts are remembered for.
    const CREDIT: f64 = 3.0;

    /// A new answer starts without debts, but knows what a verify costs.
    pub fn new_turn(&mut self) {
        self.owed = self.floor();
    }

    fn floor(&self) -> f64 {
        2.0 * (self.cost - Self::CHEAP).max(0.0)
    }

    /// Whether to verify the draft of a match of `len` tokens.
    pub fn worth(&self, len: usize) -> bool {
        let need = 3.0 + 4.0 * (self.owed - 1.0).max(0.0);
        self.plain > 0.0 && len as f64 >= need.min(MAX_MATCH as f64)
    }

    /// A step without a draft.
    pub fn plain_step(&mut self, secs: f64) {
        self.plain = if self.plain > 0.0 {
            // A single slow step (another program, a page fault) should not count for much.
            0.9 * self.plain + 0.1 * secs.min(4.0 * self.plain)
        } else {
            secs
        };
        // Debts fade, so that shorter matches get another chance, and so does credit.
        let floor = self.floor();
        self.owed = floor + 0.985 * (self.owed - floor);
    }

    /// A verified draft that produced `tokens` (at least one).
    pub fn drafted_step(&mut self, secs: f64, tokens: usize) {
        if self.plain == 0.0 {
            return;
        }
        let cost = (secs / self.plain).min(10.0);
        self.cost = 0.5 * self.cost + 0.5 * cost;
        self.owed = (self.owed + cost - tokens as f64).clamp(-Self::CREDIT, 10.0);
    }
}

#[cfg(feature = "blood")]
pub(crate) use crate::blood::{block_from_source, lookup_draft};

#[cfg(test)]
mod tests {
    use super::{block_draft, lookup_draft, LookupGate, SuffixIndex};

    #[test]
    fn miss_only_preserves_matches_and_learns_committed_edges() {
        let mut table = super::Successors::new();
        let mut ids = vec![1, 2, 8, 1, 2, 9, 1];
        for _ in 0..5 {
            assert_eq!(table.propose(&ids, 7), (vec![], 0));
        }
        ids.extend([2, 10, 1]);
        assert_eq!(table.propose(&ids, 0), (vec![], 0));
        assert_eq!(table.propose(&ids, 7), (vec![2], 0));
        assert_eq!(super::Successors::new().propose(&[1], 7), (vec![], 0));
        // A correction invalidates the earlier run. The missed guess was never learned.
        ids.extend([6, 11, 1]);
        assert_eq!(table.propose(&ids, 7), (vec![], 0));
        ids.extend([6, 12, 1, 6, 13, 1]);
        assert_eq!(table.propose(&ids, 7), (vec![6], 0));
        let collision = 1 + super::Successors::SIZE as u32;
        ids.extend([6, collision, 6, 14, 1]);
        assert_eq!(table.propose(&ids, 7), (vec![], 0));
        ids.extend([5, 15, 1, 5, 16, 1, 5, 17, 1, 5, 19, 2, 8, 1]);
        assert_eq!(table.propose(&ids, 7), super::lookup_draft(&ids, 7));
        assert_eq!(table.propose(&ids, 7).0[0], 2);
    }

    #[test]
    fn recycling_defaults_on_and_respects_explicit_opt_out() {
        use super::Successors;
        use std::ffi::OsStr;
        assert!(Successors::enabled(None));
        assert!(Successors::enabled(Some(OsStr::new("1"))));
        assert!(!Successors::enabled(Some(OsStr::new("0"))));
        assert!(!Successors::enabled(Some(OsStr::new("invalid"))));
    }

    #[test]
    fn frequency_beats_recent_divergence_and_stays_request_local() {
        let ids = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 7, 8, 1, 2, 3];
        let mut index = SuffixIndex::new();
        assert_eq!(lookup_draft(&ids, 2).0, [7, 8]);
        assert_eq!(index.propose(&ids, 2).0, [4, 5]);
        assert_eq!(index.propose(&ids, 1).0, [4]);
        assert!(index.propose(&ids, 0).0.is_empty());
        assert!(SuffixIndex::new().propose(&ids[15..], 8).0.is_empty());
        assert!(SuffixIndex::new().propose(&[1, 2, 3, 4, 5, 6], 8).0.is_empty());
    }

    #[test]
    fn suffix_ties_bounds_and_collisions() {
        let mut index = SuffixIndex::new();
        let mut ids = vec![1, 2, 3, 8, 1, 2, 3, 9, 1, 2, 3];
        assert_eq!(index.propose(&ids, 1).0, [9]);
        ids.extend([99, 1, 2, 3 + SuffixIndex::BUCKETS as u32]);
        assert!(index.propose(&ids, 8).0.is_empty());
        ids.extend(vec![42; SuffixIndex::WINDOW + 10]);
        assert_eq!(index.propose(&ids, 99), (vec![42; 8], 32));
        ids.extend([1, 2, 3]);
        assert!(index.propose(&ids, 1).0.is_empty());
        assert_eq!(SuffixIndex::new().propose(&[0, 1, 2, 3, 8, 1, 2, 3, 9, 0, 1, 2, 3], 1).0, [8]);
    }

    #[test]
    fn long_lookup_requires_a_prior_passage_and_room() {
        let mut tokens: Vec<u32> = (0..256).collect();
        assert_eq!(block_draft(&tokens, 256, 128), None);
        tokens.extend(0..15);
        assert_eq!(block_draft(&tokens, 256, 128), None);
        tokens.push(15);
        assert_eq!(block_draft(&tokens, 256, 63), None);
        assert_eq!(block_draft(&tokens, 256, 64), Some(&tokens[16..79]));
        assert_eq!(block_draft(&tokens, 256, 128), Some(&tokens[16..143]));
        assert_eq!(block_draft(&tokens, 256, 256), Some(&tokens[16..240]));
        assert_eq!(block_draft(&tokens, 256, 0), None);
        assert_eq!(block_draft(&[1; 200], 160, 64), None);
    }

    #[test]
    fn numbered_source_requires_a_complete_anchor_in_one_excerpt() {
        let original: Vec<u32> = (10..240).collect();
        let numbered: Vec<u32> = original
            .chunks(8)
            .flat_map(|line| [1, 2].into_iter().chain(line.iter().copied()))
            .collect();
        let excerpts = [numbered, original.clone()];
        let generated = &original[..16];
        assert_eq!(super::numbered_block_draft(&excerpts[..1], generated, 64), None);
        assert_eq!(super::numbered_block_draft(&excerpts, generated, 64), Some(&original[16..79]));
        assert_eq!(super::numbered_block_draft(&excerpts, &generated[..15], 64), None);
        assert_eq!(super::numbered_block_draft(&excerpts, generated, 63), None);
        assert_eq!(super::numbered_block_draft(&excerpts, &original[200..216], 64), None);
    }

    #[test]
    fn finds_latest_repeat() {
        let draft = |t: &[u32], k| lookup_draft(t, k).0;
        // ... 1 2 3 4 5 ... 1 2 3 | -> 4 5
        assert_eq!(draft(&[9, 1, 2, 3, 4, 5, 8, 1, 2, 3], 3), vec![4, 5, 8]);
        // most recent earlier occurrence wins
        assert_eq!(draft(&[1, 2, 3, 7, 7, 1, 2, 3, 6, 6, 1, 2, 3], 2), vec![6, 6]);
        // a 2-token match alone is not enough
        assert!(draft(&[5, 6, 7, 8, 0, 6, 7], 2).is_empty());
        // never reads past the end; no match -> empty
        assert!(draft(&[1, 2, 3, 4, 5, 6], 3).is_empty());
        assert!(draft(&[1, 2, 3], 3).is_empty());
        // a 4-gram match wins over a closer spurious 3-gram match
        assert_eq!(draft(&[10, 1, 2, 3, 99, 98, 20, 1, 2, 3, 77, 76, 10, 1, 2, 3], 2), vec![99, 98]);
    }

    #[test]
    fn counts_the_whole_match() {
        let len = |t: &[u32]| lookup_draft(t, 2).1;
        assert_eq!(len(&[9, 1, 2, 3, 4, 5, 8, 1, 2, 3]), 3);
        // The whole text before the repeat matches.
        let twice: Vec<u32> = (0..10).chain(0..9).collect();
        assert_eq!(len(&twice), 9);
        let long: Vec<u32> = (0..100).chain(0..99).collect();
        assert_eq!(len(&long), super::MAX_MATCH);
    }

    /// Plain steps' worth of time for `n` tokens whose match length and accepted drafts are `text(token index)`, with a
    /// verify that takes `cost` plain steps.
    fn run(g: &mut LookupGate, n: usize, cost: f64, text: impl Fn(usize) -> (usize, usize)) -> f64 {
        let (mut done, mut t) = (0, 0.0);
        g.new_turn();
        while done < n {
            let (len, accepted) = text(done);
            let (steps, k) = if len > 0 && g.worth(len) { (cost, 1 + accepted) } else { (1.0, 1) };
            if len > 0 && g.worth(len) {
                g.drafted_step(steps * 0.01, k);
            } else {
                g.plain_step(steps * 0.01);
            }
            done += k;
            t += steps;
        }
        t
    }

    #[test]
    fn short_wrong_matches_stop_costing() {
        // Every fourth token has a chance match that is wrong.
        let noise = |i: usize| if i.is_multiple_of(4) { (4, 0) } else { (0, 0) };
        let mut g = LookupGate::default();
        assert!(run(&mut g, 400, 3.0, noise) < 1.03 * 400.0);
        // Later answers know the price.
        assert!(run(&mut g, 400, 3.0, noise) < 1.02 * 400.0);
    }

    #[test]
    fn copied_text_is_drafted() {
        // A verify of 3 plain steps that gives 4 tokens, from 200 tokens of copied text on.
        let copy = |i: usize| if i < 200 { (0, 0) } else { ((i - 199).min(32), 3) };
        let mut g = LookupGate::default();
        for _ in 0..2 {
            assert!(run(&mut g, 600, 3.0, copy) < 200.0 + 0.82 * 400.0);
        }
        // Cheap verifies: drafts from the first short match on, also when half of them fail.
        let mut g = LookupGate::default();
        let mixed = |i: usize| if i.is_multiple_of(2) { (3, 2) } else { (3, 0) };
        assert!(run(&mut g, 400, 1.15, mixed) < 0.75 * 400.0);
    }
}
