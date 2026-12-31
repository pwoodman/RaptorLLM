//! Decides when drafting with a model (DFlash, or a model's own draft heads) is worth its time.

#[cfg(not(feature = "blood"))]
/// Whether to draft the next step. Drafting costs a drafter pass and a verify of many rows, which is slow when either runs
/// from host memory: on Muse Glimmer 30B at 12 GB code goes at 27 tok/s with drafts and 11.5 without, prose at 7 and 12.
/// So both ways are timed, and the slower one is only tried again now and then, ever more rarely while it stays slower.
#[derive(Debug, Default)]
pub(crate) struct DraftGate {
    /// Without the drafter (plain steps and prompt lookup).
    plain: Pace,
    /// With it, since drafting resumed.
    drafted: Pace,
    /// Drafted steps since drafting resumed.
    steps: u32,
    /// Tokens to do without the drafter before trying it again.
    plain_left: u32,
    /// `plain_left` for the next time drafting turns out slower.
    pause: u32,
}

#[cfg(not(feature = "blood"))]
/// Seconds and tokens of recent steps, older ones counting less.
#[derive(Debug, Default)]
struct Pace {
    secs: f64,
    tokens: f64,
}

#[cfg(not(feature = "blood"))]
impl Pace {
    fn add(&mut self, secs: f64, tokens: usize, keep: f64) {
        self.secs = keep * self.secs + secs;
        self.tokens = keep * self.tokens + tokens as f64;
    }

    fn per_token(&self) -> f64 {
        self.secs / self.tokens
    }
}

#[cfg(not(feature = "blood"))]
impl DraftGate {
    const MIN_PAUSE: u32 = 12;
    const MAX_PAUSE: u32 = 96;

    pub fn draft_now(&self) -> bool {
        self.plain_left == 0
    }

    /// A new answer: drafting gets a fresh chance, after a few plain steps if those were never timed.
    pub fn new_turn(&mut self) {
        self.plain_left = if self.plain.tokens == 0.0 { 3 } else { 0 };
        self.pause = Self::MIN_PAUSE;
        self.resume();
    }

    fn resume(&mut self) {
        (self.drafted, self.steps) = (Pace::default(), 0);
    }

    /// A step without the drafter that produced `tokens`.
    pub fn plain_step(&mut self, mut secs: f64, tokens: usize) {
        if self.plain.tokens > 0.0 {
            // A single slow step (another program, a page fault) should not count for much.
            secs = secs.min(4.0 * self.plain.per_token() * tokens as f64);
        }
        self.plain.add(secs, tokens, 0.9);
        if self.plain_left > 0 {
            self.plain_left = self.plain_left.saturating_sub(tokens as u32);
            if self.plain_left == 0 {
                self.resume();
            }
        }
    }

    /// A drafted step that produced `tokens` (at least one).
    pub fn drafted_step(&mut self, secs: f64, tokens: usize) {
        self.drafted.add(secs, tokens, 0.8);
        self.steps += 1;
        if self.plain.tokens == 0.0 {
            return;
        }
        let ratio = self.drafted.per_token() / self.plain.per_token();
        // Two steps show a clear loss, more are needed for a close one.
        if (self.steps >= 2 && ratio > 2.0) || (self.steps >= 3 && ratio > 1.3) || (self.steps >= 8 && ratio > 1.1) {
            // Where one try costs as much as many plain steps (fast plain steps, a long context), tries are rarer, from
            // the first one on.
            let lost = (self.drafted.secs / self.plain.per_token() - self.drafted.tokens).max(0.0);
            self.pause = self.pause.max((8.0 * (lost - 4.0)) as u32);
            self.plain_left = self.pause;
            self.pause = (self.pause * 2).min(Self::MAX_PAUSE.max((16.0 * lost) as u32));
        } else if self.steps >= 12 {
            self.pause = Self::MIN_PAUSE;
        }
    }
}

/// How many tokens to draft where any number costs one pass but every token makes that pass a little longer: somewhat more
/// than were accepted lately.
#[derive(Debug)]
pub(crate) struct DraftLength {
    /// Accepted drafts per pass, recent passes counting more.
    accepted: f32,
    /// Position and drafts of the last pass.
    last: Option<(usize, usize)>,
}

impl Default for DraftLength {
    fn default() -> Self {
        Self { accepted: 2.5, last: None }
    }
}

#[cfg(not(feature = "blood"))]
impl DraftLength {
    /// Drafts for the pass at `pos`, at most `cap`. How far `pos` has moved tells what became of the last ones.
    pub fn next(&mut self, pos: usize, cap: usize) -> usize {
        if let Some((at, n)) = self.last.take() {
            if (at + 1..=at + n + 1).contains(&pos) {
                let acc = pos - at - 1;
                // All of them: more would have been right.
                let acc = if acc == n { acc + 3 } else { acc };
                self.accepted += 0.2 * (acc as f32 - self.accepted);
            }
        }
        let n = match (1.6 * self.accepted + 1.0).round() as usize {
            // From the 9th row on (one is the known token) all matvecs of a pass get slower at once.
            8 | 9 => 7,
            n => n.max(3),
        };
        let n = n.min(cap);
        self.last = Some((pos, n));
        n
    }
}

pub(crate) fn automatic() -> bool {
    !matches!(std::env::var("RAPTOR_ADAPTIVE").as_deref(), Ok("0" | "off"))
}

pub(crate) fn fixed_depth() -> Option<usize> {
    std::env::var("RAPTOR_FIXED_DEPTH")
        .ok()?
        .parse()
        .ok()
        .filter(|k| (1..=3).contains(k))
}

#[cfg(not(feature = "blood"))]
/// Include the known input row. If there is no cache to bypass, allow a single
/// prediction to compete with plain decode rather than assuming it will win.
pub(crate) fn safe_depth(cap: usize, window: Option<(usize, usize)>) -> usize {
    match window {
        None => cap,
        Some((0, _)) => cap.min(1),
        Some((slots, used)) => cap.min((slots.min(128) / used.max(1)).saturating_sub(1)),
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct Mean {
    count: usize,
    value: f64,
}

#[cfg(not(feature = "blood"))]
impl Mean {
    fn observe(&mut self, value: f64) {
        self.count = (self.count + 1).min(16);
        self.value += (value - self.value) / self.count as f64;
    }
}

/// Bounded, per-request measurements. Costs include target work, rollback
/// and any gap fills. No token data or cross-slot estimates are retained.
#[derive(Debug, Default)]
pub(crate) struct DepthGate {
    cost: [Mean; 8],
    // Either conditional acceptance per position or realized extra tokens
    // per verification width. Both are local to one request and context band.
    position: [Mean; 7],
    realized: bool,
    steps: usize,
    selected: usize,
    band: Option<usize>,
}

impl DepthGate {
    pub(crate) fn configured() -> Self {
        Self {
            realized: std::env::var("RAPTOR_DEPTH_YIELD").is_ok_and(|s| s == "1"),
            ..Self::default()
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self {
            realized: self.realized,
            ..Self::default()
        };
    }

    #[cfg(not(feature = "blood"))]
    pub(crate) fn observe(&mut self, depth: usize, accepted: usize, secs: f64) {
        if depth >= self.cost.len() || accepted > depth || !secs.is_finite() || secs <= 0.0 {
            return;
        }
        let cost = &mut self.cost[depth];
        let sample = if cost.count >= 3 { secs.min(4. * cost.value) } else { secs };
        cost.observe(sample);
        if self.realized {
            // Keep the same sample weights as cost[depth], including zero
            // accepts. A bad three-row proposal cannot penalize width one.
            if depth > 0 {
                self.position[depth - 1].observe(accepted as f64);
            }
            return;
        }
        // Only an accepted prefix and, at most, its first mismatch have labels.
        for i in 0..depth.min(accepted + 1) {
            self.position[i].observe(if i < accepted { 1. } else { 0. });
        }
    }

    #[cfg(not(feature = "blood"))]
    fn rate(&self, k: usize) -> Option<f64> {
        let time = self.cost[k];
        if time.count < 3 {
            return None;
        }
        if self.realized {
            let extra = if k == 0 { 0. } else { self.position[k - 1].value };
            return Some((1. + extra) / time.value);
        }
        let (mut survival, mut progress) = (1., 1.);
        for p in &self.position[..k] {
            let n = p.count as f64;
            survival *= (p.value * n + 1.) / (n + 2.);
            progress += survival;
        }
        Some(progress / time.value)
    }

    /// Price each eligible prefix. A switch needs a 5% advantage over the
    /// incumbent. Probes never increase the device or remaining-token limit.
    pub(crate) fn choose(&mut self, cap: usize, fallback: usize, context: usize, native: bool) -> usize {
        if cap == 0 || cap >= self.cost.len() {
            return cap;
        }
        let band = context / 2048;
        if self.band != Some(band) {
            if self.band.is_some() {
                self.reset();
            }
            self.band = Some(band);
            self.selected = fallback.min(cap);
        }
        self.steps += 1;
        self.choose_width(cap, fallback, native)
    }

    #[cfg(not(feature = "blood"))]
    fn choose_width(&mut self, cap: usize, fallback: usize, native: bool) -> usize {
        if native && self.realized {
            // Include plain decode even when every proposal matches. A slow
            // verifier can lose at perfect acceptance. Three observations per
            // width suffice to compare rates, then reuse the periodic probes.
            if self.steps <= 3 * (cap + 1) {
                return self.steps % (cap + 1);
            }
        } else if native {
            // Time a small set of real steps at each safe width. Avoid the
            // extra plain steps on short, highly predictable answers.
            if self.steps <= 12 {
                if self.steps.is_multiple_of(4) && self.position[0].value < 0.55 {
                    return 0;
                }
                return 1 + (self.steps - 1) % cap;
            }
            if self.cost[0].count < 3 && (self.position[0].value < 0.55 || self.steps.is_multiple_of(16)) {
                return 0;
            }
        }
        if native && self.selected == 0 && self.steps.is_multiple_of(8) && !self.steps.is_multiple_of(32) {
            return 1;
        }
        if self.steps.is_multiple_of(32) {
            // Cycle through alternatives, including the previously slower widths.
            return if native { (self.steps / 32 - 1) % (cap + 1) } else { cap };
        }
        let current = if native { self.selected.min(cap) } else { cap };
        let Some(base) = self.rate(current) else { return fallback.min(cap) };
        let mut best = current;
        let mut rate = base * 1.05;
        for k in 0..=cap {
            if let Some(r) = self.rate(k) {
                if r > rate {
                    best = k;
                    rate = r;
                }
            }
        }
        self.selected = best;
        best
    }
}

#[cfg(feature = "blood")]
#[path = "blood/gates.rs"]
mod gates;
#[cfg(feature = "blood")]
pub(crate) use gates::{chain_depth, safe_depth, DraftGate, VendorWidths};

#[cfg(test)]
mod adaptive_tests {
    use super::{safe_depth, DepthGate};

    #[test]
    fn cache_width_includes_anchor_and_respects_capacity() {
        assert_eq!(safe_depth(3, None), 3);
        for (slots, want) in [(0, 1), (12, 0), (16, 1), (23, 1), (24, 2), (31, 2), (32, 3)] {
            assert_eq!(safe_depth(3, Some((slots, 8))), want);
        }
        assert_eq!(safe_depth(1, Some((64, 8))), 1);
        assert_eq!(safe_depth(0, Some((32, 8))), 0);
    }

    #[test]
    fn survival_uses_conditional_trials_and_full_step_cost() {
        let mut g = DepthGate::default();
        g.observe(3, 0, 0.012);
        assert_eq!(g.position[1].count, 0);
        for bad in [0., f64::NAN, f64::INFINITY, -1.] {
            g.observe(3, 1, bad);
        }
        g.observe(3, 4, 0.001);
        assert_eq!(g.cost[3].count, 1);
        for _ in 0..64 {
            g.observe(0, 0, 0.012);
            g.observe(1, 1, 0.023);
            g.observe(2, 2, 0.028);
            g.observe(3, 3, 0.045);
        }
        for _ in 0..15 {
            g.choose(3, 1, 100, true);
        }
        assert_eq!(g.choose(3, 1, 100, true), 2);
        // Rejections can make even the first prediction unprofitable.
        for _ in 0..128 {
            g.observe(3, 0, 0.05);
        }
        assert_eq!(g.choose(3, 1, 100, true), 0);
        let mut recovered = false;
        for _ in 0..400 {
            let k = g.choose(2, 1, 100, true);
            assert!(k <= 2);
            g.observe(k, k, if k == 0 { 0.012 } else { 0.004 });
            recovered |= g.selected > 0;
        }
        assert!(recovered);
        assert_eq!(g.choose(2, 1, 4096, true), 1);
        assert_eq!(g.cost[0].count, 0);
    }

    #[test]
    fn realized_yield_isolates_widths_and_prices_rejections() {
        let mut gate = DepthGate {
            realized: true,
            ..Default::default()
        };
        for _ in 0..4 {
            gate.observe(0, 0, 0.012);
            gate.observe(1, 1, 0.015);
            gate.observe(3, 0, 0.014);
        }
        assert_eq!(gate.rate(3), Some(1. / 0.014));
        assert_eq!(gate.rate(1), Some(2. / 0.015));
        // A three-token Drive match should be truncated to the profitable width.
        assert_eq!(gate.choose(3, 3, 100, false), 1);
        gate.observe(1, 2, 0.001);
        gate.observe(3, 3, f64::NAN);
        assert_eq!(gate.cost[1].count, 4);
        assert_eq!(gate.position[2].count, 4);
    }

    #[test]
    fn realized_yield_can_pause_perfect_native_and_recover() {
        for cap in 1..=3 {
            let mut gate = DepthGate {
                realized: true,
                ..Default::default()
            };
            for _ in 0..3 * (cap + 1) {
                let k = gate.choose(cap, 1, 100, true);
                assert!(k <= cap);
                let secs = if k == 0 { 0.010 } else { 0.025 * (k + 1) as f64 };
                gate.observe(k, k, secs);
            }
            assert!(gate.cost[..=cap].iter().all(|c| c.count == 3));
            assert_eq!(gate.choose(cap, 1, 100, true), 0);
            for _ in 0..160 {
                let k = gate.choose(cap, 1, 100, true);
                assert!(k <= cap);
                gate.observe(k, k, if k == 0 { 0.010 } else { 0.003 });
            }
            assert!(gate.selected > 0);
            assert_eq!(gate.choose(1, 1, 2048, true), 1);
            assert!(gate.realized && gate.rate(1).is_none());
            gate.reset();
            assert!(gate.realized && gate.band.is_none());
        }
    }

    #[test]
    fn lookup_keeps_sparse_and_profitable_matches() {
        let mut gate = DepthGate::default();
        for _ in 0..10 {
            gate.observe(0, 0, 0.010);
        }
        assert_eq!(gate.choose(3, 3, 50, false), 3);
        for _ in 0..5 {
            gate.observe(3, 0, 0.030);
        }
        assert_eq!(gate.choose(3, 3, 50, false), 0);
        for _ in 0..60 {
            gate.observe(3, 3, 0.015);
        }
        assert_eq!(gate.choose(3, 3, 50, false), 3);
    }
}

#[cfg(not(feature = "blood"))]
/// Keep a periodic full-depth probe to recover after changes in the answer.
pub(crate) fn chain_depth(max: usize, accept: f32, threshold: f32, step: usize) -> usize {
    if step.is_multiple_of(16) || accept >= threshold {
        max
    } else if max > 2 && accept >= threshold * 0.8 {
        2
    } else {
        1.min(max)
    }
}

#[cfg(test)]
#[test]
fn chain_depth_respects_capacity_and_probes() {
    assert_eq!(chain_depth(3, 0.1, 0.65, 1), 1);
    assert_eq!(chain_depth(3, 0.55, 0.65, 2), 2);
    assert_eq!(chain_depth(3, 0.1, 0.65, 16), 3);
    assert_eq!(chain_depth(1, 1., 0.65, 3), 1);
}

#[cfg(test)]
mod tests {
    use super::{DraftGate, DraftLength};

    /// Seconds for `n` tokens of text whose drafted steps give `per_step(token index)` tokens, with the step times of Muse
    /// Glimmer 30B on a 12 GB card (plain 85 ms, drafted 220 ms).
    fn run(g: &mut DraftGate, n: usize, per_step: impl Fn(usize) -> usize) -> f64 {
        let (mut done, mut t) = (0, 0.0);
        g.new_turn();
        while done < n {
            let (secs, k) = if g.draft_now() { (0.220, per_step(done)) } else { (0.085, 1) };
            if g.draft_now() {
                g.drafted_step(secs, k);
            } else {
                g.plain_step(secs, k);
            }
            done += k;
            t += secs;
        }
        t
    }

    #[test]
    fn picks_the_faster_way() {
        let mut g = DraftGate::default();
        let (plain, code) = (400.0 * 0.085, 400.0 / 7.0 * 0.220);
        // Code from the start, and prose from the start: close to the better way in both.
        assert!(run(&mut g, 400, |_| 7) < 1.08 * code);
        assert!(run(&mut g, 400, |_| 1) < 1.15 * plain);
        // Prose that turns into code, and back.
        let mixed = 200.0 * 0.085 + 200.0 / 7.0 * 0.220;
        assert!(run(&mut g, 400, |i| if i < 200 { 1 } else { 7 }) < 1.4 * mixed);
        assert!(run(&mut g, 400, |i| if i < 200 { 7 } else { 1 }) < 1.2 * mixed);
    }

    #[test]
    fn expensive_tries_are_rare() {
        // A 58K-token context on an RX 6900 XT: plain 32 ms, drafted 550 ms with little accepted.
        let mut g = DraftGate::default();
        g.new_turn();
        let (mut done, mut t) = (0, 0.0);
        while done < 600 {
            let (secs, k) = if g.draft_now() { (0.550, 2) } else { (0.032, 1) };
            if g.draft_now() {
                g.drafted_step(secs, k);
            } else {
                g.plain_step(secs, k);
            }
            done += k;
            t += secs;
        }
        assert!(t < 1.2 * 600.0 * 0.032, "{t}");
    }

    #[test]
    fn draft_length_follows_the_accepted_drafts() {
        let mut l = DraftLength::default();
        let mut run = |right: usize, steps: usize| {
            let (mut pos, mut n) = (1000, 0);
            for _ in 0..steps {
                n = l.next(pos, 15);
                pos += right.min(n) + 1;
            }
            n
        };
        assert_eq!(run(0, 40), 3);
        assert_eq!(run(3, 40), 6);
        assert_eq!(run(100, 40), 15);
        assert_eq!(run(2, 40), 4);
    }
}

#[cfg(test)]
mod time_tests {
    use super::DraftGate;

    #[cfg(feature = "blood")]
    #[test]
    fn vendor_width_adapts_within_the_reserved_depth() {
        let mut gate = DraftGate::default();
        let mut widths = super::VendorWidths::default();
        gate.vendor_turn();
        for depth in [15, 15, 15, 7, 7, 7] {
            assert!(gate.draft_now());
            assert_eq!(widths.depth(15), depth);
            let (secs, tokens) = if depth == 15 { (0.080, 5) } else { (0.045, 4) };
            gate.drafted_step(secs, tokens);
            widths.observe(&mut gate, depth, secs, tokens);
        }
        assert_eq!(widths.depth(15), 7);
        assert_eq!(widths.depth(3), 3);
        assert_eq!(super::VendorWidths::default().depth(15), 15);
    }

    #[test]
    fn expensive_high_acceptance_pauses_then_retries() {
        let mut gate = DraftGate::default();
        gate.new_turn();
        gate.plain_step(0.030, 3);
        assert!(gate.draft_now());
        // Five accepted drafts plus the target token still cost more per token.
        for _ in 0..3 {
            gate.drafted_step(0.090, 6);
        }
        assert!(!gate.draft_now());
        for _ in 0..96 {
            gate.plain_step(0.010, 1);
        }
        assert!(gate.draft_now());
        for _ in 0..12 {
            gate.drafted_step(0.030, 6);
        }
        assert!(gate.draft_now());
    }
}
