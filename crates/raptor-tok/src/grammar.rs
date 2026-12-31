use crate::tokenizer::Tokenizer;

#[cfg(feature = "blood")]
#[path = "blood_grammar.rs"]
mod blood;
#[cfg(feature = "blood")]
type Frame = u8;
#[cfg(feature = "blood")]
type State = u64;

/// A cumulative reasoning budget for a reply, including models whose reasoning
/// and answer are separate messages. Forced transitions are decoded normally so
/// the KV cache, stream, logprobs and total output count stay consistent.
#[derive(Clone)]
pub struct ThinkingGovernor {
    #[cfg(feature = "blood")]
    reasoning: blood::Reasoning,
    open: Vec<u32>,
    recent: Vec<u32>,
    transition: Vec<u32>,
    #[cfg(not(feature = "blood"))]
    pending: std::ops::Range<usize>,
    alternate_end: Option<u32>,
    max_tokens: usize,
    #[cfg(not(feature = "blood"))]
    in_thinking: bool,
    #[cfg(not(feature = "blood"))]
    used: usize,
}

impl ThinkingGovernor {
    pub fn new(think_open: u32, think_close: u32, max_reasoning_tokens: usize) -> Self {
        Self::sequence(vec![think_open], vec![think_close], max_reasoning_tokens)
    }

    fn sequence(open: Vec<u32>, transition: Vec<u32>, max_tokens: usize) -> Self {
        Self {
            #[cfg(not(feature = "blood"))]
            recent: Vec::with_capacity(open.len()),
            #[cfg(feature = "blood")]
            recent: vec![0; open.len()],
            #[cfg(feature = "blood")]
            reasoning: Default::default(),
            open,
            transition,
            #[cfg(not(feature = "blood"))]
            pending: 0..0,
            alternate_end: None,
            max_tokens,
            #[cfg(not(feature = "blood"))]
            in_thinking: false,
            #[cfg(not(feature = "blood"))]
            used: 0,
        }
    }

    pub fn for_model(tok: &Tokenizer, prompt: &[u32], max: usize) -> Option<Self> {
        let template = tok.chat_template().unwrap_or_default();
        let (open, transition) = if template.contains("reasoning_effort_map") && template.contains("<|start|>assistant to=") {
            (" to=self<|message|>", "<|eom|><|start|>assistant to=user<|message|>")
        } else if tok.token_id("<|return|>").is_some() && tok.token_id("<|channel|>").is_some() {
            (
                "<|channel|>analysis<|message|>",
                "<|end|><|start|>assistant<|channel|>final<|message|>",
            )
        } else {
            let (open, close) = [
                ("<|content_thinking|>", "<|content_text|>"),
                ("<|channel>", "<channel|>"),
                ("[THINK]", "[/THINK]"),
                ("<think>", "</think>"),
            ]
            .into_iter()
            .find(|(a, b)| tok.token_id(a).is_some() && tok.token_id(b).is_some())?;
            let a = tok.token_id(open)?;
            let b = tok.token_id(close)?;
            if tok.is_eog(b) {
                return None;
            }
            let mut gov = Self::new(a, b, max);
            if open == "<|content_thinking|>" {
                gov.alternate_end = tok.token_id("<|end_message|>");
            }
            let active = prompt.iter().rev().find(|&&t| t == a || t == b || Some(t) == gov.alternate_end) == Some(&a);
            return Some(gov.starting_in_thinking(active));
        };
        // Refuse a transition that this tokenizer cannot represent faithfully.
        let ids = tok.encode(transition, false, true);
        let prefix = tok.encode(open, false, true);
        if ids.is_empty()
            || prefix.is_empty()
            || tok.decode(&ids) != transition
            || tok.decode(&prefix) != open
            || ids.iter().any(|&t| tok.is_eog(t))
        {
            return None;
        }
        let opened = prompt.ends_with(&prefix);
        Some(Self::sequence(prefix, ids, max).starting_in_thinking(opened))
    }

    pub fn starting_in_thinking(mut self, in_thinking: bool) -> Self {
        #[cfg(not(feature = "blood"))]
        {
            self.in_thinking = in_thinking;
        }
        #[cfg(feature = "blood")]
        {
            self.reasoning.active = in_thinking;
        }
        self
    }

    #[cfg(not(feature = "blood"))]
    pub fn observe(&mut self, tok: u32) {
        if tok == self.transition[0] || self.alternate_end == Some(tok) {
            self.in_thinking = false;
            self.recent.clear();
        } else if self.in_thinking {
            self.used += 1;
        } else {
            if self.recent.len() == self.open.len() {
                self.recent.remove(0);
            }
            self.recent.push(tok);
            if self.recent == self.open {
                self.in_thinking = true;
                self.recent.clear();
            }
        }
    }

    #[cfg(not(feature = "blood"))]
    pub fn forced_next(&mut self) -> Option<u32> {
        if self.in_thinking && self.max_tokens > 0 && self.used >= self.max_tokens {
            self.in_thinking = false;
            self.pending = 0..self.transition.len();
        }
        self.pending.next().map(|i| self.transition[i])
    }

    #[cfg(not(feature = "blood"))]
    pub fn in_thinking(&self) -> bool {
        self.in_thinking
    }
}

#[test]
fn reasoning_transition_is_complete_and_only_for_analysis() {
    let mut g = ThinkingGovernor::sequence(vec![1, 2, 3], vec![4, 5, 6], 2);
    for t in [9, 2, 3, 1, 2, 3, 7, 4, 1, 2, 3, 8] {
        assert_eq!(g.forced_next(), None);
        g.observe(t);
    }
    for t in [4, 5, 6] {
        assert_eq!(g.forced_next(), Some(t));
        g.observe(t);
    }
    assert_eq!(g.forced_next(), None);
    assert!(!g.in_thinking());
}

#[test]
fn reasoning_probe_clone_does_not_advance_live_governor() {
    let mut live = ThinkingGovernor::sequence(vec![1, 2], vec![4, 5], 2).starting_in_thinking(true);
    live.observe(9);
    let mut trial = live.clone();
    assert_eq!(trial.forced_next(), None);
    trial.observe(10);
    assert_eq!(trial.forced_next(), Some(4));
    assert_eq!(trial.forced_next(), Some(5));
    assert_eq!(live.forced_next(), None);
    live.observe(10);
    assert_eq!(live.forced_next(), Some(4));
    let mut pending_trial = live.clone();
    assert_eq!(pending_trial.forced_next(), Some(5));
    assert_eq!(live.forced_next(), Some(5));
}

/// Pushdown byte automaton validating JSON syntax (RFC 8259).
#[derive(Debug)]
pub struct JsonGrammar {
    stack: Vec<Frame>,
    state: State,
    /// Last vocabulary mask (bit set = token allowed) and the exact grammar state it was built
    /// for: inside strings / numbers consecutive tokens usually see the same state, so masking is
    /// a bitset apply instead of stepping every token's bytes.
    mask_cache: std::cell::RefCell<Vec<MaskCache>>,
    /// The document must be an object (OpenAI `json_object` mode); otherwise any JSON value.
    top_object: bool,
}

impl Clone for JsonGrammar {
    /// Clones the parser state only: the mask cache (~1 MB at a 248k vocabulary) is a pure accelerator
    /// and rebuilds on demand, so copying it for every request would be wasted work.
    fn clone(&self) -> Self {
        Self {
            stack: self.stack.clone(),
            state: self.state,
            mask_cache: std::cell::RefCell::new(Vec::new()),
            top_object: self.top_object,
        }
    }
}

/// Masks kept per grammar: JSON output keeps returning to the same few structural states
/// (after a value, expecting a key, ...), which all missed a single-entry cache (1-3 ms to rebuild
/// at a 248k vocabulary vs 0.24 ms to apply). ~31 KB each at that vocabulary size.
const MASK_CACHE_ENTRIES: usize = 32;

#[derive(Debug, Clone)]
struct MaskCache {
    stack: Vec<Frame>,
    state: State,
    top_object: bool,
    tokenizer_id: u64,
    vocab_size: usize,
    bits: Vec<u64>,
}

#[cfg(not(feature = "blood"))]
/// Deepest bracket nesting `json_object` mode accepts (stack frames; an object level briefly holds two).
const MAX_STACK: usize = 128;

#[cfg(not(feature = "blood"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Frame {
    ObjectKeyOrEnd,
    ObjectKeyOnly,
    ObjectColon,
    ObjectCommaOrEnd,
    ArrayValueOrEnd,
    ArrayCommaOrEnd,
}

#[cfg(not(feature = "blood"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    ExpectValue,
    /// `cont`: UTF-8 continuation bytes still expected, the next one in `lo..=hi` (rejects
    /// malformed, overlong and surrogate sequences).
    InString {
        for_key: bool,
        escape: bool,
        hex_rem: u8,
        cont: u8,
        lo: u8,
        hi: u8,
    },
    /// `lead_zero`: the integer part is exactly "0" so far (no further digit allowed).
    InNumber {
        need_digit: bool,
        seen_dot: bool,
        seen_exp: bool,
        exp_sign_ok: bool,
        lead_zero: bool,
    },
    InLiteral(&'static [u8], usize),
    AfterValue,
}

impl Default for JsonGrammar {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammar {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            #[cfg(feature = "blood")]
            state: 0,
            #[cfg(not(feature = "blood"))]
            state: State::ExpectValue,
            mask_cache: Default::default(),
            top_object: false,
        }
    }

    /// Grammar whose document must be a JSON object (OpenAI `json_object` mode): otherwise a
    /// model may answer with a bare number or string, which is valid JSON but not what clients
    /// parse.
    pub fn new_object() -> Self {
        Self {
            top_object: true,
            ..Self::new()
        }
    }

    #[cfg(not(feature = "blood"))]
    pub fn is_complete(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        matches!(self.state, State::AfterValue | State::InNumber { need_digit: false, .. })
    }

    #[cfg(not(feature = "blood"))]
    pub fn feed_byte(&mut self, b: u8) -> bool {
        // Roll back on rejection in O(1) without cloning `self.stack` (`step` performs at most
        // one push, pop, or top-element overwrite).
        let saved_len = self.stack.len();
        let saved_top = self.stack.last().copied();
        let saved_state = self.state;
        if self.step(b) {
            true
        } else {
            self.state = saved_state;
            self.stack.truncate(saved_len);
            if self.stack.len() < saved_len {
                if let Some(top) = saved_top {
                    self.stack.push(top);
                }
            } else if let (Some(slot), Some(top)) = (self.stack.last_mut(), saved_top) {
                *slot = top;
            }
            false
        }
    }

    #[cfg(not(feature = "blood"))]
    fn step(&mut self, b: u8) -> bool {
        match self.state {
            State::InString {
                for_key,
                escape,
                hex_rem,
                cont,
                lo,
                hi,
            } => {
                if cont > 0 {
                    if b < lo || b > hi {
                        return false;
                    }
                    self.state = State::InString {
                        for_key,
                        escape: false,
                        hex_rem: 0,
                        cont: cont - 1,
                        lo: 0x80,
                        hi: 0xBF,
                    };
                    return true;
                }
                if hex_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    self.state = State::InString {
                        for_key,
                        escape: false,
                        hex_rem: hex_rem - 1,
                        cont: 0,
                        lo: 0x80,
                        hi: 0xBF,
                    };
                    return true;
                }
                if escape {
                    if b == b'u' {
                        self.state = State::InString {
                            for_key,
                            escape: false,
                            hex_rem: 4,
                            cont: 0,
                            lo: 0x80,
                            hi: 0xBF,
                        };
                        return true;
                    }
                    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        self.state = State::InString {
                            for_key,
                            escape: false,
                            hex_rem: 0,
                            cont: 0,
                            lo: 0x80,
                            hi: 0xBF,
                        };
                        return true;
                    }
                    return false;
                }
                if b == b'\\' {
                    self.state = State::InString {
                        for_key,
                        escape: true,
                        hex_rem: 0,
                        cont: 0,
                        lo: 0x80,
                        hi: 0xBF,
                    };
                    return true;
                }
                if b == b'"' {
                    if for_key {
                        self.stack.push(Frame::ObjectColon);
                        self.state = State::AfterValue;
                    } else {
                        self.state = State::AfterValue;
                    }
                    return true;
                }
                if b < 0x80 {
                    return b >= 0x20;
                }
                // UTF-8 lead byte: number of continuation bytes and the range of the first one.
                let (n, lo, hi) = match b {
                    0xC2..=0xDF => (1, 0x80, 0xBF),
                    0xE0 => (2, 0xA0, 0xBF),
                    0xED => (2, 0x80, 0x9F),
                    0xE1..=0xEF => (2, 0x80, 0xBF),
                    0xF0 => (3, 0x90, 0xBF),
                    0xF1..=0xF3 => (3, 0x80, 0xBF),
                    0xF4 => (3, 0x80, 0x8F),
                    _ => return false,
                };
                self.state = State::InString {
                    for_key,
                    escape: false,
                    hex_rem: 0,
                    cont: n,
                    lo,
                    hi,
                };
                true
            }
            State::InLiteral(lit, idx) => {
                if b != lit[idx] {
                    return false;
                }
                if idx + 1 == lit.len() {
                    self.state = State::AfterValue;
                } else {
                    self.state = State::InLiteral(lit, idx + 1);
                }
                true
            }
            State::InNumber {
                need_digit,
                seen_dot,
                seen_exp,
                exp_sign_ok,
                lead_zero,
            } => {
                if b.is_ascii_digit() {
                    if lead_zero {
                        return false; // no leading zeros ("01")
                    }
                    // First integer digit (after '-'): a '0' must stand alone.
                    let first_int = need_digit && !seen_dot && !seen_exp;
                    self.state = State::InNumber {
                        need_digit: false,
                        seen_dot,
                        seen_exp,
                        exp_sign_ok: false,
                        lead_zero: first_int && b == b'0',
                    };
                    return true;
                }
                if !need_digit && !seen_dot && !seen_exp && b == b'.' {
                    self.state = State::InNumber {
                        need_digit: true,
                        seen_dot: true,
                        seen_exp: false,
                        exp_sign_ok: false,
                        lead_zero: false,
                    };
                    return true;
                }
                if !need_digit && !seen_exp && (b == b'e' || b == b'E') {
                    self.state = State::InNumber {
                        need_digit: true,
                        seen_dot,
                        seen_exp: true,
                        exp_sign_ok: true,
                        lead_zero: false,
                    };
                    return true;
                }
                if exp_sign_ok && (b == b'+' || b == b'-') {
                    self.state = State::InNumber {
                        need_digit: true,
                        seen_dot,
                        seen_exp,
                        exp_sign_ok: false,
                        lead_zero: false,
                    };
                    return true;
                }
                if need_digit {
                    return false;
                }
                // Number ended; transition to AfterValue and re-process `b`
                self.state = State::AfterValue;
                self.step(b)
            }
            State::ExpectValue => {
                if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                    return true;
                }
                if self.top_object && self.stack.is_empty() && b != b'{' {
                    return false;
                }
                if let Some(&Frame::ArrayValueOrEnd) = self.stack.last() {
                    if b == b']' {
                        self.stack.pop();
                        self.state = State::AfterValue;
                        return true;
                    }
                    *self.stack.last_mut().unwrap() = Frame::ArrayCommaOrEnd;
                }
                match b {
                    // Nesting is capped: every step's token mask is keyed on (and rebuilt with copies of) the stack, so
                    // a reply that keeps opening brackets would make each step slower, under the engine lock.
                    b'{' | b'[' if self.stack.len() >= MAX_STACK => false,
                    b'{' => {
                        self.stack.push(Frame::ObjectKeyOrEnd);
                        self.state = State::AfterValue;
                        true
                    }
                    b'[' => {
                        self.stack.push(Frame::ArrayValueOrEnd);
                        self.state = State::ExpectValue;
                        true
                    }
                    b'"' => {
                        self.state = State::InString {
                            for_key: false,
                            escape: false,
                            hex_rem: 0,
                            cont: 0,
                            lo: 0x80,
                            hi: 0xBF,
                        };
                        true
                    }
                    b'-' => {
                        self.state = State::InNumber {
                            need_digit: true,
                            seen_dot: false,
                            seen_exp: false,
                            exp_sign_ok: false,
                            lead_zero: false,
                        };
                        true
                    }
                    b'0'..=b'9' => {
                        self.state = State::InNumber {
                            need_digit: false,
                            seen_dot: false,
                            seen_exp: false,
                            exp_sign_ok: false,
                            lead_zero: b == b'0',
                        };
                        true
                    }
                    b't' => {
                        self.state = State::InLiteral(b"true", 1);
                        true
                    }
                    b'f' => {
                        self.state = State::InLiteral(b"false", 1);
                        true
                    }
                    b'n' => {
                        self.state = State::InLiteral(b"null", 1);
                        true
                    }
                    _ => false,
                }
            }
            State::AfterValue => {
                if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                    return true;
                }
                match self.stack.last().copied() {
                    None => false, // trailing non-whitespace garbage
                    Some(Frame::ObjectKeyOrEnd) => {
                        if b == b'}' {
                            self.stack.pop();
                            self.state = State::AfterValue;
                            true
                        } else if b == b'"' {
                            *self.stack.last_mut().unwrap() = Frame::ObjectCommaOrEnd;
                            self.state = State::InString {
                                for_key: true,
                                escape: false,
                                hex_rem: 0,
                                cont: 0,
                                lo: 0x80,
                                hi: 0xBF,
                            };
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ObjectKeyOnly) => {
                        if b == b'"' {
                            *self.stack.last_mut().unwrap() = Frame::ObjectCommaOrEnd;
                            self.state = State::InString {
                                for_key: true,
                                escape: false,
                                hex_rem: 0,
                                cont: 0,
                                lo: 0x80,
                                hi: 0xBF,
                            };
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ObjectColon) => {
                        if b == b':' {
                            self.stack.pop();
                            self.state = State::ExpectValue;
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ObjectCommaOrEnd) => {
                        if b == b'}' {
                            self.stack.pop();
                            self.state = State::AfterValue;
                            true
                        } else if b == b',' {
                            *self.stack.last_mut().unwrap() = Frame::ObjectKeyOnly;
                            self.state = State::AfterValue;
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ArrayCommaOrEnd) => {
                        if b == b']' {
                            self.stack.pop();
                            self.state = State::AfterValue;
                            true
                        } else if b == b',' {
                            self.state = State::ExpectValue;
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ArrayValueOrEnd) => false,
                }
            }
        }
    }

    pub fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        let n = logits.len();
        let mut cache = self.mask_cache.borrow_mut();
        match cache.iter().position(|c| {
            c.state == self.state
                && c.stack == self.stack
                && c.top_object == self.top_object
                && c.tokenizer_id == tok.cache_id()
                && c.vocab_size == n
        }) {
            Some(0) => {}
            Some(i) => {
                let e = cache.remove(i);
                cache.insert(0, e);
            }
            None => {
                let e = MaskCache {
                    stack: self.stack.clone(),
                    state: self.state,
                    top_object: self.top_object,
                    tokenizer_id: tok.cache_id(),
                    vocab_size: n,
                    bits: self.build_mask(tok, n),
                };
                cache.insert(0, e);
                cache.truncate(MASK_CACHE_ENTRIES);
            }
        }
        let bits = &cache[0].bits;
        #[cfg(feature = "blood")]
        {
            unsafe { blood::raptor_mask(logits.as_mut_ptr(), n, bits.as_ptr(), bits.len()) };
            raptor_blood::check_trap();
        }
        #[cfg(not(feature = "blood"))]
        for (wi, &word) in bits.iter().enumerate() {
            let base = wi << 6;
            if word == u64::MAX {
                continue;
            }
            let end = (base + 64).min(n);
            if word == 0 {
                logits[base..end].fill(f32::NEG_INFINITY);
                continue;
            }
            let mut inv = !word;
            while inv != 0 {
                let b = inv.trailing_zeros() as usize;
                let idx = base + b;
                if idx >= end {
                    break;
                }
                logits[idx] = f32::NEG_INFINITY;
                inv &= inv - 1;
            }
        }
    }

    /// Allowed-token bitset for the current state over a vocabulary of `n` ids.
    #[cfg(not(feature = "blood"))]
    pub(crate) fn build_mask(&self, tok: &Tokenizer, n: usize) -> Vec<u64> {
        let mut bits = vec![0u64; n.div_ceil(64)];
        let complete = self.is_complete();
        let mut g = JsonGrammar {
            stack: Vec::with_capacity(self.stack.len() + 8),
            state: self.state,
            mask_cache: Default::default(),
            top_object: self.top_object,
        };
        let reset = |g: &mut JsonGrammar| {
            g.stack.clear();
            g.stack.extend_from_slice(&self.stack);
            g.state = self.state;
        };
        // First bytes the current state accepts: most tokens fail on their first byte outside
        // strings, which is then one table lookup instead of a state reset + step.
        let mut first_ok = [false; 256];
        for (b, ok) in first_ok.iter_mut().enumerate() {
            reset(&mut g);
            *ok = g.step(b as u8);
        }
        // Inside a string (no pending escape or UTF-8 sequence) an ASCII byte >= 0x20 other than '"'
        // and '\\' is accepted and leaves the state unchanged, so such tokens need no stepping.
        let plain_string = matches!(
            self.state,
            State::InString {
                escape: false,
                hex_rem: 0,
                cont: 0,
                ..
            }
        );
        // JSON whitespace that leaves the state unchanged here (between values), OR transitions
        // `InNumber { need_digit: false, .. }` into `AfterValue`: either way, leading whitespace
        // can be skipped and the first non-whitespace byte tested in O(1) (~40% of BPE tokens
        // start with ' ').
        let mut ws_noop = [false; 256];
        let mut has_ws_noop = false;
        for b in *b" \t\n\r" {
            reset(&mut g);
            if g.step(b) && g.state == self.state && g.stack == self.stack {
                ws_noop[b as usize] = true;
                has_ws_noop = true;
            }
        }
        let mut ws_to_after_ok = [false; 256];
        let mut has_ws_to_after = false;
        if !has_ws_noop && matches!(self.state, State::InNumber { need_digit: false, .. }) {
            has_ws_to_after = true;
            for (b, ok) in ws_to_after_ok.iter_mut().enumerate() {
                reset(&mut g);
                *ok = g.step(b' ') && g.step(b as u8);
            }
        }
        let (data, offs) = tok.token_bytes_table();
        let n_tab = n.min(offs.len().saturating_sub(1));
        if plain_string {
            // 0 = plain ASCII (>=0x20, not '"' or '\\'), 1 = non-ASCII (>=0x80), 2 = control/'"'/'\\'
            const PLAIN_CLASS: [u8; 256] = {
                let mut t = [0u8; 256];
                let mut b = 0usize;
                while b < 256 {
                    t[b] = if b < 0x20 || b == b'"' as usize || b == b'\\' as usize {
                        2
                    } else if b >= 0x80 {
                        1
                    } else {
                        0
                    };
                    b += 1;
                }
                t
            };
            // Inside a plain string (no pending escape / hex / UTF-8 continuation), any valid UTF-8
            // token without control chars (< 0x20), '"' or '\\' is accepted and leaves the state
            // unchanged — avoiding per-byte state-machine stepping on ~120k+ non-ASCII BPE tokens.
            for wi in 0..n_tab.div_ceil(64) {
                let base = wi << 6;
                let end = (base + 64).min(n_tab);
                let mut w = 0u64;
                for i in base..end {
                    let full = &data[offs[i] as usize..offs[i + 1] as usize];
                    let ok = if full.is_empty() || !first_ok[full[0] as usize] {
                        false
                    } else {
                        let mut cls = 0u8;
                        for &b in full {
                            cls |= PLAIN_CLASS[b as usize];
                        }
                        if cls == 0 || (cls == 1 && std::str::from_utf8(full).is_ok()) {
                            true
                        } else {
                            reset(&mut g);
                            full.iter().all(|&b| g.step(b))
                        }
                    };
                    if ok {
                        w |= 1u64 << (i & 63);
                    }
                }
                bits[wi] = w;
            }
        } else {
            for wi in 0..n_tab.div_ceil(64) {
                let base = wi << 6;
                let end = (base + 64).min(n_tab);
                let mut w = 0u64;
                for i in base..end {
                    let full = &data[offs[i] as usize..offs[i + 1] as usize];
                    if full.is_empty() {
                        continue;
                    }
                    let ok = if has_ws_noop {
                        let mut lead = 0usize;
                        while lead < full.len() && ws_noop[full[lead] as usize] {
                            lead += 1;
                        }
                        let bytes = &full[lead..];
                        if bytes.is_empty() {
                            true
                        } else if !first_ok[bytes[0] as usize] {
                            false
                        } else {
                            reset(&mut g);
                            bytes.iter().all(|&b| g.step(b))
                        }
                    } else if has_ws_to_after && matches!(full[0], b' ' | b'\t' | b'\n' | b'\r') {
                        let mut lead = 1usize;
                        while lead < full.len() && matches!(full[lead], b' ' | b'\t' | b'\n' | b'\r') {
                            lead += 1;
                        }
                        let bytes = &full[lead..];
                        if bytes.is_empty() {
                            true
                        } else if !ws_to_after_ok[bytes[0] as usize] {
                            false
                        } else {
                            reset(&mut g);
                            full.iter().all(|&b| g.step(b))
                        }
                    } else if !first_ok[full[0] as usize] {
                        false
                    } else {
                        reset(&mut g);
                        full.iter().all(|&b| g.step(b))
                    };
                    if ok {
                        w |= 1u64 << (i & 63);
                    }
                }
                bits[wi] = w;
            }
        }
        // End-of-generation tokens: allowed exactly when the document is complete (set once here
        // instead of a hash lookup per vocabulary entry).
        for id in tok.eog_ids() {
            let i = id as usize;
            if i < n {
                if complete {
                    bits[i >> 6] |= 1u64 << (i & 63);
                } else {
                    bits[i >> 6] &= !(1u64 << (i & 63));
                }
            }
        }
        bits
    }
}

#[cfg(test)]
mod tests {
    use crate::Tokenizer;

    fn mask(g: &super::JsonGrammar, tok: &Tokenizer, n: usize) -> Vec<bool> {
        let mut logits = vec![0.0; n];
        g.mask_logits(tok, &mut logits);
        logits.iter().map(|v| v.is_finite()).collect()
    }

    #[test]
    fn masks_follow_tokenizer_size_and_full_parser_state() {
        let a = Tokenizer::test_vocab(&["{", "]", "}", "true", "x"], &[4]);
        let b = Tokenizer::test_vocab(&["]", "{", "}", "true", "x"], &[3]);
        let mut g = super::JsonGrammar::new_object();
        assert_eq!(mask(&g, &a, 1), vec![true]);
        assert_eq!(mask(&g, &a, 2), vec![true, false]);
        assert_eq!(mask(&g, &b, 2), vec![false, true]);
        assert_eq!(mask(&g, &a, 2), vec![true, false]);
        assert!(g.feed_byte(b'{'));
        assert_eq!(mask(&g, &a, 3), vec![false, false, true]);
        assert!(g.feed_byte(b'}'));
        assert!(mask(&g, &a, 5)[4]);
        assert!(!mask(&g, &b, 5)[4]);
        assert!(mask(&g, &b, 5)[3]);

        let mut array = super::JsonGrammar::new();
        let mut object = super::JsonGrammar::new();
        assert!(b"[{}".iter().all(|&b| array.feed_byte(b)));
        assert!(b"{}".iter().all(|&b| object.feed_byte(b)));
        assert_eq!(array.state, object.state);
        assert_ne!(mask(&array, &a, 3), mask(&object, &a, 3));
    }

    #[test]
    fn token_masks_match_independent_serial_grammar() {
        let tok = Tokenizer::test_vocab(&["{", "}", "\"a\"", ":", "true", "]", " ", ""], &[7]);
        let mut g = super::JsonGrammar::new_object();
        for id in [0u32, 2, 3, 4, 1] {
            let actual = mask(&g, &tok, 8);
            for (candidate, &allowed) in actual.iter().enumerate() {
                let mut probe = g.clone();
                let bytes = tok.token_bytes_ref(candidate as u32);
                let expected = if tok.is_eog(candidate as u32) {
                    g.is_complete()
                } else {
                    !bytes.is_empty() && bytes.iter().all(|&b| probe.feed_byte(b))
                };
                assert_eq!(allowed, expected, "candidate {candidate}");
            }
            assert!(actual[id as usize]);
            assert!(tok.token_bytes_ref(id).iter().all(|&b| g.feed_byte(b)));
        }
        assert!(g.is_complete());
        assert!(mask(&g, &tok, 8)[7]);
    }

    #[test]
    fn object_mode_rejects_bare_values_at_top_level() {
        let feed = |g: &mut super::JsonGrammar, s: &str| s.bytes().all(|b| g.feed_byte(b));
        let mut g = super::JsonGrammar::new_object();
        assert!(!feed(&mut g, "1.1"), "a bare number is not an object");
        let mut g = super::JsonGrammar::new_object();
        assert!(!feed(&mut g, "[1]"));
        let mut g = super::JsonGrammar::new_object();
        assert!(feed(&mut g, "  {\"a\": [1, {\"b\": 2}], \"c\": \"d\"}") && g.is_complete());
        // Nested values may be anything; only the document itself must be an object.
        let mut g = super::JsonGrammar::new();
        assert!(feed(&mut g, "1.1"));
    }

    use super::JsonGrammar;

    fn accepts(doc: &[u8]) -> bool {
        let mut g = JsonGrammar::new();
        doc.iter().all(|&b| g.feed_byte(b)) && g.is_complete()
    }

    #[test]
    fn json_all_byte_probes_preserve_rejected_prefixes() {
        // Includes every branch of the UTF-8 lead-byte restrictions, nested
        // objects and arrays, escapes, incomplete exponents and literal tails.
        let doc = r#"{"s":"éࠀ한日퟿𐀀􏿽\"\\\/\b\f\n\r\t\u00a1","a":[0,-0.3E-2,42e+5,true,false,null,{}]}"#;
        for mut g in [JsonGrammar::new(), JsonGrammar::new_object()] {
            for pos in 0..=doc.len() {
                for byte in 0..=u8::MAX {
                    let mut probe = g.clone();
                    let accepted = probe.feed_byte(byte);
                    if !accepted {
                        assert_eq!(probe.state, g.state);
                        assert_eq!(probe.stack, g.stack);
                    }
                    let mut candidate = doc.as_bytes()[..pos].to_vec();
                    candidate.push(byte);
                    assert_eq!(
                        accepted && probe.is_complete(),
                        serde_json::from_slice::<serde_json::Value>(&candidate).is_ok_and(|v| !g.top_object || v.is_object()),
                        "position {pos}, byte {byte}"
                    );
                }
                if pos < doc.len() {
                    assert!(g.feed_byte(doc.as_bytes()[pos]), "position {pos}");
                }
            }
            assert!(g.is_complete());
        }
    }

    #[test]
    fn nesting_is_capped() {
        let deep = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert!(accepts(deep(100).as_bytes()));
        assert!(!accepts(deep(200).as_bytes()));
    }

    #[test]
    fn json_valid_documents() {
        for d in [
            &b"{\"a\": [1, -0.5, 0, -0, 10, 1e5, 2E-3, true, false, null], \"b\": {}}"[..],
            b"\"\\u00e9\\n\"",
            "\"caf\u{e9} \u{65e5}\u{672c} \u{1f600}\"".as_bytes(),
            b" \t\r\n[ ]",
        ] {
            assert!(accepts(d), "rejected {:?}", String::from_utf8_lossy(d));
        }
    }

    #[test]
    fn json_invalid_documents() {
        for d in [
            &b"01"[..],
            b"-01",
            b"[00]",
            b"\x0c{}",
            b"[1,\x0c2]",
            b"\"\xff\"",
            b"\"\xc0\xaf\"",     // overlong '/'
            b"\"\xed\xa0\x80\"", // UTF-16 surrogate
            b"\"\xe2\x82\"",     // truncated sequence
            b"\"\x80\"",         // stray continuation byte
        ] {
            assert!(!accepts(d), "accepted {:?}", d);
        }
    }
}
