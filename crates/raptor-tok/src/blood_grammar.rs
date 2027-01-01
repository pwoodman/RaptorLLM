//! Blood borrows the tokenizer byte table and parser stack synchronously.
//! Zero is the initial JSON lexical state. A rejected byte leaves both intact.
use super::{JsonGrammar, ThinkingGovernor, Tokenizer};
use raptor_blood::checked;

#[repr(C)]
#[derive(Clone, Default)]
pub(super) struct Reasoning {
    used: usize,
    seen: usize,
    pending: usize,
    pub(super) active: bool,
}

unsafe extern "C" {
    fn raptor_reasoning_observe(
        r: &mut Reasoning,
        open: *const u32,
        n: usize,
        recent: *mut u32,
        size: usize,
        tok: u32,
        close: u32,
        alternate: u64,
    );
    fn raptor_reasoning_next(r: &mut Reasoning, transition: *const u32, size: usize, limit: usize) -> u64;
    fn raptor_json_complete(state: u64, depth: usize) -> bool;
    fn raptor_json_byte(state: u64, stack: *mut u8, size: usize, depth: &mut usize, object: bool, byte: u8) -> u64;
    fn raptor_json_mask(
        state: u64,
        stack: *const u8,
        depth: usize,
        object: bool,
        data: *const u8,
        len: usize,
        offsets: *const u32,
        count: usize,
        bits: *mut u64,
        words: usize,
    ) -> bool;
    pub(super) fn raptor_mask(logits: *mut f32, n: usize, bits: *const u64, words: usize);
}

impl ThinkingGovernor {
    pub fn observe(&mut self, tok: u32) {
        unsafe {
            raptor_reasoning_observe(
                &mut self.reasoning,
                self.open.as_ptr(),
                self.open.len(),
                self.recent.as_mut_ptr(),
                self.recent.len(),
                tok,
                self.transition[0],
                self.alternate_end.map_or(u64::MAX, u64::from),
            )
        };
        raptor_blood::check_trap();
    }
    pub fn forced_next(&mut self) -> Option<u32> {
        let token = checked(unsafe {
            raptor_reasoning_next(
                &mut self.reasoning,
                self.transition.as_ptr(),
                self.transition.len(),
                self.max_tokens,
            )
        });
        u32::try_from(token).ok()
    }
    pub fn in_thinking(&self) -> bool {
        self.reasoning.active
    }
}

impl JsonGrammar {
    pub fn is_complete(&self) -> bool {
        checked(unsafe { raptor_json_complete(self.state, self.stack.len()) })
    }

    pub fn feed_byte(&mut self, b: u8) -> bool {
        let mut depth = self.stack.len();
        self.stack.push(0);
        let state = checked(unsafe {
            raptor_json_byte(
                self.state,
                self.stack.as_mut_ptr(),
                self.stack.len(),
                &mut depth,
                self.top_object,
                b,
            )
        });
        self.stack.truncate(depth);
        if state == u64::MAX {
            return false;
        }
        self.state = state;
        true
    }

    pub(crate) fn build_mask(&self, tok: &Tokenizer, n: usize) -> Vec<u64> {
        let (data, offs) = tok.token_bytes_table();
        let mut bits = vec![0; n.div_ceil(64)];
        assert!(
            checked(unsafe {
                raptor_json_mask(
                    self.state,
                    self.stack.as_ptr(),
                    self.stack.len(),
                    self.top_object,
                    data.as_ptr(),
                    data.len(),
                    offs.as_ptr(),
                    offs.len().min(n.saturating_add(1)),
                    bits.as_mut_ptr(),
                    bits.len(),
                )
            }),
            "invalid tokenizer byte offsets"
        );
        let complete = self.is_complete();
        for id in tok.eog_ids() {
            let i = id as usize;
            if i < n {
                let bit = 1u64 << (i & 63);
                if complete {
                    bits[i >> 6] |= bit;
                } else {
                    bits[i >> 6] &= !bit;
                }
            }
        }
        bits
    }
}
