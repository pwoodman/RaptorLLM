//! JSON mode: masks the tokens that would break the grammar.

use super::*;

/// JSON-mode grammar that only starts after the reasoning block: when the prompt ends inside an
/// open `<think>` (templates that open it for the model), the model must be free to think and
/// to emit `</think>`; the JSON constraint applies to the answer after it.
#[derive(Clone)]
enum JsonG {
    Free(JsonGrammar),
    Schema(ocak_tok::SchemaGrammar),
}

impl JsonG {
    fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        match self {
            JsonG::Free(g) => g.mask_logits(tok, logits),
            JsonG::Schema(g) => g.mask_logits(tok, logits),
        }
    }
    fn feed_byte(&mut self, b: u8) {
        match self {
            JsonG::Free(g) => {
                g.feed_byte(b);
            }
            JsonG::Schema(g) => {
                g.feed_byte(b);
            }
        }
    }
}

pub(super) struct JsonGate {
    g: JsonG,
    /// `</think>` id while the generation is still inside the reasoning block.
    wait_close: Option<u32>,
}

impl JsonGate {
    pub(super) fn new(prompt_in_think: bool, think_close: Option<u32>, schema: Option<&serde_json::Value>) -> Self {
        let g = match schema.map(ocak_tok::SchemaGrammar::new) {
            Some(Ok(g)) => JsonG::Schema(g),
            Some(Err(e)) => {
                eprintln!("ocak: json_schema not enforced ({e}); constraining to a JSON object");
                JsonG::Free(JsonGrammar::new_object())
            }
            None => JsonG::Free(JsonGrammar::new_object()),
        };
        Self {
            g,
            wait_close: think_close.filter(|_| prompt_in_think),
        }
    }

    pub(super) fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        if self.wait_close.is_none() {
            self.g.mask_logits(tok, logits);
        }
    }

    /// Probe only a disposable state. The live grammar advances on accepted tokens.
    pub(super) fn valid_prefix(&self, tok: &Tokenizer, ids: &[u32]) -> usize {
        if self.wait_close.is_some() {
            return 0;
        }
        self.probe(ids.iter().take_while(|&&id| !tok.is_eog(id)).map(|&id| tok.token_bytes_ref(id)))
    }

    fn probe<'a>(&self, pieces: impl Iterator<Item = &'a [u8]>) -> usize {
        let mut state = self.g.clone();
        pieces
            .take_while(|bytes| {
                !bytes.is_empty()
                    && bytes.iter().all(|&b| match &mut state {
                        JsonG::Free(g) => g.feed_byte(b),
                        JsonG::Schema(g) => g.feed_byte(b),
                    })
            })
            .count()
    }

    pub(super) fn observe(&mut self, id: u32, bytes: &[u8]) {
        match self.wait_close {
            Some(close) => {
                if id == close {
                    self.wait_close = None;
                }
            }
            None => {
                for &b in bytes {
                    self.g.feed_byte(b);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probing_never_advances_live_json_state() {
        let schema =
            serde_json::json!({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false});
        for constraint in [None, Some(&schema)] {
            let mut gate = JsonGate::new(false, None, constraint);
            let prefix = br#"{"ok":"#;
            let probes: [&[u8]; 3] = [prefix, b"true", b"]"];
            assert_eq!(gate.probe(probes.into_iter()), 2);
            assert_eq!(gate.probe(probes.into_iter()), 2);
            gate.observe(0, prefix);
            assert_eq!(gate.probe([&b"false}"[..]].into_iter()), 1);
        }
    }
}
