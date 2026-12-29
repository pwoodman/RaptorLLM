//! JSON mode: masks the tokens that would break the grammar.

use super::*;

/// JSON-mode grammar that only starts after the reasoning block: when the prompt ends inside an
/// open `<think>` (templates that open it for the model), the model must be free to think and
/// to emit `</think>`; the JSON constraint applies to the answer after it.
#[derive(Clone)]
enum JsonG {
    Free(JsonGrammar),
    Schema(raptor_tok::SchemaGrammar),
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

#[derive(Clone)]
pub(super) struct JsonGate {
    g: JsonG,
    /// `</think>` id while the generation is still inside the reasoning block.
    wait_close: Option<u32>,
}

impl JsonGate {
    pub(super) fn new(prompt_in_think: bool, think_close: Option<u32>, schema: Option<&serde_json::Value>) -> Self {
        let g = match schema.map(raptor_tok::SchemaGrammar::new) {
            Some(Ok(g)) => JsonG::Schema(g),
            Some(Err(e)) => {
                eprintln!("raptor: json_schema not enforced ({e}); constraining to a JSON object");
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

    /// Masks for each accepted draft position and the following correction/bonus row.
    /// A set bit permits a token. An open reasoning block requires ordinary decoding.
    pub(super) fn draft_masks(&self, tok: &Tokenizer, ids: &[u32], vocab_size: usize) -> Option<(usize, Vec<Vec<u64>>)> {
        if self.wait_close.is_some() {
            return None;
        }
        let mut state = self.clone();
        let mut masks = Vec::with_capacity(ids.len() + 1);
        let mut accepted = 0;
        for position in 0..=ids.len() {
            let mut logits = vec![0.0; vocab_size];
            state.mask_logits(tok, &mut logits);
            let mut bits = vec![0u64; vocab_size.div_ceil(64)];
            for (i, value) in logits.iter().enumerate() {
                if *value != f32::NEG_INFINITY {
                    bits[i / 64] |= 1u64 << (i % 64);
                }
            }
            let allowed = position < ids.len()
                && (ids[position] as usize) < vocab_size
                && !tok.is_eog(ids[position])
                && bits[ids[position] as usize / 64] & (1u64 << (ids[position] as usize % 64)) != 0;
            masks.push(bits);
            if !allowed {
                break;
            }
            let id = ids[position];
            state.observe(id, tok.token_bytes_ref(id));
            accepted += 1;
        }
        Some((accepted, masks))
    }

    #[cfg(test)]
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

    fn tokenizer() -> Tokenizer {
        fn string(out: &mut Vec<u8>, value: &str) {
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        string(&mut bytes, "tokenizer.ggml.model");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        string(&mut bytes, "llama");
        string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        let tokens = ["{", "}", "\"ok\"", ":", "true", "false", "]", ""];
        bytes.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for token in tokens {
            string(&mut bytes, token);
        }
        string(&mut bytes, "tokenizer.ggml.eos_token_id");
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "raptor-grammar-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        let gguf = raptor_gguf::GgufFile::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        drop(gguf);
        std::fs::remove_file(path).unwrap();
        tok
    }

    #[test]
    fn draft_masks_match_serial_rows_without_advancing_live_gate() {
        let tok = tokenizer();
        let schema = serde_json::json!({
            "type":"object", "properties":{"ok":{"type":"boolean"}}, "required":["ok"]
        });
        for constraint in [None, Some(&schema)] {
            let gate = JsonGate::new(false, None, constraint);
            let ids = [0, 2, 3, 4, 1, 6];
            let (count, masks) = gate.draft_masks(&tok, &ids, 8).unwrap();
            assert_eq!(count, 5);
            assert_eq!(masks.len(), 6);
            let mut serial = gate.clone();
            for position in 0..=count {
                let mut logits = vec![0.0; 8];
                serial.mask_logits(&tok, &mut logits);
                for (id, value) in logits.iter().enumerate() {
                    assert_eq!(masks[position][id / 64] & (1 << (id % 64)) != 0, value.is_finite());
                }
                if position < count {
                    serial.observe(ids[position], tok.token_bytes_ref(ids[position]));
                }
            }
            assert_ne!(masks[0], masks[count]);
            assert_eq!(gate.draft_masks(&tok, &ids, 8).unwrap(), (count, masks));
            assert!(JsonGate::new(true, Some(6), constraint).draft_masks(&tok, &ids, 8).is_none());
            assert_eq!(gate.draft_masks(&tok, &[7], 8).unwrap().0, 0);
        }
    }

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
