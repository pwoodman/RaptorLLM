//! Batch BPE over borrowed byte and rank tables. Only SentencePiece needs
//! a callback into the tokenizer's string dictionary to score a merged span.
use super::*;

#[derive(Default, Clone, Copy)]
#[repr(C)]
struct Symbol {
    id: u32,
    begin: u32,
    end: u32,
    prev: u32,
    next: u32,
    generation: u32,
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Pair {
    rank: u32,
    merged: u32,
    left: u32,
    right: u32,
    left_version: u32,
    right_version: u32,
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct MergeRule {
    key: u64,
    item: u64,
}

impl MergeRule {
    pub(super) fn new(left: u32, right: u32, rank: u32, id: u32) -> Self {
        Self {
            key: merge_key(left, right),
            item: merge_key(rank, id),
        }
    }
}

pub(super) fn build_rules(entries: &[MergeRule]) -> Vec<MergeRule> {
    if entries.is_empty() {
        return Vec::new();
    }
    let mut rules = vec![MergeRule::default(); (entries.len() + entries.len() / 2 + 1).next_power_of_two()];
    assert!(raptor_blood::checked(unsafe {
        raptor_merge_rules(entries.as_ptr(), entries.len(), rules.as_mut_ptr(), rules.len())
    }));
    rules
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Piece {
    end: usize,
    whole: u64,
}

#[derive(Default, Clone)]
#[repr(C)]
struct ScalarClass {
    end: usize,
    code: u32,
    flags: u32,
}

struct Vocabulary<'a> {
    tok: &'a Tokenizer,
    spm: Option<&'a str>,
}

unsafe extern "C" fn lookup(ctx: *const (), _left: u32, _right: u32, begin: u32, end: u32) -> u64 {
    // SAFETY: called synchronously with the opaque pointer passed to raptor_merge.
    let v = unsafe { &*ctx.cast::<Vocabulary<'_>>() };
    let entry = if let Some(text) = v.spm {
        text.get(begin as usize..end as usize)
            .and_then(|s| v.tok.tok_to_id.get(s))
            .map(|&id| {
                let bits = v.tok.scores.get(id as usize).copied().unwrap_or_default().to_bits();
                // Descending f32::total_cmp in an ascending unsigned heap.
                let rank = if bits >> 31 == 0 { !(bits ^ 0x80000000) } else { bits };
                (rank, id)
            })
    } else {
        None
    };
    entry.map_or(u64::MAX, |(rank, id)| merge_key(rank, id))
}

unsafe extern "C" {
    fn raptor_clean_prompt(
        text: *const u8,
        n: usize,
        clean: *mut u8,
        cap: usize,
        spans: *mut TextRange,
        ns: usize,
        count: &mut usize,
    ) -> usize;
    fn raptor_specials(
        text: *const u8,
        n: usize,
        spans: *const TextRange,
        ns: usize,
        tokens: *const Special,
        nt: usize,
        data: *const u8,
        nd: usize,
        buckets: *const usize,
        nb: usize,
        pos: &mut usize,
        lit: &mut usize,
        matches: *mut Special,
        cap: usize,
    ) -> usize;
    fn raptor_text_prefix(bytes: *const u8, n: usize) -> usize;
    fn raptor_ascii_bpe_pieces(
        text: *const u8,
        n: usize,
        mode: u32,
        chars: *mut ScalarClass,
        len: usize,
        pieces: *mut Piece,
        cap: usize,
    ) -> usize;
    fn raptor_emit_text(bytes: *const u8, n: usize, flush: bool, out: *mut u8, cap: usize, consumed: &mut usize) -> usize;
    fn raptor_merge_rules(entries: *const MergeRule, n: usize, rules: *mut MergeRule, cap: usize) -> bool;
    fn raptor_bpe_pieces(chars: *const ScalarClass, n: usize, mode: u32, pieces: *mut Piece, cap: usize) -> usize;
    fn raptor_metaspace(bytes: *const u8, n: usize, mode: u32, out: *mut u8, cap: usize) -> usize;
    fn raptor_unicode_ids(
        bytes: *const u8,
        n: usize,
        nodes: *const Symbol,
        k: usize,
        fallback: *const u32,
        nf: usize,
        out: *mut u32,
        cap: usize,
    ) -> usize;
    fn raptor_encode_bpe(
        bytes: *const u8,
        n: usize,
        pieces: *const Piece,
        np: usize,
        ids: *const u32,
        ni: usize,
        rules: *const MergeRule,
        nr: usize,
        nodes: *mut Symbol,
        nn: usize,
        heap: *mut Pair,
        nh: usize,
        out: *mut u32,
        cap: usize,
    ) -> usize;
    fn raptor_merge(
        fp: unsafe extern "C" fn(*const (), u32, u32, u32, u32) -> u64,
        ctx: *const (),
        rules: *const MergeRule,
        nr: usize,
        symbols: *mut Symbol,
        n: usize,
        heap: *mut Pair,
        cap: usize,
        spm: bool,
    ) -> usize;
}

#[derive(Default)]
struct Scratch {
    nodes: Vec<Symbol>,
    heap: Vec<Pair>,
    mapped: Vec<u8>,
}

impl Scratch {
    fn merge(&mut self, tok: &Tokenizer, spm: Option<&str>) {
        if self.nodes.len() < 2 || (spm.is_none() && tok.rules.is_empty()) {
            return;
        }
        let vocab = Vocabulary { tok, spm };
        let cap = self.nodes.len() * 2;
        if self.heap.len() < cap {
            self.heap.resize(cap, Pair::default());
        }
        let used = raptor_blood::checked(unsafe {
            raptor_merge(
                lookup,
                std::ptr::from_ref(&vocab).cast(),
                tok.rules.as_ptr(),
                tok.rules.len(),
                self.nodes.as_mut_ptr(),
                self.nodes.len(),
                self.heap.as_mut_ptr(),
                self.heap.len(),
                spm.is_some(),
            )
        });
        assert!((1..=self.nodes.len()).contains(&used));
        self.nodes.truncate(used);
    }
    fn unicode(&mut self, tok: &Tokenizer, raw: &str, spm: bool, first: bool, out: &mut Vec<u32>) {
        let mode = u32::from(first && tok.add_space_prefix) | (u32::from(tok.spm_prepend_first) << 1);
        self.mapped.resize(raw.len() * 3 + 3, 0);
        let n =
            raptor_blood::checked(unsafe { raptor_metaspace(raw.as_ptr(), raw.len(), mode, self.mapped.as_mut_ptr(), self.mapped.len()) });
        // Split the immutable text storage from the mutable heap and nodes.
        let mapped = std::mem::take(&mut self.mapped);
        let text = std::str::from_utf8(&mapped[..n]).expect("metaspace preserves UTF-8");
        self.nodes.clear();
        for (start, ch) in text.char_indices() {
            let end = start + ch.len_utf8();
            self.nodes.push(Symbol {
                id: tok.tok_to_id.get(&text[start..end]).copied().unwrap_or(u32::MAX),
                begin: start as u32,
                end: end as u32,
                ..Default::default()
            });
        }
        let start = out.len();
        out.resize(start + n, 0);
        self.merge(tok, spm.then_some(text));
        let used = raptor_blood::checked(unsafe {
            raptor_unicode_ids(
                text.as_ptr(),
                n,
                self.nodes.as_ptr(),
                self.nodes.len(),
                tok.fallback.as_ptr(),
                tok.fallback.len(),
                out[start..].as_mut_ptr(),
                n,
            )
        });
        assert!(used <= n);
        out.truncate(start + used);
        self.mapped = mapped;
    }
}

impl IncrementalDetokenizer {
    pub(super) fn emit(&mut self, bytes: &[u8], flush: bool) -> String {
        // Ordinary tokens can borrow the input directly. Only a partial
        // scalar must survive the call. Malformed text uses the repair buffer.
        if self.buf.is_empty() && !flush {
            let n = raptor_blood::checked(unsafe { raptor_text_prefix(bytes.as_ptr(), bytes.len()) });
            if n <= bytes.len() {
                self.buf.extend_from_slice(&bytes[n..]);
                return String::from_utf8(bytes[..n].to_vec()).expect("valid UTF-8 prefix");
            }
        }
        self.buf.extend_from_slice(bytes);
        if self.buf.is_empty() {
            return String::new();
        }
        let mut consumed = 0;
        let mut out = vec![0; 3 * self.buf.len()];
        let n = raptor_blood::checked(unsafe {
            raptor_emit_text(self.buf.as_ptr(), self.buf.len(), flush, out.as_mut_ptr(), out.len(), &mut consumed)
        });
        assert!(n <= out.len() && consumed <= self.buf.len() && self.buf.len() - consumed <= 3);
        self.buf.drain(..consumed);
        out.truncate(n);
        String::from_utf8(out).expect("Blood generated invalid UTF-8")
    }
}

fn split_bpe(text: &str, triples: bool, marks: bool, digits_first: bool, cased: Option<Cased>) -> Vec<Piece> {
    use unicode_general_category::{get_general_category, GeneralCategory as G};
    let mode = if let Some(config) = cased {
        let digits = match config.digits {
            Digits::One => 0,
            Digits::Left3 => 1,
            Digits::Right3 => 16,
        };
        4 | (u32::from(config.contractions) << 3) | digits
    } else {
        u32::from(triples) | (u32::from(digits_first) << 1)
    };
    if text.is_ascii() {
        let mut chars = vec![ScalarClass::default(); text.len()];
        let mut out = vec![Piece::default(); text.len()];
        let n = raptor_blood::checked(unsafe {
            raptor_ascii_bpe_pieces(
                text.as_ptr(),
                text.len(),
                mode,
                chars.as_mut_ptr(),
                chars.len(),
                out.as_mut_ptr(),
                out.len(),
            )
        });
        assert!(n <= out.len());
        out.truncate(n);
        return out;
    }
    let case_flags = |c: char| {
        let Some(config) = cased else {
            return 0;
        };
        if !is_letter(c, true) {
            return 0;
        }
        let upper = !c.is_ascii_lowercase() && (!config.real_case || get_general_category(c) != G::LowercaseLetter);
        let lower =
            !c.is_ascii_uppercase() && (!config.real_case || !matches!(get_general_category(c), G::UppercaseLetter | G::TitlecaseLetter));
        (u32::from(upper) << 4) | (u32::from(lower) << 5)
    };
    let chars: Vec<_> = text
        .char_indices()
        .map(|(i, c)| ScalarClass {
            end: i + c.len_utf8(),
            code: c as u32,
            flags: case_flags(c)
                | u32::from(is_letter(c, marks && cased.is_none()))
                | (u32::from(c.is_numeric()) << 1)
                | (u32::from(c.is_whitespace()) << 2)
                | (u32::from(matches!(c, '\r' | '\n')) << 3),
        })
        .collect();
    let mut out = vec![Piece::default(); chars.len()];
    let n = raptor_blood::checked(unsafe { raptor_bpe_pieces(chars.as_ptr(), chars.len(), mode, out.as_mut_ptr(), out.len()) });
    assert!(n <= out.len());
    out.truncate(n);
    out
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Special {
    start: usize,
    end: usize,
    id: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TextRange {
    start: usize,
    end: usize,
}

pub(super) struct SpecialIndex {
    buckets: [usize; 257],
    bytes: Vec<u8>,
    tokens: Vec<Special>,
}

impl SpecialIndex {
    pub(super) fn new(specials: &[(String, u32)]) -> Self {
        let mut buckets = [0; 257];
        let mut bytes = Vec::new();
        let mut tokens = Vec::with_capacity(specials.len());
        for (s, id) in specials {
            let start = bytes.len();
            bytes.extend_from_slice(s.as_bytes());
            buckets[1 + s.as_bytes()[0] as usize] += 1;
            tokens.push(Special {
                start,
                end: bytes.len(),
                id: u64::from(*id),
            });
        }
        for i in 1..buckets.len() {
            buckets[i] += buckets[i - 1];
        }
        tokens.sort_by_key(|t| bytes[t.start]);
        Self { buckets, bytes, tokens }
    }
}

impl Tokenizer {
    pub(super) fn encode_prompt(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            out.extend(self.bos);
        }
        if text.is_empty() {
            return out;
        }
        let mut spans = Vec::new();
        let mut clean;
        // A closing fence without an opening fence remains ordinary text.
        let text = if text.contains(LITERAL_OPEN) {
            clean = vec![0; text.len()];
            spans.resize(text.matches(LITERAL_OPEN).count(), TextRange::default());
            let mut count = 0;
            let n = raptor_blood::checked(unsafe {
                raptor_clean_prompt(
                    text.as_ptr(),
                    text.len(),
                    clean.as_mut_ptr(),
                    clean.len(),
                    spans.as_mut_ptr(),
                    spans.len(),
                    &mut count,
                )
            });
            assert!(count <= spans.len());
            spans.truncate(count);
            std::str::from_utf8(&clean[..n]).expect("fence removal preserves UTF-8")
        } else {
            text
        };
        let index = &self.special_index;
        if !parse_special || index.tokens.is_empty() {
            self.encode_fragment(text, true, &mut out);
            return out;
        }
        let (mut start, mut pos, mut lit) = (0, 0, 0);
        let mut hits = [Special::default(); 64];
        while pos < text.len() {
            let n = raptor_blood::checked(unsafe {
                raptor_specials(
                    text.as_ptr(),
                    text.len(),
                    spans.as_ptr(),
                    spans.len(),
                    index.tokens.as_ptr(),
                    index.tokens.len(),
                    index.bytes.as_ptr(),
                    index.bytes.len(),
                    index.buckets.as_ptr(),
                    index.buckets.len(),
                    &mut pos,
                    &mut lit,
                    hits.as_mut_ptr(),
                    hits.len(),
                )
            });
            for m in &hits[..n] {
                if m.start > start {
                    self.encode_fragment(&text[start..m.start], start == 0, &mut out);
                }
                out.push(m.id as u32);
                start = m.end;
            }
        }
        if start < text.len() {
            self.encode_fragment(&text[start..], start == 0, &mut out);
        }
        out
    }

    pub(super) fn encode_spm(&self, text: &str, is_first: bool, out: &mut Vec<u32>) {
        Scratch::default().unicode(self, text, true, is_first, out);
    }
    pub(super) fn encode_gemma4(&self, text: &str, out: &mut Vec<u32>) {
        let mut scratch = Scratch::default();
        let mut offset = 0;
        while offset < text.len() {
            let start = offset;
            let newline = text.as_bytes()[start] == b'\n';
            while offset < text.len() && (text.as_bytes()[offset] == b'\n') == newline {
                offset += 1;
            }
            let part = &text[start..offset];
            if newline {
                if let Some(&id) = self.tok_to_id.get(part) {
                    out.push(id);
                    continue;
                }
            }
            scratch.unicode(self, part, false, false, out);
        }
    }

    pub(super) fn encode_bpe(&self, text: &str, out: &mut Vec<u32>) {
        let composed: String;
        let text = if self.nfc && !unicode_normalization::is_nfc(text) {
            composed = text.nfc().collect();
            &composed
        } else {
            text
        };
        let custom = self.own_pre.map(|split| split(text));
        let mut pieces = if let Some(ranges) = custom {
            ranges.into_iter().map(|(_, end)| Piece { end, whole: u64::MAX }).collect()
        } else {
            split_bpe(text, self.llama3_pre, self.marks_are_letters, self.digits_first, self.cased)
        };
        let mut mapped = String::new();
        let mut begin = 0;
        let mut max_piece = 0;
        for piece in &mut pieces {
            let bytes = &text.as_bytes()[begin..piece.end];
            begin = piece.end;
            if self.ignore_merges && bytes.len() >= 2 {
                mapped.clear();
                let table = gpt2_byte_to_char_cached();
                mapped.extend(bytes.iter().map(|&b| table[b as usize]));
                if let Some(&id) = self.tok_to_id.get(mapped.as_str()) {
                    piece.whole = id as u64;
                    continue;
                }
            }
            max_piece = max_piece.max(bytes.len());
        }
        if self.rules.is_empty() {
            max_piece = 0;
        }
        let mut nodes = vec![Symbol::default(); max_piece];
        let mut heap = vec![Pair::default(); max_piece * 2];
        let start = out.len();
        out.resize(start + text.len(), 0);
        let used = raptor_blood::checked(unsafe {
            raptor_encode_bpe(
                text.as_ptr(),
                text.len(),
                pieces.as_ptr(),
                pieces.len(),
                self.byte_char_ids.as_ptr(),
                self.byte_char_ids.len(),
                self.rules.as_ptr(),
                self.rules.len(),
                nodes.as_mut_ptr(),
                nodes.len(),
                heap.as_mut_ptr(),
                heap.len(),
                out[start..].as_mut_ptr(),
                text.len(),
            )
        });
        assert!(used <= text.len());
        out.truncate(start + used);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merges_agree_on_overlaps_unknowns_and_multibyte_symbols() {
        let mut t = Tokenizer::test_vocab(&["a", "b", "ab", "ba", "aba", "aa", "aaa", "?", "?a", "?", "?a", "\n", "\n\n"], &[]);
        for b in 0..=255u8 {
            let ch = gpt2_byte_to_char_cached()[b as usize];
            t.byte_char_ids[b as usize] = t.tok_to_id.get(&ch.to_string()).copied().unwrap_or(u32::MAX);
        }
        for (rank, (l, r, m)) in [(0, 1, 2), (1, 0, 3), (2, 0, 4), (0, 0, 5), (5, 0, 6), (7, 0, 8), (9, 0, 10)]
            .into_iter()
            .enumerate()
        {
            t.merge_ranks.insert(merge_key(l, r), (rank as u32, m));
            t.scores[m as usize] = 3.0 - rank as f32;
        }
        t.rules = build_rules(
            &t.merge_ranks
                .iter()
                .map(|(&key, &(r, id))| MergeRule {
                    key,
                    item: merge_key(r, id),
                })
                .collect::<Vec<_>>(),
        );
        for s in [
            "",
            "a",
            "aba",
            "ababa",
            "aaabaa",
            "a\u{0301}",
            "?a  ab\n\n?a",
            "?",
            " a\nb",
            &"aba".repeat(320),
        ] {
            for (reference, blood) in [
                (
                    Tokenizer::portable_bpe as fn(&Tokenizer, &str, &mut Vec<u32>),
                    Tokenizer::encode_bpe as fn(&Tokenizer, &str, &mut Vec<u32>),
                ),
                (Tokenizer::portable_gemma4, Tokenizer::encode_gemma4),
            ] {
                let (mut a, mut b) = (vec![], vec![]);
                reference(&t, s, &mut a);
                blood(&t, s, &mut b);
                assert_eq!(a, b, "{s}");
            }
            let (mut a, mut b) = (vec![], vec![]);
            t.portable_spm(s, true, &mut a);
            t.encode_spm(s, true, &mut b);
            assert_eq!(a, b, "{s}");
        }
    }

    #[test]
    fn splits_agree_on_unicode_digits_contractions_and_newlines() {
        let alphabet = [
            '\r',
            '\n',
            ' ',
            '\t',
            '\u{a0}',
            'a',
            'Q',
            '\u{300}',
            '\u{e48}',
            '\u{2170}',
            '\u{1f30f}',
            '\u{4e00}',
            '1',
            '3',
            '\u{660}',
            ',',
            '\'',
            'S',
            'v',
            'e',
            'l',
            '!',
        ];
        let mut text = String::from("it'S 123456 I'Ve\r\n\t\n  0.2 'LL he'd ");
        let mut state = 42u32;
        for _ in 0..8192 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            text.push(alphabet[state as usize % alphabet.len()]);
        }
        for digits in [Digits::One, Digits::Right3, Digits::Left3] {
            for flags in 0..4 {
                let config = Cased {
                    digits,
                    contractions: flags & 1 != 0,
                    real_case: flags & 2 != 0,
                };
                let expected = pre_tokenize_cased(&text, config);
                let actual = split_bpe(&text, false, false, false, Some(config));
                assert_eq!(actual.len(), expected.len(), "{config:?}");
                for (piece, (_, end)) in actual.iter().zip(expected) {
                    assert_eq!(piece.end, end, "{config:?}");
                }
            }
        }
        for flags in 0..8 {
            let (triples, marks, digits_first) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
            let pieces = split_bpe(&text, triples, marks, digits_first, None);
            let reference = pre_tokenize_bpe(&text, triples, marks, digits_first);
            assert_eq!(pieces.len(), reference.len(), "{flags}");
            for (actual, (_, expected)) in pieces.iter().zip(reference) {
                assert_eq!(actual.end, expected, "{flags}");
            }
        }
    }

    #[test]
    fn unicode_fallback_and_metaspace_match_reference() {
        let mut t = Tokenizer::test_vocab(&["a", "\u{2581}", "\n\n", "a\u{2581}"], &[]);
        for i in 0..256 {
            if i % 5 != 0 {
                t.byte_tokens[i] = Some(100 + i as u32);
                t.fallback[i] = 100 + i as u32;
            }
        }
        for flags in 0..8 {
            let first = flags & 1 != 0;
            t.add_space_prefix = flags & 2 != 0;
            t.spm_prepend_first = flags & 4 != 0;
            for text in ["", " ", "a \n\n \u{1f680}\u{e9}", "  a aa", "\na  a ", "\u{2581}", "a\n\u{303}"] {
                let mut expected = vec![42];
                let mut actual = expected.clone();
                t.portable_spm(text, first, &mut expected);
                t.encode_spm(text, first, &mut actual);
                assert_eq!(actual, expected, "SPM {flags}: {text:?}");
                t.portable_gemma4(text, &mut expected);
                t.encode_gemma4(text, &mut actual);
                assert_eq!(actual, expected, "Gemma {flags}: {text:?}");
            }
        }
    }

    #[test]
    fn ascii_pretokenization_matches_all_control_and_case_classes() {
        let mut input: String = (0u8..=127).map(char::from).collect();
        input.push_str("Stern ABC12345\t 4567\r\nwe'LL try/again\n");
        for d in [Digits::Left3, Digits::One, Digits::Right3] {
            for flags in 0..4 {
                let c = Cased {
                    digits: d,
                    contractions: flags & 1 != 0,
                    real_case: flags & 2 != 0,
                };
                let got = split_bpe(&input, false, false, false, Some(c));
                let expected = pre_tokenize_cased(&input, c);
                assert!(got.iter().map(|p| p.end).eq(expected.into_iter().map(|(_, end)| end)));
            }
        }
        for flags in 0..8 {
            let (triples, marks, first) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
            let got = split_bpe(&input, triples, marks, first, None);
            let expected = pre_tokenize_bpe(&input, triples, marks, first);
            assert!(got.iter().map(|p| p.end).eq(expected.into_iter().map(|(_, end)| end)));
        }
    }

    #[test]
    fn streaming_utf8_matches_reference_at_every_boundary() {
        let mut candidate = IncrementalDetokenizer::new();
        let mut control = IncrementalDetokenizer::new();
        for bytes in [
            &b"A\xf0\x9f\x9a\x80\xe2\x82\xac\xc2\xa1"[..],
            b"\x80\xc0\xaf\xed\xa0\x80\xef\xbf\xbf\xe0\xa0\xff\xf4\x90",
            b"a\xee\xb0\x01\xf5\xf1\x80\x80",
        ] {
            for i in 0..=bytes.len() {
                for j in i..=bytes.len() {
                    for chunk in [&bytes[..i], &bytes[i..j], &bytes[j..]] {
                        assert_eq!(candidate.push(chunk), control.reference_push(chunk), "{i},{j} {chunk:?}");
                        assert_eq!(candidate.buf, control.buf);
                    }
                    assert_eq!(candidate.flush(), control.reference_flush());
                }
            }
        }
    }

    #[test]
    fn special_dispatch_preserves_boundaries_and_literal_fences() {
        let mut t = Tokenizer::test_vocab(&["a", "b", "<", ">", "\u{2581}", "<a>", "<a>b", "<a>", "\u{1f680}"], &[]);
        t.bos = Some(1);
        t.add_bos = true;
        t.add_space_prefix = true;
        for i in [6, 8, 5, 7] {
            let token = t.tokens[i].clone();
            t.special_first[token.as_bytes()[0] as usize] = true;
            t.specials.push((token, i as u32));
        }
        t.special_index = SpecialIndex::new(&t.specials);
        for s in [
            "",
            "<a>b<a>a",
            "a<a>\u{1f680}\u{e000}<a>b\u{e001}a<a>",
            "\u{e001}<a>b",
            "\u{e000}a\u{e000}<a>\u{e001}\u{e001}b",
            "\u{e000}<a>",
            "\u{e000}\u{e001}",
            "a\u{e000}\u{e001}<a>b",
            &"a<a><a>b\u{e000}<a>\u{e001}".repeat(140),
        ] {
            for flags in 0..4 {
                let bos = flags & 1 != 0;
                let special = flags & 2 != 0;
                assert_eq!(t.encode(s, bos, special), t.reference_encode(s, bos, special), "{flags}: {s}");
            }
        }
    }
}
