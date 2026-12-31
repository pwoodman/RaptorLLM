//! Stop-sequence filtering for streamed generation.
//!
//! Stop strings can end in the middle of a token and span several tokens, and they must not be
//! part of the returned (or streamed) text. `StopFilter` sits between the detokenizer and the
//! output: it releases text as soon as it can no longer be the start of a stop string, holds back
//! a suffix that still could be, and cuts the output right before the first stop occurrence.

#[cfg(feature = "blood")]
#[derive(Debug, Default, Clone)]
#[repr(C)]
struct Node {
    first: usize,
    sibling: usize,
    fail: usize,
    depth: usize,
    bytes: usize,
    hit: usize,
    label: usize,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_stop_build(
        nodes: *mut Node,
        capacity: usize,
        patterns: *const u8,
        len: usize,
        lengths: *const usize,
        count: usize,
        queue: *mut usize,
        slots: usize,
    ) -> usize;
    fn raptor_stop_push(
        nodes: *const Node,
        n: usize,
        state: &mut usize,
        prior: usize,
        piece: *const u8,
        len: usize,
        matched: &mut usize,
    ) -> usize;
}

#[cfg(not(feature = "blood"))]
#[derive(Debug, Default)]
struct Node {
    edges: Vec<(u8, usize)>,
    fail: usize,
    depth: usize,
    outputs: Vec<usize>,
}

#[derive(Debug, Default)]
pub struct StopFilter {
    stops: Vec<String>,
    nodes: Vec<Node>,
    state: usize,
    /// Detokenized text not yet released (always a possible start of a stop string).
    pending: String,
    stopped: bool,
    matched: Option<String>,
}

impl StopFilter {
    pub fn new(stops: &[String]) -> Self {
        let stops: Vec<String> = stops.iter().filter(|s| !s.is_empty()).cloned().collect();
        #[cfg(feature = "blood")]
        let nodes = {
            let lengths: Vec<_> = stops.iter().map(String::len).collect();
            let bytes = stops.concat();
            let mut nodes = vec![Node::default(); bytes.len() + 1];
            let mut queue = vec![0usize; bytes.len()];
            // All buffers are independently owned and the trie starts zeroed.
            let used = crate::blood::checked(unsafe {
                raptor_stop_build(
                    nodes.as_mut_ptr(),
                    nodes.len(),
                    bytes.as_ptr(),
                    bytes.len(),
                    lengths.as_ptr(),
                    lengths.len(),
                    queue.as_mut_ptr(),
                    queue.len(),
                )
            });
            assert!((1..=nodes.len()).contains(&used));
            nodes.truncate(used);
            nodes
        };
        #[cfg(not(feature = "blood"))]
        let nodes = {
            let mut nodes = vec![Node::default()];
            for (i, stop) in stops.iter().enumerate() {
                let mut state = 0;
                for &byte in stop.as_bytes() {
                    let next = nodes[state].edges.iter().find(|&&(b, _)| b == byte).map(|&(_, n)| n);
                    state = match next {
                        Some(n) => n,
                        None => {
                            let n = nodes.len();
                            let depth = nodes[state].depth + 1;
                            nodes.push(Node { depth, ..Node::default() });
                            nodes[state].edges.push((byte, n));
                            n
                        }
                    };
                }
                nodes[state].outputs.push(i);
            }
            let mut queue = std::collections::VecDeque::new();
            for &(_, child) in &nodes[0].edges {
                queue.push_back(child);
            }
            while let Some(state) = queue.pop_front() {
                for (byte, child) in nodes[state].edges.clone() {
                    let mut fail = nodes[state].fail;
                    while fail != 0 && !nodes[fail].edges.iter().any(|&(b, _)| b == byte) {
                        fail = nodes[fail].fail;
                    }
                    if let Some(next) = nodes[fail].edges.iter().find(|&&(b, _)| b == byte).map(|&(_, n)| n) {
                        nodes[child].fail = next;
                    }
                    let inherited = nodes[nodes[child].fail].outputs.clone();
                    nodes[child].outputs.extend(inherited);
                    queue.push_back(child);
                }
            }
            nodes
        };
        Self {
            stops,
            nodes,
            state: 0,
            pending: String::new(),
            stopped: false,
            matched: None,
        }
    }

    /// Feeds newly detokenized text. Returns the text that may be output now and whether a stop
    /// sequence was found (the returned text then ends right before it; nothing more follows).
    pub fn push(&mut self, piece: &str) -> (String, bool) {
        let mut out = String::new();
        let stopped = self.push_with(piece, |visible| out.push_str(visible));
        (out, stopped)
    }

    /// Feeds text and borrows the visible part for the duration of `emit`.
    pub fn push_with(&mut self, piece: &str, emit: impl FnOnce(&str)) -> bool {
        if self.stopped {
            emit("");
            return true;
        }
        if self.stops.is_empty() {
            emit(piece);
            return false;
        }
        let prior = self.pending.len();
        self.pending.push_str(piece);
        #[cfg(feature = "blood")]
        let (best, split) = {
            let mut hit = usize::MAX;
            let split = crate::blood::checked(unsafe {
                raptor_stop_push(
                    self.nodes.as_ptr(),
                    self.nodes.len(),
                    &mut self.state,
                    prior,
                    piece.as_ptr(),
                    piece.len(),
                    &mut hit,
                )
            });
            ((hit != usize::MAX).then_some((split, hit)), split)
        };
        #[cfg(not(feature = "blood"))]
        let (best, split) = {
            let mut best = None;
            for (offset, &byte) in piece.as_bytes().iter().enumerate() {
                while self.state != 0 && !self.nodes[self.state].edges.iter().any(|&(b, _)| b == byte) {
                    self.state = self.nodes[self.state].fail;
                }
                self.state = self.nodes[self.state]
                    .edges
                    .iter()
                    .find(|&&(b, _)| b == byte)
                    .map_or(0, |&(_, next)| next);
                for &i in &self.nodes[self.state].outputs {
                    let cut = prior + offset + 1 - self.stops[i].len();
                    best = Some(best.map_or((cut, i), |old: (usize, usize)| old.min((cut, i))));
                }
            }
            (best, self.pending.len() - self.nodes[self.state].depth)
        };
        if let Some((cut, i)) = best {
            self.stopped = true;
            self.matched = Some(self.stops[i].clone());
            emit(&self.pending[..cut]);
            self.pending.clear();
            return true;
        }

        debug_assert!(self.pending.is_char_boundary(split));
        emit(&self.pending[..split]);
        self.pending.drain(..split);
        false
    }

    /// End of generation without a stop: releases the held-back text.
    pub fn flush(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        self.state = 0;
        std::mem::take(&mut self.pending)
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// The stop sequence that ended generation, if any.
    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::StopFilter;

    fn run(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let mut f = StopFilter::new(&stops);
        let mut out = String::new();
        for p in pieces {
            let (o, stop) = f.push(p);
            out.push_str(&o);
            if stop {
                return (out, true);
            }
        }
        out.push_str(&f.flush());
        (out, false)
    }

    #[test]
    fn stop_inside_a_token_is_found_and_cut() {
        assert_eq!(run(&["```"], &["code", "```\n", "more"]), ("code".into(), true));
    }

    #[test]
    fn stop_spanning_tokens_is_not_leaked() {
        let stops = vec!["\nUser:".to_string()];
        let mut f = StopFilter::new(&stops);
        assert_eq!(f.push("Hi"), ("Hi".into(), false));
        assert_eq!(f.push("\nUs"), ("".into(), false)); // held back: could start the stop
        assert_eq!(f.push("er: x"), ("".into(), true));
        assert_eq!(f.matched(), Some("\nUser:"));
    }

    #[test]
    fn held_back_text_is_released_when_it_diverges_or_at_the_end() {
        assert_eq!(run(&["\nUser:"], &["a\nU", "nder"]), ("a\nUnder".into(), false));
        assert_eq!(run(&["END"], &["the E"]), ("the E".into(), false));
    }

    #[test]
    fn earliest_of_several_stops_wins_and_unicode_is_safe() {
        assert_eq!(run(&["b", "Ã§Ã¶"], &["aaÃ§Ã¶xb"]), ("aa".into(), true));
        assert_eq!(run(&["Ã¶x"], &["ÄŸÃ¶", "y"]), ("ÄŸÃ¶y".into(), false));
    }

    #[test]
    fn no_stops_passes_through() {
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
    }

    #[test]
    fn matches_original_filter_across_piece_boundaries() {
        fn reference(stops: &[String], pieces: &[&str]) -> (String, Option<String>) {
            let mut pending = String::new();
            let mut out = String::new();
            for piece in pieces {
                pending.push_str(piece);
                if let Some((cut, i)) = stops
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.is_empty())
                    .filter_map(|(i, s)| pending.find(s.as_str()).map(|cut| (cut, i)))
                    .min()
                {
                    out.push_str(&pending[..cut]);
                    return (out, Some(stops[i].clone()));
                }
                let keep = stops
                    .iter()
                    .flat_map(|s| (1..s.len()).filter(|&n| n <= pending.len()).map(move |n| (s, n)))
                    .filter(|(s, n)| pending.as_bytes().ends_with(&s.as_bytes()[..*n]))
                    .map(|(_, n)| n)
                    .max()
                    .unwrap_or(0);
                let split = pending.len() - keep;
                out.push_str(&pending[..split]);
                pending.drain(..split);
            }
            out.push_str(&pending);
            (out, None)
        }

        let cases: &[(&[&str], &[&str])] = &[
            (&["abcd", "bc", "b"], &["abc", "d"]),
            (&["abc", "bc", "ab"], &["zabcx"]),
            (&["aaa", "aab"], &["a", "a", "b"]),
            (&["Ã§Ã¶", "Ã¶x"], &["ÄŸÃ¶", "x"]),
            (&["", "END", "END"], &["xE", "N", "Dtail"]),
            (&["END"], &["aE", "x", "E"]),
        ];
        for &(patterns, pieces) in cases {
            let stops: Vec<String> = patterns.iter().map(|s| (*s).to_string()).collect();
            let mut f = StopFilter::new(&stops);
            let mut out = String::new();
            for piece in pieces {
                let (visible, stopped) = f.push(piece);
                out.push_str(&visible);
                if stopped {
                    break;
                }
            }
            out.push_str(&f.flush());
            assert_eq!((out, f.matched().map(str::to_owned)), reference(&stops, pieces));
        }
    }

    #[test]
    fn flush_resets_partial_match() {
        let mut f = StopFilter::new(&["END".into()]);
        assert_eq!(f.push("EN"), (String::new(), false));
        assert_eq!(f.flush(), "EN");
        assert_eq!(f.push("D"), ("D".into(), false));
    }

    #[test]
    fn borrowed_callback_matches_owned_api() {
        let stops = vec!["abcd".into(), "bc".into(), "Ã§Ã¶".into()];
        for pieces in [&["a", "bc", "d"][..], &["x", "Ã§", "Ã¶tail"], &["none", " here"]] {
            let mut owned = StopFilter::new(&stops);
            let mut borrowed = StopFilter::new(&stops);
            for piece in pieces {
                let (expected, expected_stop) = owned.push(piece);
                let mut actual = String::new();
                let stopped = borrowed.push_with(piece, |text| actual.push_str(text));
                assert_eq!((actual, stopped), (expected, expected_stop));
                assert_eq!(borrowed.matched(), owned.matched());
            }
            assert_eq!(borrowed.flush(), owned.flush());
        }
    }
}
