//! Reasoning vs final-answer splitting for OpenAI (`reasoning_content`) and Anthropic (`thinking` blocks).
//! Handles `<think>...</think>` (Qwen3.5, Xing), `<|content_thinking|>...<|content_text|>` (Inkling) and Muse
//! Glimmer's `<|start|>assistant to=RECIPIENT<|message|>...<|eom|>` messages.

/// Inkling's message-structure markers (tokens the detokenizer keeps visible for it).
const INKLING_MARKERS: &[&str] = &[
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
];

#[derive(Clone, Copy, PartialEq)]
enum InklingMode {
    Think,
    Content,
    /// The JSON of a tool call: kept with the content for the tool-call parser.
    ToolTail,
}

fn inkling_push(mode: &mut InklingMode, seg: &str, reasoning: &mut String, content: &mut String) {
    match mode {
        InklingMode::Think => reasoning.push_str(seg),
        InklingMode::Content | InklingMode::ToolTail => content.push_str(seg),
    }
}

/// Muse Glimmer's message markers (kept visible by the detokenizer).
const MUSE_MARKERS: &[&str] = &["<|start|>", "<|message|>", "<|eom|>"];

/// What a Muse Glimmer message header (`assistant to=RECIPIENT`, or ` to=RECIPIENT` for the first message, whose
/// `<|start|>assistant` is the prompt's) makes of the message that follows.
use raptor_engine::stream::MessageKind as MuseKind;

fn muse_kind(header: &str) -> MuseKind {
    let h = header.trim();
    let recipient = h.rsplit_once("to=").map_or("", |(_, r)| r.trim());
    match recipient {
        "self" => MuseKind::Reasoning,
        "user" | "commentary" | "" => MuseKind::Content,
        _ => MuseKind::Tool,
    }
}

/// Muse Glimmer: splits `<|start|>assistant to=R<|message|>BODY<|eom|>` messages. `to=self` is reasoning, `to=user`
/// and `to=commentary` are the answer, a message to a tool keeps its call markup in the content.
fn split_muse(raw: &str) -> (Option<String>, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    // The prompt ends with `<|start|>assistant`: the reply opens with the first header (` to=self<|message|>`), unless
    // the prompt also opened the message (reasoning off: `... to=user<|message|>`).
    let mut in_header = raw.trim_start().starts_with("to=");
    let mut header = String::new();
    let mut kind = MuseKind::Content;
    let mut rest = raw;
    loop {
        let next = MUSE_MARKERS
            .iter()
            .filter_map(|m| rest.find(m).map(|p| (p, *m)))
            .min_by_key(|(p, _)| *p);
        let (seg, marker) = match next {
            Some((pos, m)) => (&rest[..pos], Some(m)),
            None => (rest, None),
        };
        if in_header {
            header.push_str(seg);
        } else {
            match kind {
                MuseKind::Reasoning => reasoning.push_str(seg),
                MuseKind::Content | MuseKind::Tool => content.push_str(seg),
            }
        }
        let Some(marker) = marker else { break };
        rest = &rest[seg.len() + marker.len()..];
        match marker {
            "<|start|>" => {
                in_header = true;
                header.clear();
            }
            "<|message|>" => {
                kind = if in_header { muse_kind(&header) } else { MuseKind::Content };
                in_header = false;
                if kind == MuseKind::Tool && !content.is_empty() && !content.ends_with('\n') {
                    content.push('\n');
                }
            }
            _ => {
                // `<|eom|>`: the message ended; anything up to the next header is answer text.
                in_header = false;
                if kind == MuseKind::Reasoning && !reasoning.ends_with('\n') && !reasoning.is_empty() {
                    reasoning.push('\n');
                }
                kind = MuseKind::Content;
            }
        }
    }
    if in_header && !header.trim_start().starts_with("to=") && !header.trim_start().starts_with("assistant") {
        // A header that never turned into a message: it was plain text.
        content.push_str(&header);
    }
    let r = reasoning.trim();
    let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
    (r_opt, content.trim().to_string())
}

/// OpenAI Harmony (gpt-oss) message markers (kept visible by the detokenizer).
const HARMONY_MARKERS: &[&str] = &["<|start|>", "<|message|>", "<|end|>", "<|call|>"];

/// Classifies a Harmony message header (text between `<|start|>` and `<|message|>`) into
/// reasoning (`analysis`), tool call (`to=functions.*` / `to=...` on commentary), or answer (`final`/preamble).
fn harmony_kind(header: &str) -> MuseKind {
    // Examples:
    //   "<|channel|>analysis"
    //   "assistant<|channel|>analysis"
    //   "assistant<|channel|>final"
    //   "assistant to=functions.get_weather<|channel|>commentary json"
    //   "assistant<|channel|>commentary to=functions.get_weather <|constrain|>json"
    //   " to=functions.get_weather<|channel|>commentary<|constrain|>json"
    if header.contains("to=") {
        return MuseKind::Tool;
    }
    if let Some((_, after_ch)) = header.split_once("<|channel|>") {
        let ch = after_ch.split(|c: char| c.is_whitespace() || c == '<').next().unwrap_or("");
        if ch == "analysis" {
            return MuseKind::Reasoning;
        }
    }
    MuseKind::Content
}

/// OpenAI Harmony (gpt-oss): splits `<|start|>assistant<|channel|>CH<|message|>BODY<|end|>` messages.
/// `analysis` is reasoning, `final` (and commentary without `to=`) is answer content, and a message
/// with `to=` (tool call) is kept in content as `<|start|>HEADER<|message|>BODY<|call|>` for `parse_harmony_text`.
fn split_harmony(raw: &str) -> (Option<String>, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut in_header = raw.trim_start().starts_with("<|channel|>") || raw.trim_start().starts_with("to=");
    let mut header = String::new();
    let mut kind = MuseKind::Content;
    let mut rest = raw;
    loop {
        let next = HARMONY_MARKERS
            .iter()
            .filter_map(|m| rest.find(m).map(|p| (p, *m)))
            .min_by_key(|(p, _)| *p);
        let (seg, marker) = match next {
            Some((pos, m)) => (&rest[..pos], Some(m)),
            None => (rest, None),
        };
        if in_header {
            header.push_str(seg);
        } else {
            match kind {
                MuseKind::Reasoning => reasoning.push_str(seg),
                MuseKind::Content | MuseKind::Tool => content.push_str(seg),
            }
        }
        let Some(marker) = marker else { break };
        rest = &rest[seg.len() + marker.len()..];
        match marker {
            "<|start|>" => {
                in_header = true;
                header.clear();
            }
            "<|message|>" => {
                kind = if in_header { harmony_kind(&header) } else { MuseKind::Content };
                if kind == MuseKind::Tool {
                    if !content.is_empty() && !content.ends_with('\n') {
                        content.push('\n');
                    }
                    content.push_str("<|start|>");
                    content.push_str(header.trim());
                    content.push_str("<|message|>");
                }
                in_header = false;
                header.clear();
            }
            "<|call|>" | "<|end|>" => {
                if kind == MuseKind::Tool {
                    content.push_str("<|call|>");
                } else if kind == MuseKind::Reasoning && !reasoning.ends_with('\n') && !reasoning.is_empty() {
                    reasoning.push('\n');
                }
                in_header = false;
                header.clear();
                kind = MuseKind::Content;
            }
            _ => {}
        }
    }
    if in_header
        && !header.trim_start().starts_with("<|channel|>")
        && !header.trim_start().starts_with("to=")
        && !header.trim_start().starts_with("assistant")
    {
        content.push_str(&header);
    }
    let r = reasoning.trim();
    let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
    (r_opt, content.trim().to_string())
}

/// Splits a completed model output into `(reasoning, content)`.
/// `started_in_think` is true when the prompt itself opened `<think>` (e.g. Xing with thinking enabled).
pub fn split_reasoning(raw: &str, started_in_think: bool) -> (Option<String>, String) {
    // 0. OpenAI Harmony (gpt-oss): `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...`
    if raw.contains("<|channel|>") {
        return split_harmony(raw);
    }
    // 1. Muse Glimmer & Inkling messages: `<|message_model|>` opens a message whose header is `<|content_thinking|>`,
    // `<|content_text|>` or `TOOL_NAME<|content_invoke_tool_json|>` (a tool call, kept in the content for
    // `parse_tool_calls` as "\nNAME<|content_invoke_tool_json|>{json}"), and `<|end_message|>` closes it.
    if raw.contains("<|message|>") || raw.trim_start().starts_with("to=self") {
        return split_muse(raw);
    }
    if INKLING_MARKERS.iter().any(|m| raw.contains(m)) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut mode = InklingMode::Content;
        let mut header = String::new();
        let mut in_header = false;
        let mut rest = raw;
        while !rest.is_empty() {
            let next = INKLING_MARKERS
                .iter()
                .filter_map(|m| rest.find(m).map(|p| (p, *m)))
                .min_by_key(|(p, _)| *p);
            let Some((pos, marker)) = next else {
                let seg = rest;
                if in_header {
                    header.push_str(seg);
                } else {
                    inkling_push(&mut mode, seg, &mut reasoning, &mut content);
                }
                break;
            };
            let seg = &rest[..pos];
            if in_header {
                header.push_str(seg);
            } else {
                inkling_push(&mut mode, seg, &mut reasoning, &mut content);
            }
            match marker {
                "<|message_model|>" => {
                    in_header = true;
                    header.clear();
                }
                "<|content_thinking|>" => {
                    in_header = false;
                    mode = InklingMode::Think;
                }
                "<|content_text|>" => {
                    in_header = false;
                    mode = InklingMode::Content;
                }
                "<|content_invoke_tool_json|>" => {
                    in_header = false;
                    content.push('\n');
                    content.push_str(header.trim());
                    content.push_str("<|content_invoke_tool_json|>");
                    mode = InklingMode::ToolTail;
                }
                _ => {
                    // `<|end_message|>`
                    in_header = false;
                    mode = InklingMode::Content;
                }
            }
            rest = &rest[pos + marker.len()..];
        }
        if in_header {
            // A header that never turned into a message: it was plain text.
            content.push_str(&header);
        }
        let r = reasoning.trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, content.trim_start().to_string());
    }

    // 1b. Gemma 4 thinking channel: `<|channel>thought\n ... <channel|>`.
    if raw.contains("<|channel>") || raw.contains("<channel|>") {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut in_think = started_in_think;
        let mut rest = raw;
        loop {
            let open = rest.find("<|channel>");
            let close = rest.find("<channel|>");
            let (pos, marker) = match (open, close) {
                (Some(o), Some(c)) if o < c => (o, "<|channel>"),
                (_, Some(c)) => (c, "<channel|>"),
                (Some(o), None) => (o, "<|channel>"),
                (None, None) => {
                    if in_think {
                        reasoning.push_str(rest);
                    } else {
                        content.push_str(rest);
                    }
                    break;
                }
            };
            let seg = &rest[..pos];
            if in_think {
                reasoning.push_str(seg);
            } else {
                content.push_str(seg);
            }
            rest = &rest[pos + marker.len()..];
            if marker == "<|channel>" {
                in_think = true;
                // The channel's label ("thought") and the newline after it are not reasoning text.
                rest = rest
                    .strip_prefix("thought")
                    .map(|r| r.strip_prefix('\n').unwrap_or(r))
                    .unwrap_or(rest);
            } else {
                in_think = false;
            }
        }
        let r = reasoning.trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, content.trim_start().to_string());
    }

    // 2. Standard <think> ... </think> (Qwen3.5 & Xing) and [THINK] ... [/THINK] (Mistral / NemoChonk)
    for (open_tag, close_tag) in [("<think>", "</think>"), ("[THINK]", "[/THINK]")] {
        if let Some(end_idx) = raw.find(close_tag) {
            let before = &raw[..end_idx];
            let after = &raw[end_idx + close_tag.len()..];
            let before_clean = before.trim_start().strip_prefix(open_tag).unwrap_or(before).trim();
            let r_opt = if before_clean.is_empty() {
                None
            } else {
                Some(before_clean.to_string())
            };
            return (r_opt, after.trim_start().to_string());
        }
    }

    if started_in_think {
        let trimmed = raw.trim_start();
        let r = trimmed
            .strip_prefix("<think>")
            .or_else(|| trimmed.strip_prefix("[THINK]"))
            .unwrap_or(raw)
            .trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, String::new());
    }

    if let Some(after_open) = raw
        .trim_start()
        .strip_prefix("<think>")
        .or_else(|| raw.trim_start().strip_prefix("[THINK]"))
    {
        let r = after_open.trim();
        let r_opt = if r.is_empty() { None } else { Some(r.to_string()) };
        return (r_opt, String::new());
    }

    (None, raw.to_string())
}

use raptor_engine::stream::{scan, Storage, StreamMode};

/// Incremental streaming splitter emitting `(reasoning_delta, content_delta)` chunks.
pub struct StreamReasoningSplitter {
    mode: StreamMode,
    buf: String,
    header_buf: String,
    label_buf: String,
}

impl StreamReasoningSplitter {
    pub fn new(started_in_think: bool) -> Self {
        Self {
            mode: StreamMode {
                in_think: started_in_think,
                ..Default::default()
            },
            buf: String::new(),
            header_buf: String::new(),
            label_buf: String::new(),
        }
    }

    /// Muse Glimmer: the reply opens inside the first message header (` to=self<|message|>`) unless the prompt already
    /// opened a message (`reasoning_open`: false when the prompt ends with `<|start|>assistant`).
    pub fn new_muse(prompt_opened_message: bool) -> Self {
        let mut s = Self::new(false);
        s.mode.header = !prompt_opened_message;
        s.mode.trim_leading_content_ws = true;
        s
    }

    /// OpenAI Harmony (gpt-oss): the reply opens inside the first message header (`<|channel|>analysis<|message|>`)
    /// unless the prompt already opened `<|channel|>final<|message|>`.
    pub fn new_harmony(prompt_opened_message: bool) -> Self {
        let mut s = Self::new(false);
        s.mode.harmony = true;
        s.mode.header = !prompt_opened_message;
        s.mode.trim_leading_content_ws = true;
        s
    }

    pub fn push(&mut self, piece: &str) -> (String, String) {
        self.buf.push_str(piece);
        self.drain(false)
    }

    pub fn flush(&mut self) -> (String, String) {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> (String, String) {
        let mut out_r = String::new();
        let mut out_c = String::new();
        // Move ownership out temporarily so each segment can be lent to
        // emit_seg without allocating or shifting the unconsumed suffix.
        let mut buf = std::mem::take(&mut self.buf);
        let mut rest = buf.as_str();
        while !rest.is_empty() {
            let (pos, width) = scan(rest);
            self.emit_seg(&rest[..pos], &mut out_r, &mut out_c);
            rest = &rest[pos..];
            if width == 0 {
                break;
            }
            let tag = &rest[..width];
            let kind = if tag == "<|message|>" && self.mode.header {
                if self.mode.harmony || self.header_buf.contains("<|channel|>") {
                    harmony_kind(&self.header_buf)
                } else {
                    muse_kind(&self.header_buf)
                }
            } else {
                MuseKind::Content
            };
            match self.mode.advance(tag, kind) {
                Storage::None => {}
                Storage::ClearHeader => self.header_buf.clear(),
                Storage::ClearLabel => self.label_buf.clear(),
                Storage::DrainLabel => {
                    out_r.push_str(&self.label_buf);
                    self.label_buf.clear();
                }
                Storage::AppendTag => self.header_buf.push_str(tag),
                Storage::ReplaceHeader => {
                    self.header_buf.clear();
                    self.header_buf.push_str(tag);
                }
            }
            rest = &rest[width..];
        }
        if eof {
            self.emit_seg(rest, &mut out_r, &mut out_c);
            if self.mode.header {
                // A header that never turned into a message was plain text.
                self.mode.header = false;
                let h = std::mem::take(&mut self.header_buf);
                self.emit_seg(&h, &mut out_r, &mut out_c);
            }
            if self.mode.strip_label {
                self.mode.strip_label = false;
                out_r.push_str(&std::mem::take(&mut self.label_buf));
            }
            buf.clear();
        } else {
            buf.drain(..buf.len() - rest.len());
        }
        self.buf = buf;
        (out_r, out_c)
    }

    fn emit_seg(&mut self, seg: &str, out_r: &mut String, out_c: &mut String) {
        if seg.is_empty() || self.mode.tool_tail {
            return;
        }
        if self.mode.header {
            self.header_buf.push_str(seg);
            return;
        }
        if self.mode.strip_label && self.mode.in_think {
            self.label_buf.push_str(seg);
            const LABEL: &str = "thought\n";
            let b = self.label_buf.as_str();
            if let Some(after) = b.strip_prefix(LABEL) {
                out_r.push_str(after);
            } else if LABEL.starts_with(b) {
                return; // still could be the label
            } else if let Some(after) = b.strip_prefix("thought") {
                out_r.push_str(after);
            } else {
                out_r.push_str(b);
            }
            self.mode.strip_label = false;
            self.label_buf.clear();
            return;
        }
        if self.mode.in_think {
            out_r.push_str(seg);
        } else if self.mode.trim_leading_content_ws {
            let trimmed = seg.trim_start();
            if !trimmed.is_empty() {
                self.mode.trim_leading_content_ws = false;
                out_c.push_str(trimmed);
            }
        } else {
            out_c.push_str(seg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_qwen_xing_and_inkling_reasoning() {
        // Qwen3.5 empty think leak
        assert_eq!(split_reasoning("<think>\n\n</think>\n\nParis", false), (None, "Paris".into()));
        // Qwen3.5 real think
        assert_eq!(
            split_reasoning("<think>\nFrance -> Paris\n</think>\n\nParis", false),
            (Some("France -> Paris".into()), "Paris".into())
        );
        // Xing (started inside <think>)
        assert_eq!(
            split_reasoning("Thinking...\n</think>\nParis", true),
            (Some("Thinking...".into()), "Paris".into())
        );
        // Inkling
        assert_eq!(
            split_reasoning("<|content_thinking|>Need one word.<|content_text|>Paris", false),
            (Some("Need one word.".into()), "Paris".into())
        );
        assert_eq!(split_reasoning("<|content_text|>Paris", false), (None, "Paris".into()));

        // Streaming splitter across arbitrary chunk boundaries
        let mut sp = StreamReasoningSplitter::new(false);
        let mut r_all = String::new();
        let mut c_all = String::new();
        for ch in ["<|content_", "thinking|>Step 1", "<|content_te", "xt|>\nParis"] {
            let (r, c) = sp.push(ch);
            r_all.push_str(&r);
            c_all.push_str(&c);
        }
        let (r, c) = sp.flush();
        r_all.push_str(&r);
        c_all.push_str(&c);
        assert_eq!(r_all, "Step 1");
        assert_eq!(c_all, "Paris");
    }

    #[test]
    fn mistral_think_brackets_split_in_both_splitters() {
        // NemoChonk / Mistral [THINK]...[/THINK]
        assert_eq!(
            split_reasoning("[THINK]France -> Paris[/THINK]Paris", false),
            (Some("France -> Paris".into()), "Paris".into())
        );
        assert_eq!(split_reasoning("[THINK][/THINK]\nParis", false), (None, "Paris".into()));
        assert_eq!(
            split_reasoning("[THINK]still going", false),
            (Some("still going".into()), String::new())
        );

        let mut sp = StreamReasoningSplitter::new(false);
        let (mut r_all, mut c_all) = (String::new(), String::new());
        for ch in ["[TH", "INK]Step", " 1[/TH", "INK]\nPar", "is"] {
            let (r, c) = sp.push(ch);
            r_all.push_str(&r);
            c_all.push_str(&c);
        }
        let (r, c) = sp.flush();
        r_all.push_str(&r);
        c_all.push_str(&c);
        assert_eq!(r_all.trim(), "Step 1");
        assert_eq!(c_all, "Paris");
    }

    const INKLING_CALL: &str = "<|message_model|><|content_thinking|>Let me look at the directory first.<|end_message|>\
        <|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}<|end_message|>";

    #[test]
    fn inkling_tool_call_message_is_not_reasoning() {
        let (r, c) = split_reasoning(INKLING_CALL, false);
        assert_eq!(r.as_deref(), Some("Let me look at the directory first."));
        assert_eq!(
            c,
            "bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}"
                .replace("bash<", "\nbash<")
                .trim_start()
        );
        // Thinking, then a text message.
        let (r, c) = split_reasoning(
            "<|message_model|><|content_thinking|>Need a word.<|end_message|><|message_model|><|content_text|>Paris<|end_message|>",
            false,
        );
        assert_eq!((r.as_deref(), c.as_str()), (Some("Need a word."), "Paris"));
        // Plain text after a header that never became a message is kept.
        assert_eq!(split_reasoning("<|message_model|>hello", false).1, "hello");
    }

    #[test]
    fn inkling_stream_never_leaks_the_tool_call() {
        // Every possible split of the output into two chunks gives the same streamed text.
        let want_r = "Let me look at the directory first.";
        for cut in 0..=INKLING_CALL.len() {
            if !INKLING_CALL.is_char_boundary(cut) {
                continue;
            }
            let mut sp = StreamReasoningSplitter::new(false);
            let (mut r_all, mut c_all) = (String::new(), String::new());
            for chunk in [&INKLING_CALL[..cut], &INKLING_CALL[cut..]] {
                let (r, c) = sp.push(chunk);
                r_all.push_str(&r);
                c_all.push_str(&c);
            }
            let (r, c) = sp.flush();
            r_all.push_str(&r);
            c_all.push_str(&c);
            assert_eq!(r_all, want_r, "cut {cut}");
            assert_eq!(c_all, "", "cut {cut}: the call leaked into the content stream");
        }
    }

    #[test]
    fn gemma_thinking_channel_splits_in_both_splitters() {
        let raw = "<|channel>thought\nUser wants files.<channel|><|channel>thought\n<channel|><|tool_call>call:ls{}<tool_call|>";
        let (r, c) = split_reasoning(raw, false);
        assert_eq!(r.as_deref(), Some("User wants files."));
        assert_eq!(c, "<|tool_call>call:ls{}<tool_call|>");
        // The prompt itself opened the channel (after a tool result): no marker, no label.
        let (r, c) = split_reasoning("Still thinking.<channel|>Done.", true);
        assert_eq!((r.as_deref(), c.as_str()), (Some("Still thinking."), "Done."));
        // Streaming, split at every position: the label never reaches the reasoning text.
        for cut in 0..=raw.len() {
            if !raw.is_char_boundary(cut) {
                continue;
            }
            let mut sp = StreamReasoningSplitter::new(false);
            let (mut r_all, mut c_all) = (String::new(), String::new());
            for chunk in [&raw[..cut], &raw[cut..]] {
                let (r, c) = sp.push(chunk);
                r_all.push_str(&r);
                c_all.push_str(&c);
            }
            let (r, c) = sp.flush();
            r_all.push_str(&r);
            c_all.push_str(&c);
            assert_eq!(r_all, "User wants files.", "cut {cut}");
            assert_eq!(c_all, "<|tool_call>call:ls{}<tool_call|>", "cut {cut}");
        }
    }

    #[test]
    fn splits_muse_messages() {
        let raw = " to=self<|message|>The user wants the capital.<|eom|><|start|>assistant to=user<|message|>Paris.";
        assert_eq!(
            split_reasoning(raw, false),
            (Some("The user wants the capital.".into()), "Paris.".into())
        );
        // Reasoning off: the prompt opened the answer message.
        assert_eq!(split_reasoning("Paris.", false), (None, "Paris.".into()));
        // A tool message keeps its call markup for the parser; commentary is answer text.
        let call = " to=self<|message|>Need weather.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>\
                    <|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let (r, c) = split_reasoning(call, false);
        assert_eq!(r.as_deref(), Some("Need weather."));
        assert!(c.starts_with("Checking.\n<atem:function_calls>"), "{c}");
    }

    #[test]
    fn streams_muse_messages() {
        let raw = " to=self<|message|>Think a bit.<|eom|><|start|>assistant to=user<|message|>Paris.";
        for step in [1usize, 3, 7] {
            let mut sp = StreamReasoningSplitter::new_muse(false);
            let (mut r, mut c) = (String::new(), String::new());
            let chars: Vec<char> = raw.chars().collect();
            for ch in chars.chunks(step) {
                let (a, b) = sp.push(&ch.iter().collect::<String>());
                r.push_str(&a);
                c.push_str(&b);
            }
            let (a, b) = sp.flush();
            r.push_str(&a);
            c.push_str(&b);
            assert_eq!((r.as_str(), c.as_str()), ("Think a bit.", "Paris."), "step {step}");
        }
        // A tool call is never streamed as text.
        let mut sp = StreamReasoningSplitter::new_muse(true);
        let (_, mut c) = sp.push("Sure.<|eom|><|start|>assistant to=f<|message|><atem:function_calls><atem:invoke name=\"f\">");
        c.push_str(&sp.flush().1);
        assert_eq!(c, "Sure.");
    }

    #[test]
    fn splits_and_streams_harmony_messages() {
        let raw = "<|channel|>analysis<|message|>2 + 2 = 4.<|end|><|start|>assistant<|channel|>final<|message|>4.";
        assert_eq!(split_reasoning(raw, false), (Some("2 + 2 = 4.".into()), "4.".into()));
        // Streaming across arbitrary chunk sizes
        for step in [1usize, 3, 7, 13] {
            let mut sp = StreamReasoningSplitter::new_harmony(false);
            let (mut r, mut c) = (String::new(), String::new());
            let chars: Vec<char> = raw.chars().collect();
            for ch in chars.chunks(step) {
                let (a, b) = sp.push(&ch.iter().collect::<String>());
                r.push_str(&a);
                c.push_str(&b);
            }
            let (a, b) = sp.flush();
            r.push_str(&a);
            c.push_str(&b);
            assert_eq!((r.as_str(), c.as_str()), ("2 + 2 = 4.", "4."), "step {step}");
        }
        // Tool call in commentary channel is preserved in content for parse_harmony_text, never streamed as text.
        let call = "<|channel|>analysis<|message|>Need weather.<|end|>\
                    <|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>";
        let (r, c) = split_reasoning(call, false);
        assert_eq!(r.as_deref(), Some("Need weather."));
        assert!(c.contains("to=functions.get_weather"), "{c}");
        assert!(c.contains("{\"city\":\"Paris\"}"), "{c}");

        let mut sp = StreamReasoningSplitter::new_harmony(false);
        let (r1, c1) = sp.push(call);
        let (r2, c2) = sp.flush();
        assert_eq!(format!("{r1}{r2}"), "Need weather.");
        assert_eq!(format!("{c1}{c2}"), "");
    }
}
