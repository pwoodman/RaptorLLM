//! Streaming model messages. The caller owns partial UTF-8 and header storage.
#[cfg(any(test, not(feature = "blood")))]
const TAGS: &[&str] = &[
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|message_model|>",
    "<|end_message|>",
    "<|content_invoke_tool_json|>",
    "<|channel>",
    "<channel|>",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|channel|>",
    "<|constrain|>",
    "<|end|>",
    "<|call|>",
];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct StreamMode {
    pub in_think: bool,
    pub trim_leading_content_ws: bool,
    pub header: bool,
    pub tool_tail: bool,
    pub strip_label: bool,
    pub harmony: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum MessageKind {
    Content,
    Reasoning,
    Tool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Storage {
    None,
    ClearHeader,
    ClearLabel,
    DrainLabel,
    AppendTag,
    ReplaceHeader,
}

#[cfg(feature = "blood")]
unsafe extern "C" {
    fn raptor_stream_scan(data: *const u8, n: usize, width: &mut usize) -> usize;
    fn raptor_stream_tag(state: &mut StreamMode, data: *const u8, n: usize, kind: u8) -> u8;
}

/// Return the safe visible prefix and length of the next complete marker.
/// A zero width with a short prefix means the suffix needs more input.
pub fn scan(buf: &str) -> (usize, usize) {
    #[cfg(feature = "blood")]
    {
        let mut width = 0;
        let pos = crate::blood::checked(unsafe { raptor_stream_scan(buf.as_ptr(), buf.len(), &mut width) });
        (pos, width)
    }
    #[cfg(not(feature = "blood"))]
    scan_reference(buf)
}

#[cfg(any(test, not(feature = "blood")))]
fn scan_reference(buf: &str) -> (usize, usize) {
    if let Some(pair) = TAGS
        .iter()
        .filter_map(|tag| buf.find(tag).map(|p| (p, tag.len())))
        .min_by_key(|p| p.0)
    {
        return pair;
    }
    let mut keep = 0;
    for tag in TAGS {
        for len in 1..=buf.len().min(tag.len() - 1) {
            if buf.ends_with(&tag[..len]) {
                keep = keep.max(len);
            }
        }
    }
    (buf.len() - keep, 0)
}

impl StreamMode {
    pub fn advance(&mut self, tag: &str, kind: MessageKind) -> Storage {
        #[cfg(feature = "blood")]
        {
            let action = crate::blood::checked(unsafe { raptor_stream_tag(self, tag.as_ptr(), tag.len(), kind as u8) });
            [
                Storage::None,
                Storage::ClearHeader,
                Storage::ClearLabel,
                Storage::DrainLabel,
                Storage::AppendTag,
                Storage::ReplaceHeader,
            ][usize::from(action)]
        }
        #[cfg(not(feature = "blood"))]
        self.reference(tag, kind)
    }
    #[cfg(any(test, not(feature = "blood")))]
    fn reference(&mut self, tag: &str, kind: MessageKind) -> Storage {
        match tag {
            "<think>" | "[THINK]" | "<|content_thinking|>" => {
                self.in_think = true;
                self.header = false;
            }
            "</think>" | "[/THINK]" | "<|content_text|>" => {
                self.in_think = false;
                self.header = false;
                self.trim_leading_content_ws = true;
            }
            "<|channel>" => {
                self.in_think = true;
                self.header = false;
                self.strip_label = true;
                return Storage::ClearLabel;
            }
            "<channel|>" => {
                self.in_think = false;
                self.trim_leading_content_ws = true;
                if std::mem::take(&mut self.strip_label) {
                    return Storage::DrainLabel;
                }
            }
            "<|message_model|>" | "<|start|>" => {
                self.header = true;
                return Storage::ClearHeader;
            }
            "<|content_invoke_tool_json|>" => {
                self.header = false;
                self.tool_tail = true;
                return Storage::ClearHeader;
            }
            "<|end_message|>" | "<|eom|>" | "<|end|>" | "<|call|>" => {
                self.header = false;
                self.tool_tail = false;
                self.in_think = false;
            }
            "<|channel|>" => {
                self.harmony = true;
                return if std::mem::replace(&mut self.header, true) {
                    Storage::AppendTag
                } else {
                    Storage::ReplaceHeader
                };
            }
            "<|constrain|>" if self.header => return Storage::AppendTag,
            "<|message|>" => {
                self.header = false;
                self.in_think = kind == MessageKind::Reasoning;
                self.tool_tail = kind == MessageKind::Tool;
                self.trim_leading_content_ws |= kind == MessageKind::Content;
                return Storage::ClearHeader;
            }
            _ => {}
        }
        Storage::None
    }
}

#[cfg(test)]
#[test]
fn fragmented_messages_match_reference() {
    for tag in TAGS {
        for cut in 0..=tag.len() {
            let text = format!("☀<hello[{}", &tag[..cut]);
            assert_eq!(scan(&text), scan_reference(&text), "{text}");
        }
        for bits in 0..64 {
            for kind in [MessageKind::Tool, MessageKind::Content, MessageKind::Reasoning] {
                let mut a = StreamMode {
                    in_think: bits & 1 != 0,
                    header: bits & 2 != 0,
                    tool_tail: bits & 4 != 0,
                    strip_label: bits & 8 != 0,
                    harmony: bits & 16 != 0,
                    trim_leading_content_ws: bits & 32 != 0,
                };
                let mut b = a;
                assert_eq!((a.advance(tag, kind), a), (b.reference(tag, kind), b), "{tag}");
            }
        }
    }
}
