//! HTML attachments and EPUB chapters. Parse local text only, never links,
//! images or subresources. No DOM, recursion or document-sized lowercase copy.
use super::xml::unescape;

const VERBATIM: u8 = 1;
const FLOW: u8 = 2;
const CELL: u8 = 3;
const LINE: u8 = 4;
const PARAGRAPH: u8 = 5;

fn tag_end(s: &str) -> Option<usize> {
    let mut quoted = None;
    for (i, c) in s.bytes().enumerate() {
        match quoted {
            Some(end) if end == c => quoted = None,
            None if matches!(c, b'\'' | b'"') => quoted = Some(c),
            None if c == b'>' => return Some(i),
            _ => {}
        }
    }
    None
}

fn after_raw_block<'a>(s: &'a str, name: &str) -> &'a str {
    for (pos, _) in s.match_indices("</") {
        let end = &s[pos + 2..];
        if end.get(..name.len()).is_some_and(|prefix| prefix.eq_ignore_ascii_case(name)) {
            let suffix = end[name.len()..].trim_start();
            if let Some(rest) = suffix.strip_prefix('>') {
                return rest;
            }
        }
    }
    ""
}

pub(super) fn to_text(mut html: &str) -> String {
    let mut input = Vec::with_capacity(html.len());
    while !html.is_empty() {
        let n = html.find('<').unwrap_or(html.len());
        input.extend(html.as_bytes()[..n].iter().copied().filter(|&b| b > PARAGRAPH));
        let Some(rest) = html[n..].strip_prefix('<') else { break };
        if let Some(comment) = rest.strip_prefix("!--") {
            html = comment.split_once("-->").map_or("", |(_, end)| end);
            continue;
        }
        if !rest
            .as_bytes()
            .first()
            .is_some_and(|c| c.is_ascii_alphabetic() || matches!(*c, b'/' | b'!' | b'?'))
        {
            input.push(b'<');
            html = rest;
            continue;
        }
        let Some(end) = tag_end(rest) else { break };
        html = &rest[end + 1..];
        let tag = &rest[..end];
        let closing = tag.starts_with('/');
        let kind = tag.trim_start_matches('/').split([' ', '\t', '\r', '\n', '/']).next().unwrap_or("");
        if kind.len() > 12 {
            continue;
        }
        match kind.to_ascii_lowercase().as_str() {
            "script" | "style" | "noscript" | "template" | "svg" if !closing && !tag.ends_with('/') => {
                html = after_raw_block(html, kind);
            }
            "pre" => input.extend(if closing { [FLOW, PARAGRAPH] } else { [PARAGRAPH, VERBATIM] }),
            "li" if !closing => input.extend([LINE, b'-', b' ']),
            "br" | "li" | "tr" | "div" | "dt" | "dd" | "address" => input.push(LINE),
            "td" | "th" if closing => input.push(CELL),
            "title" | "p" | "ul" | "ol" | "table" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "section" | "hr" | "article"
            | "blockquote" => input.push(PARAGRAPH),
            _ => {}
        }
    }
    unescape(&layout(&input))
}

#[cfg(feature = "blood")]
fn layout(input: &[u8]) -> String {
    #[derive(Default)]
    #[repr(C)]
    struct ReadingOrder {
        pending: u8,
        started: bool,
        literal: bool,
    }
    unsafe extern "C" {
        fn raptor_markup(state: &mut ReadingOrder, input: *const u8, len: usize, out: *mut u8, capacity: usize) -> usize;
    }
    let mut state = ReadingOrder::default();
    let mut output = Vec::with_capacity(input.len());
    let mut buffer = [0; 8194];
    for part in input.chunks(8192) {
        // Input and destination are disjoint. Two leading line breaks can
        // carry over from the previous block. UTF-8 can span blocks too.
        let n = raptor_blood::checked(unsafe { raptor_markup(&mut state, part.as_ptr(), part.len(), buffer.as_mut_ptr(), buffer.len()) });
        output.extend_from_slice(&buffer[..n]);
    }
    String::from_utf8(output).expect("layout must preserve text encoding")
}

#[cfg(not(feature = "blood"))]
fn layout(input: &[u8]) -> String {
    let mut result = Vec::with_capacity(input.len());
    let mut space = 0;
    let mut pre = false;
    for &b in input {
        match b {
            FLOW | VERBATIM => pre = b == VERBATIM,
            CELL..=PARAGRAPH => space = space.max(b),
            0..=32 if !pre => space = space.max(1),
            _ => {
                if !result.is_empty() {
                    result.extend_from_slice(match space {
                        PARAGRAPH => b"\n\n",
                        LINE => b"\n",
                        CELL => b"\t",
                        0 => b"",
                        _ => b" ",
                    });
                }
                space = 0;
                result.push(b);
            }
        }
    }
    String::from_utf8(result).expect("original text was UTF-8")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chapter_keeps_title_lists_cells_and_literal_spacing() {
        let source = "<TITLE>Title &amp; notes</TITLE><p class='a>b'>a <b>b</b>   c</p><ol><li>1</li><li>2</li></ol><table><tr><td>a</td> <td>b</td></tr></table><pre>c  d\n e</pre>";
        assert_eq!(to_text(source), "Title & notes\n\na b c\n\n- 1\n- 2\n\na\tb\n\nc  d\n e");
    }

    #[test]
    fn strips_hidden_markup_and_preserves_non_tags() {
        let s = "<!-- x --><SCRIPT>if(a<b)bad()</sCrIpT><style>a{}</style>5 < 8 &amp; 2 > 0";
        assert_eq!(to_text(s), "5 < 8 & 2 > 0");
        assert_eq!(to_text("<script>unterminated"), "");
        let large = format!("{}?", "<script>a<b</script>".repeat(400_000));
        assert_eq!(to_text(&large), "?");
        let cross = format!("{}?", "x".repeat(8191));
        assert_eq!(to_text(&cross), cross);
    }
}
