//! RTF attachments. The parser emits batches of code-page bytes or UTF-16
//! units. Keep runs across batches so a multibyte character or surrogate
//! pair split at the boundary is decoded exactly once.
use encoding_rs::{Encoding, WINDOWS_1252};

const DEPTH: usize = 4096;

#[derive(Clone, Copy)]
#[repr(C)]
struct Scope {
    page: u32,
    fallback: u32,
    hidden: bool,
}

const ROOT: Scope = Scope {
    page: 1252,
    fallback: 1,
    hidden: false,
};

#[derive(Default)]
struct Text {
    output: String,
    page: u32,
    narrow: Vec<u8>,
    wide: Vec<u16>,
}

impl Text {
    fn flush(&mut self) {
        if !self.wide.is_empty() {
            self.output.push_str(&String::from_utf16_lossy(&self.wide));
            self.wide.clear();
        }
        if !self.narrow.is_empty() {
            let encoding = match self.page {
                1252 => WINDOWS_1252,
                65001 => encoding_rs::UTF_8,
                932 => encoding_rs::SHIFT_JIS,
                936 => encoding_rs::GBK,
                949 => encoding_rs::EUC_KR,
                950 => encoding_rs::BIG5,
                id => Encoding::for_label(format!("windows-{id}").as_bytes()).unwrap_or(WINDOWS_1252),
            };
            self.output.push_str(&encoding.decode_without_bom_handling(&self.narrow).0);
            self.narrow.clear();
        }
    }

    fn emit(&mut self, page: u32, unit: u16) {
        if page != self.page {
            self.flush();
            self.page = page;
        }
        if page == 0 {
            self.wide.push(unit);
        } else {
            self.narrow.push(unit as u8);
        }
    }
}

pub(crate) fn to_text(input: &[u8]) -> String {
    let mut text = Text::default();
    if !parse(input, &mut text) {
        return String::new();
    }
    text.flush();
    text.output
}

#[cfg(feature = "blood")]
fn parse(data: &[u8], text: &mut Text) -> bool {
    #[repr(C)]
    #[derive(Default)]
    struct Cursor {
        offset: usize,
        depth: usize,
        skip: u32,
    }
    unsafe extern "C" {
        fn raptor_rtf_read(
            data: *const u8,
            len: usize,
            cursor: *mut Cursor,
            stack: *mut Scope,
            depth: usize,
            out: *mut u32,
            capacity: usize,
        ) -> usize;
    }
    let mut cursor = Cursor::default();
    let mut stack = vec![ROOT; DEPTH];
    let mut units = [0u32; 2048];
    while cursor.offset < data.len() {
        let before = cursor.offset;
        // The export borrows disjoint buffers for this batch only.
        let count = raptor_blood::checked(unsafe {
            raptor_rtf_read(
                data.as_ptr(),
                data.len(),
                &mut cursor,
                stack.as_mut_ptr(),
                stack.len(),
                units.as_mut_ptr(),
                units.len(),
            )
        });
        if cursor.offset <= before || count > units.len() {
            return false;
        }
        for &value in &units[..count] {
            text.emit(value >> 16, value as u16);
        }
    }
    true
}

// Cross-build parser. Read the syntax as plain byte spans interleaved with
// commands. Binary objects are never treated as group markers or text.
#[cfg(not(feature = "blood"))]
fn parse(mut rest: &[u8], text: &mut Text) -> bool {
    fn take_while<'a>(data: &mut &'a [u8], test: fn(&u8) -> bool) -> &'a [u8] {
        let len = data.iter().take_while(|b| test(b)).count();
        let (prefix, tail) = data.split_at(len);
        *data = tail;
        prefix
    }
    let mut frames = vec![ROOT];
    let mut skip = 0u32;
    while let Some((&byte, next)) = rest.split_first() {
        rest = next;
        let scope = *frames.last().unwrap();
        let current = frames.last_mut().unwrap();
        let (page, unit) = match byte {
            b'{' => {
                if frames.len() == DEPTH {
                    return false;
                }
                frames.push(scope);
                skip = 0;
                continue;
            }
            b'}' => {
                if frames.len() > 1 {
                    frames.pop();
                }
                skip = 0;
                continue;
            }
            b'\r' | b'\n' => continue,
            b'\\' => {
                let word = take_while(&mut rest, u8::is_ascii_alphabetic);
                if word.is_empty() {
                    let Some(symbol) = rest.split_off_first() else { break };
                    match *symbol {
                        b'*' => {
                            current.hidden = true;
                            continue;
                        }
                        b'\'' => {
                            let Some(hex) = rest
                                .get(..2)
                                .and_then(|b| std::str::from_utf8(b).ok())
                                .and_then(|s| u8::from_str_radix(s, 16).ok())
                            else {
                                continue;
                            };
                            rest = &rest[2..];
                            (scope.page, u16::from(hex))
                        }
                        b'~' => (0, 32),
                        b'\\' | b'{' | b'}' => (0, u16::from(*symbol)),
                        b'\r' | b'\n' => (0, 10),
                        _ => continue,
                    }
                } else {
                    let argument = rest;
                    if rest.starts_with(b"-") {
                        rest = &rest[1..];
                    }
                    take_while(&mut rest, u8::is_ascii_digit);
                    let number = std::str::from_utf8(&argument[..argument.len() - rest.len()])
                        .ok()
                        .and_then(|s| s.parse::<i64>().ok());
                    rest = rest.strip_prefix(b" ").unwrap_or(rest);
                    match word {
                        b"bin" => {
                            let size = number.unwrap_or_default().max(0) as usize;
                            rest = rest.get(size..).unwrap_or_default();
                            continue;
                        }
                        _ if scope.hidden => continue,
                        b"uc" => {
                            current.fallback = number.unwrap_or(1).clamp(0, 65535) as u32;
                            continue;
                        }
                        b"u" => {
                            if let Some(n @ -32768..=65535) = number {
                                text.emit(0, n as u16);
                                skip = scope.fallback;
                            }
                            continue;
                        }
                        b"ansicpg" => {
                            if let Some(n @ 1..=65535) = number {
                                current.page = n as u32;
                            }
                            continue;
                        }
                        b"tab" | b"cell" => (0, 9),
                        b"row" | b"par" | b"line" | b"page" | b"sect" => (0, 10),
                        b"endash" => (0, 8211),
                        b"emdash" => (0, 8212),
                        b"bullet" => (0, 8226),
                        b"lquote" => (0, 8216),
                        b"rquote" => (0, 8217),
                        b"ldblquote" => (0, 8220),
                        b"rdblquote" => (0, 8221),
                        b"info"
                        | b"fonttbl"
                        | b"stylesheet"
                        | b"colortbl"
                        | b"generator"
                        | b"pict"
                        | b"object"
                        | b"fldinst"
                        | b"listtable"
                        | b"listoverridetable"
                        | b"rsidtbl"
                        | b"themedata"
                        | b"colorschememapping"
                        | b"datastore"
                        | b"latentstyles"
                        | b"xmlnstbl"
                        | b"mmathPr"
                        | b"filetbl"
                        | b"revtbl"
                        | b"pgdsctbl"
                        | b"nonshppict"
                        | b"bkmkstart"
                        | b"bkmkend"
                        | b"xe"
                        | b"tc"
                        | b"datafield"
                        | b"wgrffmtfilter"
                        | b"passwordhash"
                        | b"header"
                        | b"headerl"
                        | b"headerr"
                        | b"headerf"
                        | b"footer"
                        | b"footerl"
                        | b"footerr"
                        | b"footerf" => {
                            current.hidden = true;
                            continue;
                        }
                        _ => continue,
                    }
                }
            }
            raw => (scope.page, u16::from(raw)),
        };
        if !scope.hidden {
            if skip == 0 {
                text.emit(page, unit);
            } else {
                skip -= 1;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destinations_and_legacy_text_are_scoped() {
        let doc=br"{\rtf1\ansi{\fonttbl{\f1 Hide}}{\*\x ignored}{\ansicpg1254 \'fe\'f0}\tab\'e9\par{\field{\fldinst HYPERLINK target}{\fldrslt Display}}\~\{x\}}";
        assert_eq!(to_text(doc), "şğ\té\nDisplay {x}");
    }

    #[test]
    fn unicode_pairs_and_replacements_never_erase_text() {
        assert_eq!(to_text(br"{\rtf1\uc1 A\u-10179?\u-8704? B\u-8704?C}"), "A😀 B�C");
        assert_eq!(to_text(br"{\rtf1\uc1\u351?{\uc0\u287}\u8364\'3f}"), "şğ€");
        let mut data = vec![b'x'; 2047];
        data.extend_from_slice(br"\u-10179?\u-8704?");
        assert_eq!(to_text(&data), format!("{}😀", "x".repeat(2047)));
    }

    #[test]
    fn binary_payloads_and_excess_nesting_are_bounded() {
        assert_eq!(to_text(br"{\rtf1 A{\pict\bin4 }{\\hidden}B}"), "AB");
        assert!(to_text(&vec![b'{'; DEPTH + 8]).is_empty());
        assert_eq!(to_text(br"{\rtf1 Good\bin9999 broken data"), "Good");
    }
}
