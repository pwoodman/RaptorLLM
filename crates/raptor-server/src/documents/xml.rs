//! Borrow the original spelling of Office and EPUB markup. The pull reader
//! validates element boundaries and never dereferences a DTD or network URL.
use quick_xml::{
    escape::{resolve_html5_entity, unescape_with},
    events::{BytesStart, Event},
    Reader,
};

#[derive(Debug, PartialEq)]
pub(super) enum Ev<'a> {
    Text(&'a str),
    Cdata(&'a str),
    End(&'a str),
    Start { name: &'a str, attrs: &'a str, empty: bool },
}

pub(super) fn events(source: &str) -> impl Iterator<Item = Ev<'_>> {
    let input = source.strip_prefix('\u{feff}').unwrap_or(source);
    let mut reader = Reader::from_str(input);
    reader.config_mut().allow_dangling_amp = true;
    std::iter::from_fn(move || loop {
        let offset = reader.buffer_position() as usize;
        let event = reader.read_event().ok()?;
        let span = input.get(offset..reader.buffer_position() as usize)?;
        return Some(match event {
            Event::Start(ref tag) | Event::Empty(ref tag) => {
                let body = span.strip_prefix('<')?.get(..tag.len())?;
                let (name, attrs) = body.split_at_checked(tag.name().as_ref().len())?;
                Ev::Start {
                    name,
                    attrs,
                    empty: matches!(event, Event::Empty(_)),
                }
            }
            Event::End(_) => Ev::End(span.strip_prefix("</")?.strip_suffix('>')?.trim_end()),
            Event::CData(_) => Ev::Cdata(span.strip_prefix("<![CDATA[")?.strip_suffix("]]>")?),
            Event::Text(_) | Event::GeneralRef(_) => Ev::Text(span),
            Event::Eof => return None,
            _ => continue,
        });
    })
    .fuse()
}

pub(super) fn attr(attrs: &str, key: &str) -> Option<String> {
    let tag = BytesStart::from_content(attrs, 0);
    let mut entries = tag.attributes();
    let field = entries
        .with_checks(false)
        .flatten()
        .find(|entry| entry.key.as_ref() == key.as_bytes())?;
    Some(unescape(std::str::from_utf8(&field.value).ok()?))
}

/// Decode each reference independently so an unknown entity cannot suppress
/// valid entities elsewhere in the same paragraph. No recursive expansion.
pub(super) fn unescape(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut pieces = text.split('&');
    output.push_str(pieces.next().unwrap_or_default());
    for piece in pieces {
        if let Some((entity, tail)) = piece.split_once(';') {
            if entity.len() <= 32 {
                if entity == "nbsp" {
                    output.push(' ');
                    output.push_str(tail);
                    continue;
                }
                let reference = format!("&{entity};");
                if let Ok(decoded) = unescape_with(&reference, resolve_html5_entity) {
                    output.push_str(&decoded);
                    output.push_str(tail);
                    continue;
                }
            }
        }
        output.push('&');
        output.push_str(piece);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qualified_names_cdata_and_escaped_text() {
        let xml = "\u{feff}<?xml version='1.0'?><!--ignore--><w:p r:id='a&gt;b' x=\" > \"><w:br/>? &amp; ?<![CDATA[<literal>]]></w:p>";
        let mut scan = events(xml);
        let Some(Ev::Start {
            name: "w:p",
            attrs,
            empty: false,
        }) = scan.next()
        else {
            panic!("missing paragraph")
        };
        assert_eq!(attr(attrs, "r:id").as_deref(), Some("a>b"));
        assert_eq!(attr(attrs, "x").as_deref(), Some(" > "));
        assert_eq!(attr(attrs, "id"), None);
        assert!(matches!(
            scan.next(),
            Some(Ev::Start {
                name: "w:br",
                empty: true,
                ..
            })
        ));
        let mut out = String::new();
        for token in scan {
            match token {
                Ev::Text(s) => out.push_str(&unescape(s)),
                Ev::Cdata(s) => out.push_str(s),
                Ev::End(name) => assert_eq!(name, "w:p"),
                _ => panic!("unexpected markup"),
            }
        }
        assert_eq!(out, "? & ?<literal>");
    }

    #[test]
    fn references_do_not_expand_recursively_or_read_external_resources() {
        assert_eq!(unescape("&amp;lt; &#x41;&#66;&nbsp;&bogus; &"), "&lt; AB &bogus; &");
        let source = "<!DOCTYPE doc [<!ENTITY local SYSTEM 'file:///never'>]><doc>&local;</doc>";
        let text: String = events(source)
            .filter_map(|event| match event {
                Ev::Text(s) => Some(unescape(s)),
                _ => None,
            })
            .collect();
        assert_eq!(text, "&local;");
    }
}
