use eframe::egui::{
    self,
    text::{LayoutJob, TextFormat},
    Color32, FontId, Ui,
};

#[derive(Debug, PartialEq)]
enum Block<'a> {
    Text(&'a str),
    Code { language: &'a str, body: &'a str },
}

#[cfg(feature = "blood")]
fn blocks(mut input: &str) -> Vec<Block<'_>> {
    unsafe extern "C" {
        fn raptor_message_block(text: *const u8, len: usize, span: *mut usize, n: usize) -> bool;
    }
    let mut result = Vec::new();
    while !input.is_empty() {
        let mut span = [0; 4];
        if !raptor_blood::checked(unsafe { raptor_message_block(input.as_ptr(), input.len(), span.as_mut_ptr(), span.len()) }) {
            result.push(Block::Text(input));
            break;
        }
        let [start, code, end, next] = span;
        if start > 0 {
            result.push(Block::Text(&input[..start]));
        }
        result.push(Block::Code {
            language: input[start + 3..code - 1].trim(),
            body: &input[code..end],
        });
        input = &input[next..];
    }
    result
}

#[cfg(not(feature = "blood"))]
fn blocks(input: &str) -> Vec<Block<'_>> {
    let mut result = Vec::new();
    let mut rest = input;
    while let Some(start) = rest.find("```") {
        if start > 0 {
            result.push(Block::Text(&rest[..start]));
        }
        let fenced = &rest[start + 3..];
        let Some(header_end) = fenced.find('\n') else {
            result.push(Block::Text(&rest[start..]));
            return result;
        };
        let language = fenced[..header_end].trim();
        let code = &fenced[header_end + 1..];
        let Some(end) = code.find("```") else {
            result.push(Block::Code { language, body: code });
            return result;
        };
        let body = code[..end].strip_suffix('\n').unwrap_or(&code[..end]);
        let body = body.strip_suffix('\r').unwrap_or(body);
        result.push(Block::Code { language, body });
        rest = &code[end + 3..];
    }
    if !rest.is_empty() {
        result.push(Block::Text(rest));
    }
    result
}

#[cfg(feature = "blood")]
fn paint_text(text: &str, language: Option<&str>) -> (LayoutJob, Vec<String>) {
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Run {
        start: usize,
        end: usize,
        next: usize,
        rgb: u32,
        style: u32,
    }
    unsafe extern "C" {
        fn raptor_paint_text(
            text: *const u8,
            n: usize,
            offset: usize,
            code: bool,
            lang: *const u8,
            m: usize,
            runs: *mut Run,
            cap: usize,
        ) -> usize;
    }
    let mut job = LayoutJob::default();
    let mut links = Vec::new();
    let mut offset = 0;
    let lang = language.unwrap_or_default().to_ascii_lowercase();
    let mut runs = [Run::default(); 128];
    while offset < text.len() {
        let n = raptor_blood::checked(unsafe {
            raptor_paint_text(
                text.as_ptr(),
                text.len(),
                offset,
                language.is_some(),
                lang.as_ptr(),
                lang.len(),
                runs.as_mut_ptr(),
                runs.len(),
            )
        });
        assert!((1..=runs.len()).contains(&n), "invalid text layout");
        for run in &runs[..n] {
            assert!(run.next > offset && run.next <= text.len());
            let raw = &text[run.start..run.end];
            let combined;
            let content = match run.style {
                4 => {
                    let url = &text[run.end + 2..run.next - 1];
                    links.push(url.to_owned());
                    combined = format!("{raw} ({url})");
                    combined.as_str()
                }
                5 => "\u{2022} ",
                _ => raw,
            };
            let font_id = match (language.is_some(), run.style) {
                (true, _) => FontId::monospace(14.),
                (_, 1) => FontId::monospace(16.),
                (_, 2) => FontId::proportional(17.),
                _ => FontId::proportional(16.),
            };
            let [_, r, g, b] = run.rgb.to_be_bytes();
            job.append(
                content,
                0.,
                TextFormat {
                    font_id,
                    color: Color32::from_rgb(r, g, b),
                    italics: run.style == 3,
                    ..Default::default()
                },
            );
            offset = run.next;
        }
    }
    (job, links)
}

#[cfg(feature = "blood")]
fn format_text(text: &str) -> (LayoutJob, Vec<String>) {
    paint_text(text, None)
}

#[cfg(feature = "blood")]
fn highlighted_code(code: &str, language: &str) -> LayoutJob {
    paint_text(code, Some(language)).0
}

#[cfg(not(feature = "blood"))]
fn link_at(text: &str) -> Option<(&str, &str, usize)> {
    if !text.starts_with('[') {
        return None;
    }
    let close = text.find("](")?;
    let end = text[close + 2..].find(')')? + close + 2;
    if close == 1 || end == close + 2 || text[..end].contains('\n') {
        return None;
    }
    Some((&text[1..close], &text[close + 2..end], end + 1))
}

#[cfg(not(feature = "blood"))]
fn append_inline(job: &mut LayoutJob, text: &str, links: &mut Vec<String>) {
    let mut remaining = text;
    while !remaining.is_empty() {
        let (marker, monospace, italic, bold) = if remaining.starts_with("**") {
            ("**", false, false, true)
        } else if remaining.starts_with("__") {
            ("__", false, false, true)
        } else if remaining.starts_with('`') {
            ("`", true, false, false)
        } else if remaining.starts_with('*') {
            ("*", false, true, false)
        } else if remaining.starts_with('_') {
            ("_", false, true, false)
        } else {
            ("", false, false, false)
        };
        if !marker.is_empty() {
            if let Some(end) = remaining[marker.len()..].find(marker) {
                let content = &remaining[marker.len()..marker.len() + end];
                if !content.is_empty() {
                    job.append(
                        content,
                        0.0,
                        TextFormat {
                            font_id: if monospace {
                                FontId::monospace(16.)
                            } else {
                                FontId::proportional(if bold { 17. } else { 16. })
                            },
                            color: if monospace {
                                Color32::from_rgb(255, 220, 150)
                            } else if bold {
                                Color32::from_rgb(180, 236, 230)
                            } else {
                                Color32::WHITE
                            },
                            italics: italic,
                            ..Default::default()
                        },
                    );
                    remaining = &remaining[marker.len() + end + marker.len()..];
                    continue;
                }
            }
        }
        if let Some((label, url, consumed)) = link_at(remaining) {
            let content = format!("{label} ({url})");
            job.append(
                &content,
                0.0,
                TextFormat {
                    font_id: FontId::proportional(16.),
                    color: Color32::from_rgb(126, 235, 220),
                    ..Default::default()
                },
            );
            links.push(url.to_owned());
            remaining = &remaining[consumed..];
            continue;
        }
        let len = remaining.chars().next().unwrap().len_utf8();
        job.append(
            &remaining[..len],
            0.0,
            TextFormat {
                font_id: FontId::proportional(16.),
                color: Color32::WHITE,
                ..Default::default()
            },
        );
        remaining = &remaining[len..];
    }
}

#[cfg(not(feature = "blood"))]
fn format_text(text: &str) -> (LayoutJob, Vec<String>) {
    let mut job = LayoutJob::default();
    let mut links = Vec::new();
    for line in text.split_inclusive('\n') {
        let indentation = line.len() - line.trim_start_matches([' ', '\t']).len();
        let (indent, content) = line.split_at(indentation);
        let content = content
            .strip_prefix("- ")
            .or_else(|| content.strip_prefix("* "))
            .or_else(|| content.strip_prefix("+ "));
        if let Some(content) = content {
            append_inline(&mut job, indent, &mut links);
            append_inline(&mut job, "• ", &mut links);
            append_inline(&mut job, content, &mut links);
        } else {
            append_inline(&mut job, line, &mut links);
        }
    }
    (job, links)
}

#[cfg(not(feature = "blood"))]
fn highlighted_code(code: &str, language: &str) -> LayoutJob {
    let mut job = LayoutJob::default();
    let known = matches!(
        language.to_ascii_lowercase().as_str(),
        "rust" | "rs" | "python" | "py" | "javascript" | "js" | "json"
    );
    let python = matches!(language.to_ascii_lowercase().as_str(), "python" | "py");
    let mut rest = code;
    while !rest.is_empty() {
        let first = rest.chars().next().unwrap();
        let (end, color) = if known && (rest.starts_with("//") || (python && first == '#')) {
            (rest.find('\n').unwrap_or(rest.len()), Color32::from_rgb(141, 166, 152))
        } else if known && (first == '"' || first == '\'') {
            let mut escaped = false;
            let mut end = first.len_utf8();
            for ch in rest[first.len_utf8()..].chars() {
                end += ch.len_utf8();
                if ch == first && !escaped {
                    break;
                }
                if ch == '\n' {
                    break;
                }
                escaped = ch == '\\' && !escaped;
            }
            (end, Color32::from_rgb(190, 220, 157))
        } else if known && (first.is_alphabetic() || first == '_') {
            let end = rest.find(|c: char| !c.is_alphanumeric() && c != '_').unwrap_or(rest.len());
            let word = &rest[..end];
            let keyword = matches!(
                word,
                "fn" | "let"
                    | "mut"
                    | "pub"
                    | "struct"
                    | "impl"
                    | "use"
                    | "def"
                    | "class"
                    | "return"
                    | "if"
                    | "else"
                    | "for"
                    | "in"
                    | "const"
                    | "function"
                    | "true"
                    | "false"
                    | "null"
                    | "self"
                    | "async"
                    | "await"
                    | "match"
            );
            (
                end,
                if keyword {
                    Color32::from_rgb(202, 186, 255)
                } else {
                    Color32::WHITE
                },
            )
        } else if known && first.is_ascii_digit() {
            let end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_')
                .unwrap_or(rest.len());
            (end, Color32::from_rgb(255, 206, 145))
        } else {
            (first.len_utf8(), Color32::WHITE)
        };
        job.append(
            &rest[..end],
            0.0,
            TextFormat {
                font_id: FontId::monospace(14.),
                color,
                ..Default::default()
            },
        );
        rest = &rest[end..];
    }
    job
}

pub(super) fn show(ui: &mut Ui, input: &str) {
    for block in blocks(input) {
        match block {
            Block::Text(text) => {
                let (formatted, links) = format_text(text);
                ui.add(egui::Label::new(formatted).wrap().selectable(true));
                for (index, link) in links.iter().enumerate() {
                    if ui.small_button(format!("Copy link {}", index + 1)).on_hover_text(link).clicked() {
                        ui.ctx().copy_text(link.clone());
                    }
                }
            }
            Block::Code { language, body } => {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(17, 26, 35))
                    .inner_margin(8)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.weak(if language.is_empty() { "Code" } else { language });
                            if ui.button("Copy code").clicked() {
                                ui.ctx().copy_text(body.to_owned());
                            }
                        });
                        ui.add(egui::Label::new(highlighted_code(body, language)).wrap().selectable(true));
                    });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_fences_preserve_language_and_body() {
        assert_eq!(
            blocks("Before\n```rust\nlet x = 1;\n```\nAfter"),
            vec![
                Block::Text("Before\n"),
                Block::Code {
                    language: "rust",
                    body: "let x = 1;"
                },
                Block::Text("\nAfter"),
            ]
        );
        assert_eq!(blocks("```plain"), vec![Block::Text("```plain")]);
        assert_eq!(
            blocks("```\npartial"),
            vec![Block::Code {
                language: "",
                body: "partial"
            }]
        );
        assert_eq!(
            blocks("```rust\nline\n\n```\n"),
            vec![
                Block::Code {
                    language: "rust",
                    body: "line\n"
                },
                Block::Text("\n"),
            ]
        );
    }

    #[test]
    fn inline_markup_never_interprets_html_or_opens_links() {
        let (rendered, links) = format_text("**bold** `code` *italic* [label](https://example.test) <b>x</b>");
        assert_eq!(rendered.text, "bold code italic label (https://example.test) <b>x</b>");
        assert_eq!(links, ["https://example.test"]);
        assert!(rendered.sections.iter().any(|s| s.format.italics));
        assert!(rendered.sections.iter().any(|s| s.format.font_id == FontId::monospace(16.)));
        assert!(rendered.sections.iter().any(|s| s.format.font_id == FontId::proportional(17.)));
    }

    #[test]
    fn lists_links_and_unmatched_markup_remain_readable() {
        let (rendered, links) = format_text("- **first**\n  * second\n1. third\n[bad](\n[秘密](custom:値)");
        assert_eq!(rendered.text, "• first\n  • second\n1. third\n[bad](\n秘密 (custom:値)");
        assert_eq!(links, ["custom:値"]);
        assert_eq!(format_text("`unfinished *text").0.text, "`unfinished *text");
    }

    #[test]
    fn highlights_tokens_without_changing_code() {
        let input = "let x=42; // comment\nprintln!(\"hello\");";
        let rust = highlighted_code(input, "rust");
        assert_eq!(rust.text, input);
        assert!(rust.sections.iter().any(|s| s.format.color == Color32::from_rgb(202, 186, 255)));
        assert!(rust.sections.iter().any(|s| s.format.color == Color32::from_rgb(141, 166, 152)));
        assert!(rust.sections.iter().any(|s| s.format.color == Color32::from_rgb(190, 220, 157)));
        let plain = highlighted_code(input, "unknown");
        assert!(plain.sections.iter().all(|s| s.format.color == Color32::WHITE));
    }

    #[test]
    fn renders_text_and_fenced_code_headlessly() {
        let ctx = egui::Context::default();
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                show(ui, "**Example**\n- [link](https://example.test)\n```rust\nlet value = 1;\n```");
            });
        });
    }
}
