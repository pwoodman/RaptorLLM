//! Zip-based documents: Office Open XML (DOCX, XLSX, PPTX), OpenDocument (ODT, ODS, ODP) and EPUB.
use super::html;
use super::xml::{attr, events, unescape, Ev};
use super::zip::{resolve, Zip};

fn need(z: &Zip, name: &str) -> Result<String, String> {
    z.text(name)?.ok_or_else(|| format!("missing {name}"))
}

/// Relationship id -> resolved target for the part `part` (`<dir>/_rels/<file>.rels`).
fn rels(z: &Zip, part: &str) -> Result<Vec<(String, String, String)>, String> {
    let (dir, file) = part.rsplit_once('/').unwrap_or(("", part));
    let path = if dir.is_empty() {
        format!("_rels/{file}.rels")
    } else {
        format!("{dir}/_rels/{file}.rels")
    };
    let Some(x) = z.text(&path)? else { return Ok(Vec::new()) };
    Ok(events(&x)
        .filter_map(|e| match e {
            Ev::Start {
                name: "Relationship",
                attrs,
                ..
            } => Some((
                attr(attrs, "Id")?,
                resolve(part, &attr(attrs, "Target")?),
                attr(attrs, "Type").unwrap_or_default(),
            )),
            _ => None,
        })
        .collect())
}

#[repr(C)]
#[derive(Default)]
struct OfficeRun {
    depth: u64,
    capture: bool,
    drawing: bool,
}

impl OfficeRun {
    #[cfg(feature = "blood")]
    fn tag(&mut self, event: u8, name: &str) -> u8 {
        unsafe extern "C" {
            fn raptor_office_run(state: *mut OfficeRun, event: u8, name: *const u8, len: usize) -> u8;
        }
        raptor_blood::checked(unsafe { raptor_office_run(self, event, name.as_ptr(), name.len()) })
    }

    #[cfg(not(feature = "blood"))]
    fn tag(&mut self, event: u8, name: &str) -> u8 {
        match (event, name) {
            (0 | 1, "w:br" | "w:cr" | "a:br") => return b'\n',
            (0 | 1, "w:tab" | "a:tab") => return b'\t',
            _ => {}
        }
        let Some(local) = name.strip_prefix(if self.drawing { "a:" } else { "w:" }) else {
            return 0;
        };
        match (event, local) {
            (0 | 2, "t") => self.capture = event == 0,
            (0, "tc") => self.depth = self.depth.saturating_add(1),
            (2, "tc") => {
                self.depth = self.depth.saturating_sub(1);
                return 1;
            }
            (2, "tr") => return 2,
            (2, "p") if self.depth == 0 => return b'\n',
            (2, "p") => return b' ',
            _ => {}
        }
        0
    }
}

fn runs_text(xml: &str, drawing: bool) -> String {
    let mut layout = OfficeRun {
        drawing,
        ..Default::default()
    };
    let mut out = String::new();
    for node in events(xml) {
        let action = match node {
            Ev::Start { name, empty, .. } => layout.tag(u8::from(empty), name),
            Ev::End(name) => layout.tag(2, name),
            Ev::Text(content) if layout.capture => {
                out.push_str(&unescape(content));
                continue;
            }
            Ev::Cdata(content) if layout.capture => {
                out.push_str(content);
                continue;
            }
            _ => continue,
        };
        match action {
            0 => {}
            1 | 2 => {
                let (padding, separator) = if action == 1 { (' ', '\t') } else { ('\t', '\n') };
                out.truncate(out.trim_end_matches(padding).len());
                out.push(separator);
            }
            byte => out.push(char::from(byte)),
        }
    }
    out
}

pub(crate) fn docx(z: &Zip) -> Result<String, String> {
    Ok(runs_text(&need(z, "word/document.xml")?, false))
}

fn col_of(reference: &str) -> Option<usize> {
    #[cfg(feature = "blood")]
    let ordinal = {
        unsafe extern "C" {
            fn raptor_sheet_column(reference: *const u8, len: usize) -> u64;
        }
        raptor_blood::checked(unsafe { raptor_sheet_column(reference.as_ptr(), reference.len()) }) as usize
    };
    #[cfg(not(feature = "blood"))]
    let ordinal = {
        let mut index = 0;
        for (offset, byte) in reference.bytes().take_while(u8::is_ascii_alphabetic).enumerate() {
            if offset == 3 {
                return None;
            }
            index = 26 * index + usize::from(byte & 31);
        }
        index
    };
    ordinal.checked_sub(1)
}

fn sheet_gap(next: usize, column: usize) -> usize {
    #[cfg(feature = "blood")]
    {
        unsafe extern "C" {
            fn raptor_sheet_gap(next: u64, column: u64) -> u64;
        }
        raptor_blood::checked(unsafe { raptor_sheet_gap(next as u64, column as u64) }) as usize
    }
    #[cfg(not(feature = "blood"))]
    column.saturating_sub(next).min(64)
}

pub(super) fn push_row(out: &mut String, cells: &mut Vec<(usize, String)>) {
    let last = cells.iter().rposition(|(_, value)| !value.trim().is_empty());
    let mut next = 0;
    for (index, (column, value)) in cells.drain(..).take(last.map_or(0, |i| i + 1)).enumerate() {
        let tabs = usize::from(index != 0) + sheet_gap(next, column);
        out.extend(std::iter::repeat_n('\t', tabs));
        out.push_str(&value.replace(['\t', '\n'], " "));
        next = column.saturating_add(1);
    }
    if last.is_some() {
        out.push('\n');
    }
}

/// One `[sheet NAME]` block per worksheet, a line per row, cells tab-separated (raw stored values: dates show as
/// serial numbers, formulas as their cached result).
pub(crate) fn xlsx(z: &Zip) -> Result<String, String> {
    let mut shared: Vec<String> = Vec::new();
    if let Some(x) = z.text("xl/sharedStrings.xml")? {
        let (mut cur, mut in_t, mut in_ph) = (String::new(), false, false);
        for e in events(&x) {
            match e {
                Ev::Start { name: "si", .. } => cur.clear(),
                Ev::End("si") => shared.push(std::mem::take(&mut cur)),
                Ev::Start {
                    name: "rPh", empty: false, ..
                } => in_ph = true,
                Ev::End("rPh") => in_ph = false,
                Ev::Start {
                    name: "t", empty: false, ..
                } => in_t = !in_ph,
                Ev::End("t") => in_t = false,
                Ev::Text(t) if in_t => cur.push_str(&unescape(t)),
                _ => {}
            }
        }
    }
    let wb = need(z, "xl/workbook.xml")?;
    let rel = rels(z, "xl/workbook.xml")?;
    let mut out = String::new();
    for e in events(&wb) {
        let Ev::Start { name: "sheet", attrs, .. } = e else { continue };
        let name = attr(attrs, "name").unwrap_or_default();
        let Some(rid) = attr(attrs, "r:id") else { continue };
        let Some((_, path, _)) = rel.iter().find(|(id, ..)| *id == rid) else {
            continue;
        };
        let Some(sx) = z.text(path)? else { continue };
        out.push_str(&format!("[sheet {name}]\n"));
        let mut cells: Vec<(usize, String)> = Vec::new();
        let (mut ty, mut col, mut val, mut in_v, mut in_is) = (String::new(), 0usize, String::new(), false, false);
        for e in events(&sx) {
            match e {
                Ev::End("row") => push_row(&mut out, &mut cells),
                Ev::Start { name: "c", attrs, empty } => {
                    ty = attr(attrs, "t").unwrap_or_default();
                    col = attr(attrs, "r")
                        .as_deref()
                        .and_then(col_of)
                        .unwrap_or(cells.last().map_or(0, |c| c.0 + 1));
                    val.clear();
                    if empty {
                        cells.push((col, String::new()));
                    }
                }
                Ev::End("c") => {
                    let v = match ty.as_str() {
                        "s" => val
                            .trim()
                            .parse::<usize>()
                            .ok()
                            .and_then(|i| shared.get(i).cloned())
                            .unwrap_or_default(),
                        "b" => (if val.trim() == "1" { "TRUE" } else { "FALSE" }).to_string(),
                        _ => val.clone(),
                    };
                    cells.push((col, v));
                }
                Ev::Start {
                    name: "v", empty: false, ..
                } => in_v = true,
                Ev::End("v") => in_v = false,
                Ev::Start {
                    name: "is", empty: false, ..
                } => in_is = true,
                Ev::End("is") => in_is = false,
                Ev::Text(t) if in_v || in_is => val.push_str(&unescape(t)),
                _ => {}
            }
        }
        push_row(&mut out, &mut cells);
        out.push('\n');
    }
    Ok(out)
}

/// `[slide N]` blocks in presentation order, with the speaker notes.
pub(crate) fn pptx(z: &Zip) -> Result<String, String> {
    let pres = need(z, "ppt/presentation.xml")?;
    let rel = rels(z, "ppt/presentation.xml")?;
    let mut out = String::new();
    let mut n = 0;
    for e in events(&pres) {
        let Ev::Start {
            name: "p:sldId", attrs, ..
        } = e
        else {
            continue;
        };
        let Some(rid) = attr(attrs, "r:id") else { continue };
        let Some((_, path, _)) = rel.iter().find(|(id, ..)| *id == rid) else {
            continue;
        };
        let Some(sx) = z.text(path)? else { continue };
        n += 1;
        out.push_str(&format!("[slide {n}]\n"));
        out.push_str(runs_text(&sx, true).trim());
        out.push('\n');
        let notes = rels(z, path)?.into_iter().find(|(_, _, ty)| ty.ends_with("/notesSlide"));
        if let Some((_, np, _)) = notes {
            if let Some(nx) = z.text(&np)? {
                // The notes page repeats the slide number in a field: drop a lone number.
                let t = runs_text(&nx, true);
                let t: Vec<&str> = t
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty() && l.parse::<u32>().is_err())
                    .collect();
                if !t.is_empty() {
                    out.push_str("Notes: ");
                    out.push_str(&t.join("\n"));
                    out.push('\n');
                }
            }
        }
        out.push('\n');
    }
    Ok(out)
}

/// OpenDocument `content.xml`: paragraphs and headings on lines; spreadsheets as `[sheet NAME]` blocks of
/// tab-separated rows; presentations as `[slide N]` blocks with the speaker notes.
pub(crate) fn odf(z: &Zip, kind: &str) -> Result<String, String> {
    let x = need(z, "content.xml")?;
    let sheet = kind == "spreadsheet";
    let mut out = String::new();
    let (mut cells, mut cell, mut in_cell, mut cell_rep) = (Vec::<(usize, String)>::new(), String::new(), 0usize, 1usize);
    let (mut col, mut row_rep, mut slide) = (0usize, 1usize, 0usize);
    let mut notes_at: Option<usize> = None;
    let mut row_start = 0usize;
    for e in events(&x) {
        match e {
            Ev::Start {
                name: "presentation:notes",
                empty: false,
                ..
            } => notes_at = Some(out.len()),
            Ev::End("presentation:notes") => {
                // The notes page's text was written to `out`: label it like the PPTX speaker notes.
                if let Some(at) = notes_at.take() {
                    let t = out.split_off(at.min(out.len()));
                    let t: Vec<&str> = t.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                    if !t.is_empty() {
                        out.push_str("Notes: ");
                        out.push_str(&t.join("\n"));
                        out.push('\n');
                    }
                }
            }
            Ev::Start { name: "draw:page", .. } => {
                slide += 1;
                out.push_str(&format!("\n[slide {slide}]\n"));
            }
            Ev::Start {
                name: "table:table",
                attrs,
                ..
            } if sheet => {
                out.push_str(&format!("[sheet {}]\n", attr(attrs, "table:name").unwrap_or_default()));
            }
            Ev::End("table:table") if sheet => out.push('\n'),
            Ev::Start {
                name: "table:table-row",
                attrs,
                ..
            } => {
                row_rep = attr(attrs, "table:number-rows-repeated")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1)
                    .min(1000);
                col = 0;
                row_start = out.len();
            }
            Ev::End("table:table-row") => {
                if sheet {
                    let line_start = out.len();
                    push_row(&mut out, &mut cells);
                    // A repeated row with content is written out again (empty repeats were dropped by push_row).
                    let line = out[line_start..].to_string();
                    for _ in 1..row_rep.min(100) {
                        if !line.is_empty() {
                            out.push_str(&line);
                        }
                    }
                } else {
                    while out.len() > row_start && out.ends_with(['\t', ' ']) {
                        out.pop();
                    }
                    out.push('\n');
                }
            }
            Ev::Start {
                name: "table:table-cell" | "table:covered-table-cell",
                attrs,
                empty,
            } => {
                cell_rep = attr(attrs, "table:number-columns-repeated")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                cell.clear();
                if empty {
                    col = col.saturating_add(cell_rep);
                } else {
                    in_cell += 1;
                }
            }
            Ev::End("table:table-cell" | "table:covered-table-cell") => {
                in_cell = in_cell.saturating_sub(1);
                let v = cell.trim().to_string();
                if sheet {
                    if !v.is_empty() {
                        for k in 0..sheet_gap(0, cell_rep) {
                            cells.push((col.saturating_add(k), v.clone()));
                        }
                    }
                } else {
                    out.push_str(&v);
                    out.push('\t');
                }
                col = col.saturating_add(cell_rep);
            }
            Ev::End("text:p" | "text:h") => {
                if in_cell > 0 {
                    cell.push(' ');
                } else {
                    out.push('\n');
                }
            }
            Ev::Start { name: "text:s", attrs, .. } => {
                let n = attr(attrs, "text:c").and_then(|v| v.parse().ok()).unwrap_or(1usize).min(64);
                (if in_cell > 0 { &mut cell } else { &mut out }).push_str(&" ".repeat(n));
            }
            Ev::Start { name: "text:tab", .. } => (if in_cell > 0 { &mut cell } else { &mut out }).push('\t'),
            Ev::Start {
                name: "text:line-break", ..
            } => (if in_cell > 0 { &mut cell } else { &mut out }).push('\n'),
            Ev::Text(t) => {
                let t = unescape(t);
                // Text between elements is indentation unless inside a paragraph; ODF keeps real spaces in text:s.
                if !t.trim().is_empty() || !t.contains('\n') {
                    (if in_cell > 0 { &mut cell } else { &mut out }).push_str(&t);
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// The chapters of an EPUB in reading order (the OPF spine), each through the HTML converter.
pub(crate) fn epub(z: &Zip) -> Result<String, String> {
    let container = need(z, "META-INF/container.xml")?;
    let opf_path = events(&container)
        .find_map(|e| match e {
            Ev::Start {
                name: "rootfile", attrs, ..
            } => attr(attrs, "full-path"),
            _ => None,
        })
        .ok_or("EPUB without a rootfile")?;
    let opf = need(z, &opf_path)?;
    let mut manifest: Vec<(String, String)> = Vec::new();
    let mut spine: Vec<String> = Vec::new();
    let (mut title, mut in_title) = (String::new(), false);
    for e in events(&opf) {
        match e {
            Ev::Start {
                name: "item" | "opf:item",
                attrs,
                ..
            } => {
                if let (Some(id), Some(href)) = (attr(attrs, "id"), attr(attrs, "href")) {
                    manifest.push((id, resolve(&opf_path, &href)));
                }
            }
            Ev::Start {
                name: "itemref" | "opf:itemref",
                attrs,
                ..
            } => spine.extend(attr(attrs, "idref")),
            Ev::Start {
                name: "dc:title",
                empty: false,
                ..
            } => in_title = title.is_empty(),
            Ev::End("dc:title") => in_title = false,
            Ev::Text(t) if in_title => title.push_str(&unescape(t)),
            _ => {}
        }
    }
    let mut out = String::new();
    if !title.trim().is_empty() {
        out.push_str(title.trim());
        out.push_str("\n\n");
    }
    for id in spine {
        let Some((_, path)) = manifest.iter().find(|(i, _)| *i == id) else {
            continue;
        };
        if let Some(h) = z.text(path)? {
            out.push_str(&html::to_text(&h));
            out.push_str("\n\n");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn office_text_uses_the_active_namespace_and_preserves_cell_structure() {
        let word = "<w:tr><w:tc><w:p><w:t>a&amp;b</w:t></w:p></w:tc><w:tc><w:t><![CDATA[x]]></w:t></w:tc></w:tr>";
        assert_eq!(runs_text(word, false), "a&b\tx\n");
        assert_eq!(runs_text(word, true), "");
        assert_eq!(runs_text("<a:p><a:t>x</a:t><a:br/><a:t>y</a:t><a:tab/></a:p>", true), "x\ny\t\n");
    }

    #[test]
    fn sheet_columns_are_bounded_across_repeats_and_backward_jumps() {
        let mut cells = vec![(usize::MAX, "a".into()), (0, "b\nc".into()), (1, " ".into())];
        let mut row = String::new();
        push_row(&mut row, &mut cells);
        assert_eq!(row, format!("{}a\tb c\n", "\t".repeat(64)));
        assert!(cells.is_empty());
        assert_eq!(col_of("aa7"), Some(26));
    }

    #[test]
    fn cell_references_stay_within_excels_columns() {
        assert_eq!(col_of("A1"), Some(0));
        assert_eq!(col_of("C7"), Some(2));
        assert_eq!(col_of("AA3"), Some(26));
        assert_eq!(col_of("XFD1"), Some(16383));
        // Not a cell reference: no panic (overflow), no trillion-column row.
        assert_eq!(col_of("ABCD1"), None);
        assert_eq!(col_of(&format!("{}1", "Z".repeat(40))), None);
        assert_eq!(col_of("7"), None);
    }
}
