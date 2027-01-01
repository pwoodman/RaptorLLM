//! Model settings in the router preset format documented in CONFIGURATION.md.
use std::{collections::BTreeMap, path::Path};

type Settings = BTreeMap<String, String>;

#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct Presets {
    pub defaults: Settings,
    pub models: BTreeMap<String, Settings>,
}

impl Presets {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path).map_or_else(|_| Self::default(), |source| Self::parse(&source))
    }

    pub fn get(&self, model: &str, key: &str) -> Option<&str> {
        self.models
            .get(model)
            .and_then(|settings| settings.get(key))
            .or_else(|| self.defaults.get(key))
            .map(String::as_str)
    }

    pub fn resolve(&self, model: &str) -> Settings {
        self.defaults
            .iter()
            .chain(self.models.get(model).into_iter().flatten())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    pub fn parse(text: &str) -> Self {
        let mut table = Self::default();
        let mut active: Option<String> = None;
        visit(text, |name, value| {
            if let Some(v) = value {
                if let Some(section) = active.as_deref() {
                    let settings = if section == "*" {
                        Some(&mut table.defaults)
                    } else {
                        table.models.get_mut(section)
                    };
                    if let Some(settings) = settings {
                        settings.insert(name.to_owned(), v.to_owned());
                    }
                }
            } else {
                if name != "*" {
                    table.models.entry(name.to_owned()).or_default();
                }
                active = Some(name.to_owned());
            }
        });
        table
    }
}

#[cfg(feature = "blood")]
fn visit(source: &str, mut emit: impl FnMut(&str, Option<&str>)) {
    #[derive(Clone, Copy, Default)]
    #[repr(C)]
    struct Entry {
        section: bool,
        key_end: usize,
        value_end: usize,
    }

    unsafe extern "C" {
        fn raptor_presets(input: *const u8, len: usize, text: *mut u8, space: usize, entries: *mut Entry, count: usize) -> usize;
    }
    let mut data = vec![0; source.len()];
    let mut entries = vec![Entry::default(); source.lines().count()];
    // Input is immutable, and both exclusive outputs live for the entire call.
    let n = raptor_blood::checked(unsafe {
        raptor_presets(
            source.as_ptr(),
            source.len(),
            data.as_mut_ptr(),
            data.len(),
            entries.as_mut_ptr(),
            entries.len(),
        )
    });
    let bytes = std::str::from_utf8(&data).expect("preset parser must retain UTF-8");
    let mut offset = 0;
    for entry in &entries[..n] {
        let name = &bytes[offset..entry.key_end];
        emit(name, (!entry.section).then(|| &bytes[entry.key_end..entry.value_end]));
        offset = entry.value_end;
    }
}

#[cfg(not(feature = "blood"))]
fn visit(source: &str, mut emit: impl FnMut(&str, Option<&str>)) {
    for line in source.lines().map(str::trim).filter(|s| !s.starts_with([';', '#'])) {
        if let Some(title) = line.strip_prefix('[').and_then(|tail| tail.strip_suffix(']')) {
            emit(title.trim(), None);
        } else if let Some((key, data)) = line.split_once('=') {
            emit(key.trim(), Some(data.trim()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layered_configuration_keeps_unknown_fields_and_empty_sections() {
        let p = Presets::parse("version=1\r\n[ * ]\r\ntemp=.5\r\npath=a=b ; data\r\n[ A ]\ntemp=.2\n[empty]\n[A]\n#temp=.1\n; temp=.4\ntemp=0\n[?]\nx=?\n[*]\nmax=20");
        assert_eq!(p.get("A", "temp"), Some("0"));
        assert_eq!(p.get("a", "temp"), Some(".5"));
        assert_eq!(p.get("A", "path"), Some("a=b ; data"));
        assert_eq!(p.get("A", "version"), None);
        assert!(p.models["empty"].is_empty());
        assert_eq!(p.resolve("unknown"), p.defaults);
        assert_eq!(p.resolve("?")["x"], "?");
        assert_eq!(p.resolve("A")["max"], "20");
    }

    #[test]
    fn literal_delimiters_and_blanks_are_preserved() {
        let p = Presets::parse("[*]\nx=1\n[]\nx=\n=m\n[name]\nfile=?=?\n[ * ]\nx=2");
        assert_eq!(p.get("", "x"), Some(""));
        assert_eq!(p.get("", ""), Some("m"));
        assert_eq!(p.get("name", "file"), Some("?=?"));
        assert_eq!(p.get("name", "x"), Some("2"));
    }
}
