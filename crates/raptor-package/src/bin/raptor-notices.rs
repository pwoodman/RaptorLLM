//! Collect licence texts from the locked, target-specific runtime dependency tree.
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fmt::Write,
    fs,
    path::Path,
    process::Command,
};

fn output(program: &str, args: &[&str]) -> Result<String> {
    let result = Command::new(program).args(args).output()?;
    ensure!(
        result.status.success(),
        "{program} failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(String::from_utf8(result.stdout)?)
}

// Some published crates omit their repository's licence. Select only the
// reviewed releases. Sources and revisions are in notices/SOURCES.md.
fn repository_notice(name: &str, version: &str) -> Option<&'static str> {
    Some(match (name, version) {
        ("clipboard-win", "5.5.1") => include_str!("../../notices/clipboard-win-LICENSE"),
        ("delegate", "0.13.5") => include_str!("../../notices/delegate-LICENSE-MIT"),
        ("ecolor" | "eframe" | "egui" | "egui-winit" | "egui_glow" | "emath" | "epaint" | "epaint_default_fonts", "0.32.3") => {
            include_str!("../../notices/ecolor-LICENSE-MIT")
        }
        ("opus-decoder", "0.1.1") => include_str!("../../notices/opus-decoder-LICENSE-MIT"),
        ("profiling", "1.0.18") => include_str!("../../notices/profiling-LICENSE-MIT"),
        ("winapi-x86_64-pc-windows-gnu", "0.4.0") => include_str!("../../notices/winapi-LICENSE-MIT"),
        ("pageant", "0.2.5") | ("russh", "0.67.1") | ("russh-cryptovec", "0.66.2") | ("russh-util", "0.66.0") => {
            include_str!("../../notices/russh-LICENSE.txt")
        }
        _ => return None,
    })
}

// The published MIT manifests do not list all upstream contributors.
// See notices/SOURCES.md for the links found in the locked sources.
fn add_supplemental_notices(name: &str, version: &str, owners: &mut BTreeMap<String, BTreeSet<String>>) -> Result<()> {
    let mut add = |label: &str, text: &str| {
        owners
            .entry(text.replace("\r\n", "\n").trim().to_owned())
            .or_default()
            .insert(format!("{name} {version} ({label})"));
    };
    match name {
        "mslnk" => {
            ensure!(version == "0.1.8", "Unreviewed mslnk version {version}");
            add(
                "lnk-rs by Lily Hopkins and Simon Buchan, https://github.com/lilopkins/lnk-rs",
                include_str!("../../notices/lnk-rs-LICENSE"),
            );
        }
        "pdf-extract" => {
            ensure!(version == "0.12.1", "Unreviewed pdf-extract version {version}");
            add("Adobe Glyph List", include_str!("../../notices/agl-LICENSE.txt"));
            add(
                "generated glyph data includes mappings from Apache PDFBox additional.txt",
                include_str!("../../notices/pdfbox-NOTICE.txt"),
            );
            add("Apache PDFBox glyph data", include_str!("../../notices/russh-LICENSE.txt"));
        }
        _ => (),
    }
    Ok(())
}

fn add_font_notices(name: &str, version: &str, dir: &Path, owners: &mut BTreeMap<String, BTreeSet<String>>) -> Result<()> {
    if name != "epaint_default_fonts" {
        return Ok(());
    }
    ensure!(version == "0.32.3", "Unreviewed epaint_default_fonts version {version}");
    for filename in ["OFL.txt", "UFL.txt", "Hack-Regular.txt", "emoji-icon-font-mit-license.txt"] {
        let path = dir.join("fonts").join(filename);
        let body = fs::read_to_string(&path).with_context(|| format!("Required font notice unavailable: {}", path.display()))?;
        ensure!(!body.trim().is_empty(), "Required font notice is empty: {}", path.display());
        owners.entry(body).or_default().insert(format!("{name} {version} ({filename})"));
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let dest = args.next().context("Usage: raptor-notices OUTPUT [TARGET_TRIPLE]")?;
    let rust = output("rustc", &["-vV"])?;
    let target = args
        .next()
        .or_else(|| rust.lines().find_map(|s| s.strip_prefix("host: ")).map(String::from))
        .context("No host triple")?;
    let tree = output(
        "cargo",
        &[
            "tree",
            "--locked",
            "-p",
            "raptor-app",
            "-p",
            "raptor-package",
            "-e",
            "normal",
            "--target",
            &target,
            "--prefix",
            "none",
            "-f",
            "{p}",
        ],
    )?;
    let used: BTreeSet<_> = tree
        .lines()
        .filter_map(|line| {
            let mut p = line.split_whitespace();
            Some((p.next()?, p.next()?.strip_prefix('v')?))
        })
        .collect();
    let meta: Value = serde_json::from_str(&output(
        "cargo",
        &["metadata", "--locked", "--format-version", "1", "--filter-platform", &target],
    )?)?;
    let mut packages = BTreeMap::new();
    for p in meta["packages"].as_array().context("No package metadata")? {
        let key = (
            p["name"].as_str().context("Missing name")?,
            p["version"].as_str().context("Missing version")?,
        );
        if !p["source"].is_null() && used.contains(&key) {
            packages.insert(key, p);
        }
    }
    ensure!(!packages.is_empty(), "No third-party packages");
    let mut notices = format!(
        "{}\n\nQuantization tables from ggml, llama.cpp b13865\n\
         https://github.com/ggml-org/llama.cpp/blob/b13865/ggml/src/ggml-common.h\n\n{}\n\n\
         RaptorLLM includes the following third-party Rust crates. Their source code is available from the\n\
         linked repositories and from https://crates.io.\n\n",
        include_str!("../../../../LICENSE"),
        include_str!("../../../raptor-gguf/LICENSE-ggml")
    );
    let mut owners: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut missing = Vec::new();
    for ((name, version), p) in &packages {
        let label = format!("{name} {version}");
        let license = p["license"].as_str().unwrap_or("see licence file");
        let repository = p["repository"].as_str().unwrap_or_default();
        writeln!(
            notices,
            "- {label} ({license}) {repository}\n  https://crates.io/api/v1/crates/{name}/{version}/download"
        )?;
        let dir = Path::new(p["manifest_path"].as_str().context("Manifest unavailable")?)
            .parent()
            .context("Missing package directory")?;
        let mut files = BTreeSet::new();
        for file in fs::read_dir(dir)? {
            let file = file?;
            let lower = file.file_name().to_string_lossy().to_lowercase();
            if file.path().is_file()
                && ["license", "licence", "copying", "copyright", "notice", "unlicense"]
                    .iter()
                    .any(|s| lower.starts_with(s))
            {
                files.insert(file.path());
            }
        }
        if let Some(path) = p["license_file"].as_str() {
            files.insert(dir.join(path));
        }
        if let Some(body) = repository_notice(name, version).filter(|_| files.is_empty()) {
            owners
                .entry(body.replace("\r\n", "\n").trim().to_owned())
                .or_default()
                .insert(label.clone());
        } else if files.is_empty() {
            let authors = p["authors"]
                .as_array()
                .context("Missing authors")?
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ");
            missing.push(format!(
                "- {label}: {license}, {}",
                if authors.is_empty() { "authors not listed" } else { &authors }
            ));
            // These manifests declare MIT without a separate copyright line.
            // Preserve the supplied authors and attach the permission text
            // without attributing the surrounding project's copyright.
            if license == "MIT" {
                let text = include_str!("../../../../LICENSE");
                let at = text.find("Permission is hereby granted").context("Expected MIT permission text")?;
                owners
                    .entry(text[at..].replace("\r\n", "\n").trim().to_owned())
                    .or_default()
                    .insert(label.clone());
            }
        }
        for file in files {
            let body = String::from_utf8_lossy(&fs::read(file)?).replace("\r\n", "\n").trim().to_owned();
            owners.entry(body).or_default().insert(label.clone());
        }
        add_font_notices(name, version, dir, &mut owners)?;
        add_supplemental_notices(name, version, &mut owners)?;
    }
    if !missing.is_empty() {
        writeln!(
            notices,
            "\nNo separate upstream licence file was available for these crates. Their declared licence and authors follow.\n\n{}",
            missing.join("\n")
        )?;
    }
    let rule = "=".repeat(80);
    for (body, labels) in &owners {
        writeln!(
            notices,
            "\n{rule}\n{}\n{rule}\n\n{body}",
            labels.iter().cloned().collect::<Vec<_>>().join(", ")
        )?;
    }
    fs::write(dest, notices)?;
    println!(
        "{target}: {} crates, {} licence texts, {} with only a licence declaration",
        packages.len(),
        owners.len(),
        missing.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repository_notices_are_version_scoped() {
        assert!(repository_notice("epaint_default_fonts", "0.32.3")
            .unwrap()
            .contains("Emil Ernerfeldt"));
        assert!(repository_notice("egui", "0.32.4").is_none());
        assert!(repository_notice("russh", "0.67.1").unwrap().contains("Apache License"));
        assert!(repository_notice("clipboard-win", "5.5.1")
            .unwrap()
            .contains("Boost Software License"));
        assert!(repository_notice("winapi-x86_64-pc-windows-gnu", "0.4.0")
            .unwrap()
            .contains("winapi-rs"));
        assert!(repository_notice("unreviewed", "1.0.0").is_none());
    }

    #[test]
    fn supplemental_notices_are_version_scoped_and_deduplicated() {
        let mut owners = BTreeMap::new();
        for _ in 0..2 {
            add_supplemental_notices("pdf-extract", "0.12.1", &mut owners).unwrap();
        }
        assert_eq!(owners.len(), 3);
        assert!(owners.keys().any(|s| s.contains("Copyright 2002-2019 Adobe")));
        assert!(owners.keys().any(|s| s.contains("Copyright 2014 The Apache Software Foundation")));
        assert!(owners.keys().any(|s| s.contains("Apache License")));
        assert!(!owners.keys().any(|s| s.contains("Lily Hopkins")));
        for _ in 0..2 {
            add_supplemental_notices("mslnk", "0.1.8", &mut owners).unwrap();
        }
        assert_eq!(owners.len(), 4);
        assert!(owners.keys().any(|s| s.contains("Copyright (c) 2023 Lily Hopkins")));
        assert!(owners.values().all(|labels| labels.len() == 1));
        for name in ["pdf-extract", "mslnk"] {
            assert!(add_supplemental_notices(name, "999.0.0", &mut owners).is_err());
        }
    }

    #[test]
    fn font_notices_preserve_text_and_deduplicate_owners() {
        let dir = tempfile::tempdir().unwrap();
        let fonts = dir.path().join("fonts");
        fs::create_dir(&fonts).unwrap();
        for (name, text) in [
            ("OFL.txt", "same notice\r\n"),
            ("UFL.txt", "ubuntu notice\n"),
            ("Hack-Regular.txt", "same notice\r\n"),
            ("emoji-icon-font-mit-license.txt", "emoji notice\n"),
        ] {
            fs::write(fonts.join(name), text).unwrap();
        }
        let mut owners = BTreeMap::new();
        add_font_notices("epaint_default_fonts", "0.32.3", dir.path(), &mut owners).unwrap();
        assert_eq!(owners.len(), 3);
        assert_eq!(owners["same notice\r\n"].len(), 2);
        assert!(owners.contains_key("ubuntu notice\n"));
        assert!(owners.contains_key("emoji notice\n"));
    }

    #[test]
    fn font_notices_fail_on_missing_empty_or_unreviewed_files() {
        let dir = tempfile::tempdir().unwrap();
        let fonts = dir.path().join("fonts");
        fs::create_dir(&fonts).unwrap();
        let mut owners = BTreeMap::new();
        let error = add_font_notices("epaint_default_fonts", "0.32.3", dir.path(), &mut owners).unwrap_err();
        assert!(error.to_string().contains("OFL.txt"));
        fs::write(fonts.join("OFL.txt"), "").unwrap();
        let error = add_font_notices("epaint_default_fonts", "0.32.3", dir.path(), &mut owners).unwrap_err();
        assert!(error.to_string().contains("empty"));
        assert!(add_font_notices("epaint_default_fonts", "0.32.4", dir.path(), &mut owners).is_err());
        assert!(add_font_notices("other", "0.32.3", dir.path(), &mut owners).is_ok());
    }
}
