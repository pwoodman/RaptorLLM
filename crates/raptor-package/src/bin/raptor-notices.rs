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
        "{}\n\n{}\n\nRaptorLLM includes the following third-party Rust crates. Their source code is available from the\nlinked repositories and from https://crates.io.\n\n",
        include_str!("../../../../CREDITS.md"),
        include_str!("../../../../LICENSE")
    );
    let mut owners: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut missing = Vec::new();
    for ((name, version), p) in &packages {
        let label = format!("{name} {version}");
        let license = p["license"].as_str().unwrap_or("see licence file");
        let repository = p["repository"].as_str().unwrap_or_default();
        writeln!(notices, "{}", format!("- {label} ({license}) {repository}").trim_end())?;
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
        if files.is_empty() {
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
        }
        for file in files {
            let body = String::from_utf8_lossy(&fs::read(file)?).replace("\r\n", "\n").trim().to_owned();
            owners.entry(body).or_default().insert(label.clone());
        }
        add_font_notices(name, version, dir, &mut owners)?;
    }
    if !missing.is_empty() {
        writeln!(
            notices,
            "\nThese crates ship no licence file. Their declared licence and authors follow.\n\n{}",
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
        "{target}: {} crates, {} licence texts, {} without a licence file",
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
