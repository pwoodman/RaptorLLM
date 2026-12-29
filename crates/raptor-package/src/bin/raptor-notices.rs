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
