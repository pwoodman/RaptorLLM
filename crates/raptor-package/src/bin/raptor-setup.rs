#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
mod windows {
    use anyhow::{ensure, Context, Result};
    use rfd::{MessageButtons, MessageDialog, MessageDialogResult};
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use std::{
        env, fs,
        io::{Cursor, Read},
        path::{Path, PathBuf},
        process::Command,
    };
    use zip::ZipArchive;

    fn ask(msg: impl Into<String>) -> bool {
        MessageDialog::new()
            .set_title("RaptorLLM")
            .set_description(msg)
            .set_buttons(MessageButtons::OkCancel)
            .show()
            == MessageDialogResult::Ok
    }

    fn version(s: &str) -> Result<[u64; 3]> {
        let parts = s.split('.').map(str::parse).collect::<Result<Vec<_>, _>>()?;
        parts.try_into().map_err(|_| anyhow::anyhow!("Invalid version"))
    }

    // Download only the matching setup asset and check its digest before launching it.
    fn update(exe: &Path) -> Result<()> {
        let dest = exe.parent().context("Missing installation directory")?;
        let release: Value = ureq::get("https://api.github.com/repos/pwoodman/RaptorLLM/releases/latest")
            .header("User-Agent", "RaptorLLM-Updater")
            .call()?
            .body_mut()
            .read_json()?;
        let tag = release["tag_name"].as_str().context("No stable release")?;
        let next = tag.strip_prefix('v').context("Invalid tag")?;
        if version(next)? <= version(fs::read_to_string(dest.join("version.txt"))?.trim())? {
            MessageDialog::new()
                .set_title("RaptorLLM")
                .set_description("You have the latest version.")
                .show();
            return Ok(());
        }
        let name = format!("RaptorLLM-{tag}-{}-windows-setup.exe", env::consts::ARCH);
        let asset = release["assets"]
            .as_array()
            .context("Missing assets")?
            .iter()
            .find(|a| a["name"] == name)
            .context("Matching installer unavailable")?;
        let len = asset["size"].as_u64().context("Missing installer size")?;
        ensure!(len < 512 * 1024 * 1024, "Invalid installer size");
        if !ask(format!(
            "Download and install RaptorLLM {tag}? Close the desktop, server and CLI first."
        )) {
            return Ok(());
        }
        let mut bytes = Vec::new();
        ureq::get(format!("https://github.com/pwoodman/RaptorLLM/releases/download/{tag}/{name}"))
            .call()?
            .into_body()
            .into_reader()
            .take(len + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == len && asset["digest"] == format!("sha256:{:x}", Sha256::digest(&bytes)),
            "Release verification failed"
        );
        let folder = tempfile::tempdir()?;
        let path = folder.path().join(name);
        fs::write(&path, bytes)?;
        Command::new(path).arg(format!("/dir={}", dest.display())).spawn()?;
        let _ = folder.keep();
        Ok(())
    }
    fn install(payload: &[u8], dest: &Path) -> Result<()> {
        ensure!(
            dest.is_absolute() && dest.parent().is_some(),
            "Choose an absolute installation directory"
        );
        fs::create_dir_all(dest)?;
        let stage = tempfile::tempdir_in(dest)?;
        let backup = tempfile::tempdir_in(dest)?;
        let mut zip = ZipArchive::new(Cursor::new(payload))?;
        let files = zip
            .file_names()
            .map(|name| name.map(|s| PathBuf::from(s.as_ref())))
            .collect::<Result<Vec<_>, _>>()?;
        for name in [
            "RaptorLLM.exe",
            "raptor-cli.exe",
            "raptor-server.exe",
            "raptor-update.exe",
            "LICENSE",
            "version.txt",
            "THIRD-PARTY-LICENSES.txt",
        ] {
            zip.by_name(name)?;
        }
        zip.extract(stage.path())?;
        let mut changes = Vec::new();
        let result = (|| -> Result<()> {
            for name in &files {
                ensure!(
                    name.components().all(|c| matches!(c, std::path::Component::Normal(_))),
                    "Invalid archive path"
                );
                let dst = dest.join(name);
                let old = backup.path().join(name);
                fs::create_dir_all(dst.parent().unwrap())?;
                if dst.exists() {
                    ensure!(dst.is_file(), "Expected a file at {}", dst.display());
                    fs::create_dir_all(old.parent().unwrap())?;
                    fs::rename(&dst, &old).with_context(|| format!("Close running copies of {}", dst.display()))?;
                }
                changes.push((dst.clone(), old));
                fs::rename(stage.path().join(name), dst)?;
            }
            Ok(())
        })();
        if result.is_err() {
            let mut failed = false;
            for (dst, old) in changes.into_iter().rev() {
                if old.exists() {
                    failed |= fs::rename(old, dst).is_err();
                } else if dst.exists() {
                    failed |= fs::remove_file(dst).is_err();
                }
            }
            if failed {
                anyhow::bail!("Rollback incomplete. Original files retained in {}", backup.keep().display());
            }
        }
        result
    }
    pub fn run(quiet: bool) -> Result<()> {
        let exe = env::current_exe()?;
        if exe.file_name().is_some_and(|n| n == "raptor-update.exe") {
            return update(&exe);
        }
        let bytes = fs::read(exe)?;
        ensure!(bytes.ends_with(b"RAPTOR01"), "Run the packaged installer");
        let end = bytes.len() - 16;
        let len = u64::from_le_bytes(bytes[end..end + 8].try_into()?) as usize;
        ensure!(len < end, "Invalid payload");
        let dir = env::args()
            .find_map(|s| s.strip_prefix("/dir=").map(PathBuf::from))
            .unwrap_or(PathBuf::from(env::var_os("LOCALAPPDATA").context("Missing LocalAppData")?).join("Programs/RaptorLLM"));
        if !quiet
            && !ask(format!(
                "Install RaptorLLM in {}?\nClose the desktop, CLI and server before continuing.",
                dir.display()
            ))
        {
            return Ok(());
        }
        install(&bytes[end - len..end], &dir)?;
        if !quiet {
            // Reuse the existing shortcut paths when upgrading the browser edition.
            let menu = PathBuf::from(env::var_os("APPDATA").context("Missing AppData")?)
                .join("Microsoft/Windows/Start Menu/Programs/RaptorLLM Engine");
            fs::create_dir_all(&menu)?;
            for (name, file) in [("RaptorLLM", "RaptorLLM.exe"), ("Update RaptorLLM", "raptor-update.exe")] {
                mslnk::ShellLink::new(dir.join(file))?.create_lnk(menu.join(format!("{name}.lnk")))?;
            }
            if ask("Installed successfully. Open RaptorLLM now?") {
                Command::new(dir.join("RaptorLLM.exe")).spawn()?;
            }
        }
        Ok(())
    }
}
fn main() {
    #[cfg(windows)]
    {
        let quiet = std::env::args().any(|s| s == "/quiet");
        if let Err(e) = windows::run(quiet) {
            if !quiet {
                rfd::MessageDialog::new()
                    .set_title("RaptorLLM")
                    .set_description(format!("{e:#}"))
                    .show();
            }
            std::process::exit(1);
        }
    }
}
