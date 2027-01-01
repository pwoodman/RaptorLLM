#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
mod windows {
    use anyhow::{ensure, Context, Result};
    use rfd::{MessageButtons, MessageDialog, MessageDialogResult};
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    #[cfg(not(feature = "blood"))]
    use std::io::Cursor;
    use std::{
        env, fs,
        io::Read,
        path::{Path, PathBuf},
        process::Command,
    };
    #[cfg(not(feature = "blood"))]
    use zip::ZipArchive;

    fn ask(msg: impl Into<String>) -> bool {
        MessageDialog::new()
            .set_title("RaptorLLM")
            .set_description(msg)
            .set_buttons(MessageButtons::OkCancel)
            .show()
            == MessageDialogResult::Ok
    }

    #[cfg(not(feature = "blood"))]
    fn version(s: &str) -> Result<[u64; 3]> {
        let parts = s.split('.').map(str::parse).collect::<Result<Vec<_>, _>>()?;
        parts.try_into().map_err(|_| anyhow::anyhow!("Invalid version"))
    }

    // Download only the matching setup asset and check its digest before launching it.
    fn update(exe: &Path, #[cfg(feature = "blood")] dist: &raptor_package::Distribution) -> Result<()> {
        let dest = exe.parent().context("Missing installation directory")?;
        let release: Value = ureq::get("https://api.github.com/repos/pwoodman/RaptorLLM/releases/latest")
            .header("User-Agent", "RaptorLLM-Updater")
            .call()?
            .body_mut()
            .read_json()?;
        let tag = release["tag_name"].as_str().context("No stable release")?;
        let next = tag.strip_prefix('v').context("Invalid tag")?;
        let installed = fs::read_to_string(dest.join("version.txt"))?;
        #[cfg(feature = "blood")]
        let newer = dist.newer(installed.trim(), next)?;
        #[cfg(not(feature = "blood"))]
        let newer = version(next)? > version(installed.trim())?;
        if !newer {
            MessageDialog::new()
                .set_title("RaptorLLM")
                .set_description("You have the latest version.")
                .show();
            return Ok(());
        }
        #[cfg(feature = "blood")]
        let name = dist.plan(1, next, 0)?.second;
        #[cfg(not(feature = "blood"))]
        let name = format!("RaptorLLM-{tag}-x86_64-windows-setup.exe");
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
    fn check_path(path: &Path) -> Result<()> {
        use std::{
            os::windows::fs::MetadataExt,
            path::{Component, Prefix},
        };
        ensure!(
            matches!(path.components().next(), Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::Disk(_))),
            "Choose a local drive path"
        );
        ensure!(
            !path.components().any(|c| matches!(c, Component::ParentDir)),
            "Unexpected parent directory"
        );
        for part in path.ancestors() {
            match fs::symlink_metadata(part) {
                Ok(meta) => ensure!(meta.file_attributes() & 0x400 == 0, "Unexpected installation reparse point"),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
    fn create_shortcut(menu: &Path, name: &str, target: &Path) -> Result<()> {
        let shortcut = menu.join(format!("{name}.lnk"));
        ensure!(menu.is_absolute() && shortcut.parent() == Some(menu), "Invalid shortcut location");
        check_path(&shortcut)?;
        check_path(target)?;
        if shortcut.try_exists()? {
            ensure!(shortcut.is_file(), "Expected a shortcut file");
            return Ok(());
        }
        fs::create_dir_all(menu)?;
        // Publish only a complete link, without replacing an existing user shortcut.
        let staged = tempfile::NamedTempFile::new_in(menu)?.into_temp_path();
        mslnk::ShellLink::new(target)?.create_lnk(&staged)?;
        check_path(&shortcut)?;
        staged.persist_noclobber(shortcut)?;
        Ok(())
    }

    #[test]
    fn shortcut_does_not_replace_a_custom_link() -> Result<()> {
        let root = tempfile::tempdir()?;
        let menu = root.path().join("menu");
        let target = root.path().join("program.exe");
        fs::write(&target, b"test")?;
        assert!(create_shortcut(&menu, "../outside", &target).is_err());
        assert!(!root.path().join("outside.lnk").exists());
        create_shortcut(&menu, "program", &target)?;
        let link = menu.join("program.lnk");
        assert!(fs::read(&link)?.starts_with(&[0x4c, 0, 0, 0]));
        fs::write(&link, b"custom")?;
        create_shortcut(&menu, "program", &target)?;
        assert_eq!(fs::read(link)?, b"custom");
        Ok(())
    }

    fn install(payload: &[u8], dest: &Path, remove: bool, #[cfg(feature = "blood")] dist: &raptor_package::Distribution) -> Result<()> {
        ensure!(
            dest.is_absolute() && dest.parent().is_some(),
            "Choose an absolute installation directory"
        );
        check_path(dest)?;
        if remove {
            ensure!(cfg!(feature = "blood") && dest.is_dir(), "Expected an existing Blood installation");
        } else {
            fs::create_dir_all(dest)?;
        }
        let stage = tempfile::tempdir_in(dest)?;
        let backup = tempfile::tempdir_in(dest)?;
        #[cfg(feature = "blood")]
        let files: Vec<_> = dist
            .plan(1, include_str!("../../../../drive/version.txt").trim(), 0)?
            .entries
            .into_iter()
            .map(|item| PathBuf::from(item.name))
            .collect();
        #[cfg(not(feature = "blood"))]
        let mut zip = ZipArchive::new(Cursor::new(payload))?;
        #[cfg(not(feature = "blood"))]
        let files = zip
            .file_names()
            .map(|name| name.map(|s| PathBuf::from(s.as_ref())))
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(not(feature = "blood"))]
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
        for path in &files {
            ensure!(
                path.components().all(|c| matches!(c, std::path::Component::Normal(_))),
                "Invalid archive path"
            );
            check_path(&dest.join(path))?;
        }
        #[cfg(not(feature = "blood"))]
        zip.extract(stage.path())?;
        #[cfg(feature = "blood")]
        dist.unpack(payload, &files, stage.path())?;
        #[cfg(feature = "blood")]
        {
            let mut error = None;
            let mut changed = 0;
            let apply = |action, index: usize| {
                let op = (|| -> Result<()> {
                    let name = files.get(index).context("Invalid installation index")?;
                    let dst = dest.join(name);
                    let old = backup.path().join(name);
                    check_path(&dst)?;
                    match action {
                        1 => {
                            fs::create_dir_all(dst.parent().context("Missing destination parent")?)?;
                            if dst.try_exists()? {
                                ensure!(dst.is_file(), "Expected a file at {}", dst.display());
                                fs::create_dir_all(old.parent().context("Missing backup parent")?)?;
                                fs::rename(&dst, &old).with_context(|| format!("Close running copies of {}", dst.display()))?;
                            }
                            changed += 1;
                        }
                        2 => fs::rename(stage.path().join(name), dst)?,
                        3 => {
                            if old.try_exists()? {
                                fs::rename(old, dst)?;
                            } else if dst.try_exists()? {
                                fs::remove_file(dst)?;
                            }
                            changed -= 1;
                        }
                        4 | 5 => {
                            // Never enumerate the installation or delete a user directory.
                            // Unchanged release files move into the private backup until commit.
                            let original = stage.path().join(name);
                            let matches = dst.try_exists()?
                                && dst.is_file()
                                && fs::metadata(&dst)?.len() == fs::metadata(&original)?.len()
                                && fs::read(&dst)? == fs::read(original)?;
                            if matches {
                                fs::create_dir_all(old.parent().context("Missing backup parent")?)?;
                                fs::rename(&dst, &old)?;
                                changed += 1;
                            } else {
                                ensure!(action == 5, "Use the setup program for the exact installed release");
                            }
                        }
                        6 => {
                            if old.try_exists()? {
                                check_path(&old)?;
                                ensure!(fs::read(&old)? == fs::read(stage.path().join(name))?, "File changed during removal");
                            }
                        }
                        7 => {
                            if old.try_exists()? {
                                ensure!(!dst.try_exists()?, "A new file appeared during rollback");
                                fs::rename(old, dst)?;
                                changed -= 1;
                            }
                        }
                        _ => anyhow::bail!("Unknown install operation"),
                    }
                    Ok(())
                })();
                if let Err(e) = op {
                    error.get_or_insert(e);
                    false
                } else {
                    true
                }
            };
            let result = if remove {
                dist.uninstall(files.len(), apply)
            } else {
                dist.install(files.len(), apply)
            };
            if matches!(result, Ok(1)) && (remove || changed == files.len()) {
                if remove {
                    backup.close().context("Could not discard uninstalled application files")?;
                }
                return Ok(());
            }
            if changed != 0 {
                anyhow::bail!("Rollback incomplete. Original files retained in {}", backup.keep().display());
            }
            result?;
            Err(error.unwrap_or_else(|| anyhow::anyhow!("Installation interrupted")))
        }
        #[cfg(not(feature = "blood"))]
        {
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
    }
    #[cfg(all(test, feature = "blood"))]
    #[test]
    fn isolated_install_update_rollback_and_uninstall() -> Result<()> {
        raptor_package::Distribution::run(|dist| {
            let root = tempfile::tempdir()?;
            let dir = root.path().join("isolated installation");
            let plan = dist.plan(1, "2.0.0", 0)?;
            let entries: Vec<_> = plan
                .entries
                .iter()
                .map(|e| (e.name.clone(), e.name.as_bytes().to_vec(), e.mode))
                .collect();
            let payload = dist.archive(1, &entries)?;
            install(&payload, &dir, false, dist)?;
            let ui = dir.join("RaptorLLM.exe");
            let cli = dir.join("raptor-cli.exe");
            let docs = dir.join("README.md");
            let history = dir.join("chat.json");
            let settings = dir.join("settings.json");
            let custom = dir.join("custom.lnk");
            for path in [&history, &settings, &custom] {
                fs::write(path, b"private")?;
            }

            fs::write(&cli, b"earlier build")?;
            assert!(install(&payload, &dir, true, dist).is_err());
            assert_eq!(fs::read(&ui)?, b"RaptorLLM.exe");
            assert_eq!(fs::read(&cli)?, b"earlier build");
            fs::remove_file(&docs)?;
            fs::create_dir(&docs)?;
            assert!(install(&payload, &dir, false, dist).is_err());
            assert_eq!(fs::read(&cli)?, b"earlier build");
            fs::remove_dir(&docs)?;
            install(&payload, &dir, false, dist)?;
            assert_eq!(fs::read(&cli)?, b"raptor-cli.exe");
            fs::write(&docs, b"annotated")?;
            assert!(install(&payload, &dir.join(".."), true, dist).is_err());
            assert!(install(&payload[..payload.len() / 2], &dir, true, dist).is_err());
            assert!(ui.is_file());
            install(&payload, &dir, true, dist)?;
            assert!(!ui.exists() && !cli.exists());
            assert_eq!(fs::read(docs)?, b"annotated");
            for path in [&history, &settings, &custom] {
                assert_eq!(fs::read(path)?, b"private");
            }
            Ok(())
        })
    }
    pub fn run(quiet: bool) -> Result<()> {
        #[cfg(feature = "blood")]
        {
            raptor_package::Distribution::run(|dist| run_with(quiet, dist))
        }
        #[cfg(not(feature = "blood"))]
        {
            run_with(quiet)
        }
    }
    fn run_with(quiet: bool, #[cfg(feature = "blood")] dist: &raptor_package::Distribution) -> Result<()> {
        let exe = env::current_exe()?;
        let remove = env::args().any(|s| s.eq_ignore_ascii_case("/uninstall"));
        if exe.file_name().is_some_and(|n| n == "raptor-update.exe") {
            ensure!(!remove, "Run the matching setup program to uninstall");
            return update(
                &exe,
                #[cfg(feature = "blood")]
                dist,
            );
        }
        let bytes = fs::read(exe)?;
        #[cfg(feature = "blood")]
        let payload = dist.payload(&bytes)?;
        #[cfg(not(feature = "blood"))]
        let payload = {
            ensure!(bytes.len() > 16 && bytes.ends_with(b"RAPTOR01"), "Run the packaged installer");
            let end = bytes.len() - 16;
            let len = u64::from_le_bytes(bytes[end..end + 8].try_into()?) as usize;
            ensure!(len > 0 && len < end, "Invalid payload");
            &bytes[end - len..end]
        };
        let mut targets = env::args().filter_map(|s| s.strip_prefix("/dir=").map(PathBuf::from));
        let target = targets.next();
        ensure!(targets.next().is_none(), "Specify a single installation directory");
        if remove {
            ensure!(cfg!(feature = "blood"), "Use the matching Blood setup program to uninstall");
            let dir = target.context("Specify /dir= with the exact installation path")?;
            if quiet
                || ask(format!(
                    "Remove matching RaptorLLM files from {}? Custom files, settings and shortcuts are kept.",
                    dir.display()
                ))
            {
                install(
                    payload,
                    &dir,
                    true,
                    #[cfg(feature = "blood")]
                    dist,
                )?;
            }
            return Ok(());
        }
        let dir = target.unwrap_or(PathBuf::from(env::var_os("LOCALAPPDATA").context("Missing LocalAppData")?).join("Programs/RaptorLLM"));
        #[cfg(feature = "blood")]
        let plan = dist.plan(1, include_str!("../../../../drive/version.txt").trim(), 0)?;
        #[cfg(feature = "blood")]
        let links: Vec<&str> = plan.shortcuts.iter().map(String::as_str).collect();
        #[cfg(not(feature = "blood"))]
        let links = ["RaptorLLM", "RaptorLLM.exe", "Update RaptorLLM", "raptor-update.exe"];
        ensure!(links.len() == 4, "Invalid shortcut manifest");
        let mut action = 0;
        let mut accepted = false;
        loop {
            #[cfg(feature = "blood")]
            let next = dist.setup_next(action, quiet, accepted)?;
            #[cfg(not(feature = "blood"))]
            let next = match action {
                0 if quiet => 2,
                0 => 1,
                1 if accepted => 2,
                2 if !quiet => 3,
                3 => 4,
                4 => 5,
                5 if accepted => 6,
                _ => 0,
            };
            action = next;
            match action {
                0 => break,
                1 => {
                    accepted = ask(format!(
                        "Install RaptorLLM in {}?\nClose the desktop, CLI and server before continuing.",
                        dir.display()
                    ))
                }
                2 => install(
                    payload,
                    &dir,
                    false,
                    #[cfg(feature = "blood")]
                    dist,
                )?,
                3 | 4 => {
                    let i = 2 * (action as usize - 3);
                    #[cfg(feature = "blood")]
                    let menu = &plan.menu;
                    #[cfg(not(feature = "blood"))]
                    let menu = "Microsoft/Windows/Start Menu/Programs/RaptorLLM Engine";
                    let menu = PathBuf::from(env::var_os("APPDATA").context("Missing AppData")?).join(menu);
                    create_shortcut(&menu, links[i], &dir.join(links[i + 1]))?;
                }
                5 => accepted = ask("Installed successfully. Open RaptorLLM now?"),
                6 => {
                    Command::new(dir.join(links[1])).spawn()?;
                }
                _ => anyhow::bail!("Unexpected setup action"),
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
