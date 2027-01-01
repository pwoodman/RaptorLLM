//! Build native packages on the host, including from cross-compiled artifacts.
use anyhow::{ensure, Context, Result};
#[cfg(not(feature = "blood"))]
use flate2::{write::GzEncoder, Compression};
use sha2::{Digest, Sha256};
#[cfg(not(feature = "blood"))]
use std::io::{Cursor, Write};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
#[cfg(not(feature = "blood"))]
use zip::{write::SimpleFileOptions, ZipWriter};

const VERSION: &str = include_str!("../../../drive/version.txt");
const BLOOD_DLL: &str = "raptor_blood.dll";
#[cfg(not(feature = "blood"))]
const PROGRAMS: [&str; 3] = ["RaptorLLM", "raptor-cli", "raptor-server"];
#[cfg(not(feature = "blood"))]
const DOCS: [&str; 7] = [
    "LICENSE",
    "README.md",
    "docs/KV-COMPARISON.md",
    "docs/DECODE-EXPERIMENTS.md",
    "docs/RAPTOR-DRIVE.md",
    "docs/DESKTOP.md",
    "docs/OFFICIAL-RUNTIME.md",
];
// Compare embedded IDs without executing binaries intended for another architecture.
fn check_program(data: &[u8], program: &str, revision: &str) -> Result<()> {
    let role = match program {
        "RaptorLLM" => "desktop",
        "raptor-cli" => "cli",
        "raptor-server" => "server",
        _ => anyhow::bail!("Unknown program {program}"),
    };
    let id = format!("{} (native, {revision}) {role}", VERSION.trim());
    ensure!(
        data.windows(id.len()).any(|window| window == id.as_bytes()),
        "Expected {program} from build {id}. Rebuild all programs from one checkout."
    );
    Ok(())
}

#[cfg(not(feature = "blood"))]
fn native_image(path: &Path, platform: &str) -> Result<Vec<u8>> {
    let data = fs::read(path).with_context(|| path.display().to_string())?;
    if platform == "linux" {
        ensure!(
            data.starts_with(b"\x7fELF\x02\x01") && data.get(18..20) == Some(&[62, 0]),
            "Expected Linux x86-64 ELF"
        );
    } else {
        ensure!(data.starts_with(b"MZ") && data.len() > 64, "Missing PE header");
        let offset = u32::from_le_bytes(data[60..64].try_into()?) as usize;
        let header: &[u8] = b"PE\0\0\x64\x86";
        ensure!(
            data.get(offset..offset + 6) == Some(header),
            "Wrong Windows architecture at {}",
            path.display()
        );
    }
    Ok(data)
}

#[cfg(not(feature = "blood"))]
fn binary(path: &Path, platform: &str) -> Result<Vec<u8>> {
    let data = native_image(path, platform)?;
    let program = path.file_stem().and_then(|s| s.to_str()).context("Missing program name")?;
    if program != "raptor-setup" && program != "raptor_blood" {
        check_program(&data, program, option_env!("GITHUB_SHA").unwrap_or("local"))?;
    }
    Ok(data)
}

fn check_blood(exe: &[u8], dll: &[u8]) -> Result<()> {
    let stamp = format!("raptor-blood-sha256={:x}", Sha256::digest(dll));
    ensure!(
        exe.windows(stamp.len()).any(|w| w == stamp.as_bytes()),
        "Blood DLL does not match executable"
    );
    Ok(())
}

#[cfg(not(feature = "blood"))]
fn windows(platform: &str, build: &Path, licenses: &Path, version: &str) -> Result<Vec<(String, Vec<u8>)>> {
    let base = format!("RaptorLLM-v{version}-x86_64-windows");
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let setup = binary(&build.join("raptor-setup.exe"), platform)?;
    let mut blood: Option<Vec<u8>> = None;
    let mut linked = None;
    for program in PROGRAMS {
        let name = format!("{program}.exe");
        zip.start_file(&name, SimpleFileOptions::default())?;
        let exe = binary(&build.join(name), platform)?;
        let uses_blood = exe.windows(BLOOD_DLL.len()).any(|w| w == BLOOD_DLL.as_bytes());
        ensure!(
            linked.get_or_insert(uses_blood) == &uses_blood,
            "Mixed Blood and standard executables"
        );
        if uses_blood {
            ensure!(platform == "x64", "Blood requires Windows x64");
            if blood.is_none() {
                blood = Some(binary(&build.join(BLOOD_DLL), platform)?);
            }
            check_blood(&exe, blood.as_deref().unwrap())?;
        }
        zip.write_all(&exe)?;
    }
    // A stale DLL in a reused build directory must never enter a standard package.
    if let Some(dll) = blood {
        zip.start_file(BLOOD_DLL, SimpleFileOptions::default())?;
        zip.write_all(&dll)?;
        let root = PathBuf::from(env::var_os("RAPTOR_BLOOD_HOME").context("Set RAPTOR_BLOOD_HOME to the Blood distribution for notices")?);
        for file in ["LICENSE", "THIRD-PARTY-NOTICES.md", "UNICODE-LICENSE.txt"] {
            let notice = fs::read(root.join(file))?;
            ensure!(!notice.is_empty(), "Empty Blood notice {file}");
            zip.start_file(format!("docs/blood/{file}"), SimpleFileOptions::default())?;
            zip.write_all(&notice)?;
        }
    }
    for name in DOCS {
        zip.start_file(name, SimpleFileOptions::default())?;
        zip.write_all(&fs::read(name)?)?;
    }
    for (name, bytes) in [
        ("version.txt", VERSION.as_bytes()),
        ("raptor-update.exe", setup.as_slice()),
        ("THIRD-PARTY-LICENSES.txt", &fs::read(licenses)?),
    ] {
        zip.start_file(name, SimpleFileOptions::default())?;
        zip.write_all(bytes)?;
    }
    for mode in ["q8", "hk8v4", "tq3", "tq3v2"] {
        zip.start_file(format!("RaptorLLM-{mode}.cmd"), SimpleFileOptions::default())?;
        write!(
            zip,
            "@echo off\r\nsetlocal\r\nset \"RAPTOR_KV_QUANT={mode}\"\r\n\"%~dp0RaptorLLM.exe\"\r\n"
        )?;
    }
    let payload = zip.finish()?.into_inner();
    let mut installer = setup;
    installer.extend_from_slice(&payload);
    installer.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    installer.extend_from_slice(b"RAPTOR01");
    Ok(vec![(format!("{base}.zip"), payload), (format!("{base}-setup.exe"), installer)])
}

type Files = Vec<(String, Vec<u8>, u32)>;
#[cfg(not(feature = "blood"))]
fn archive(files: &Files) -> Result<Vec<u8>> {
    let mut tar = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::default()));
    for (name, bytes, mode) in files {
        let mut h = tar::Header::new_gnu();
        h.set_size(bytes.len() as u64);
        h.set_mode(*mode);
        h.set_cksum();
        tar.append_data(&mut h, name, bytes.as_slice())?;
    }
    Ok(tar.into_inner()?.finish()?)
}
#[cfg(not(feature = "blood"))]
fn linux(build: &Path, licenses: &Path, version: &str) -> Result<Vec<(String, Vec<u8>)>> {
    let mut files = Files::new();
    for program in PROGRAMS {
        files.push((format!("usr/bin/{program}"), binary(&build.join(program), "linux")?, 0o755));
    }
    for name in DOCS {
        files.push((format!("usr/share/doc/raptorllm/{name}"), fs::read(name)?, 0o644));
    }
    files.push((
        "usr/share/doc/raptorllm/THIRD-PARTY-LICENSES.txt".into(),
        fs::read(licenses)?,
        0o644,
    ));
    files.push((
        "usr/share/applications/raptorllm.desktop".into(),
        fs::read("packaging/raptorllm.desktop")?,
        0o644,
    ));
    files.push((
        "usr/share/icons/hicolor/256x256/apps/raptorllm.png".into(),
        fs::read("packaging/raptorllm.png")?,
        0o644,
    ));
    files.push(("usr/share/licenses/raptorllm/LICENSE".into(), fs::read("LICENSE")?, 0o644));
    let size: usize = files.iter().map(|(_, b, _)| b.len()).sum();
    let control=format!("Package: raptorllm\nVersion: {version}-1\nArchitecture: amd64\nMaintainer: RaptorLLM contributors <noreply@github.com>\nSection: utils\nPriority: optional\nInstalled-Size: {}\nDepends: libc6 (>= 2.35), libgcc-s1, libgl1, libegl1, libxkbcommon0, libxkbcommon-x11-0, libx11-6, libx11-xcb1, libxcursor1, libxi6, libwayland-client0, libvulkan1, xdg-desktop-portal\nDescription: Native desktop, CLI and inference API for local GGUF models\n",size.div_ceil(1024));
    let info=format!("pkgname = raptorllm\npkgbase = raptorllm\npkgver = {version}-1\npkgdesc = Native desktop, CLI and inference API for GGUF models\nurl = https://github.com/pwoodman/RaptorLLM\nsize = {size}\narch = x86_64\nlicense = MIT\ndepend = glibc\ndepend = gcc-libs\ndepend = libglvnd\ndepend = libxkbcommon\ndepend = libxkbcommon-x11\ndepend = libx11\ndepend = libxcursor\ndepend = libxi\ndepend = wayland\ndepend = vulkan-icd-loader\ndepend = xdg-desktop-portal\n");
    linux_archives(
        archive,
        files,
        control,
        info,
        format!("raptorllm_{version}-1_amd64.deb"),
        format!("raptorllm-{version}-1-x86_64.pkg.tar.gz"),
    )
}

#[cfg(not(feature = "blood"))]
fn linux_archives(
    archive: impl Fn(&Files) -> Result<Vec<u8>>,
    mut files: Files,
    control: String,
    info: String,
    deb_name: String,
    arch_name: String,
) -> Result<Vec<(String, Vec<u8>)>> {
    let mut deb = ar::Builder::new(Vec::new());
    for (name, body) in [
        ("debian-binary", b"2.0\n".to_vec()),
        ("control.tar.gz", archive(&vec![("control".into(), control.into_bytes(), 0o644)])?),
        ("data.tar.gz", archive(&files)?),
    ] {
        let mut header = ar::Header::new(name.as_bytes().to_vec(), body.len() as u64);
        header.set_mode(0o100644);
        deb.append(&header, body.as_slice())?;
    }
    files.insert(0, (".PKGINFO".into(), info.into_bytes(), 0o644));
    Ok(vec![(deb_name, deb.into_inner()?), (arch_name, archive(&files)?)])
}

// Host capabilities are limited to the requested binaries, ordinary
// repository assets, runtime notices and signature checks.
#[cfg(feature = "blood")]
fn assemble(platform: &str, build: &Path, licenses: &Path, version: &str) -> Result<Vec<(String, Vec<u8>)>> {
    raptor_package::Distribution::run(|dist| {
        let system = match platform {
            "x64" => 1,
            "x64-official" => 5,
            "linux" => 3,
            _ => anyhow::bail!("Unknown platform"),
        };
        let plan = dist.plan(system, version, 0)?;
        let image = |name: &str| -> Result<Vec<u8>> {
            let path = build.join(name);
            let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
            dist.check_image(system, &bytes, name.ends_with(".dll"))
                .with_context(|| path.display().to_string())?;
            Ok(bytes)
        };
        let dll = if system != 3 { Some(image(BLOOD_DLL)?) } else { None };
        let mut setup = None;
        let mut files = Files::new();
        for item in plan.entries {
            let data = match item.source.as_str() {
                "program" => {
                    let file = if system == 3 { item.value.clone() } else { item.name.clone() };
                    let exe = image(&file)?;
                    check_program(&exe, &item.value, option_env!("GITHUB_SHA").unwrap_or("local"))?;
                    if system != 3 {
                        let linked = exe.windows(BLOOD_DLL.len()).any(|w| w == BLOOD_DLL.as_bytes());
                        ensure!(linked == dll.is_some(), "Unexpected engine linkage for {file}");
                        if let Some(dll) = &dll {
                            check_blood(&exe, dll)?;
                        }
                    }
                    exe
                }
                "library" => dll.clone().context("Missing Blood DLL")?,
                "runtime" => {
                    let root = PathBuf::from(env::var_os("RAPTOR_STOCK_DIR").context("Set RAPTOR_STOCK_DIR")?);
                    ensure!(root.is_absolute(), "Expected an absolute runtime path");
                    let path = root.join(&item.value);
                    let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
                    if item.value.ends_with(".dll") {
                        dist.check_image(system, &bytes, true).with_context(|| path.display().to_string())?;
                    }
                    bytes
                }
                "notice" => {
                    let root = PathBuf::from(env::var_os("RAPTOR_BLOOD_HOME").context("Set RAPTOR_BLOOD_HOME")?);
                    fs::read(root.join(&item.value))?
                }
                "asset" => fs::read(&item.value)?,
                "licenses" => fs::read(licenses)?,
                "version" => VERSION.as_bytes().to_vec(),
                "setup" => {
                    let data = image(&item.value)?;
                    setup = Some(data.clone());
                    data
                }
                "literal" => item.value.into_bytes(),
                _ => anyhow::bail!("Unknown package input"),
            };
            ensure!(!data.is_empty(), "Empty package input {}", item.name);
            files.push((item.name, data, item.mode));
        }
        if system == 3 {
            return Ok(vec![
                (plan.first, dist.archive(6, &files)?),
                (plan.second, dist.archive(7, &files)?),
            ]);
        }
        let payload = dist.archive(1, &files)?;
        if plan.second.is_empty() {
            return Ok(vec![(plan.first, payload)]);
        }
        let mut installer = setup.context("Missing setup program")?;
        installer.extend_from_slice(&payload);
        installer.extend_from_slice(&dist.footer(payload.len())?);
        Ok(vec![(plan.first, payload), (plan.second, installer)])
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let platforms = if cfg!(feature = "blood") {
        "x64|x64-official|linux"
    } else {
        "x64|linux"
    };
    ensure!(args.len() == 4, "Usage: raptor-package <{platforms}> BUILD_DIR NOTICES OUTPUT_DIR");
    let platform = args[0].to_str().unwrap_or_default();
    let build = PathBuf::from(&args[1]);
    let licenses = Path::new(&args[2]);
    let out = Path::new(&args[3]);
    let version = VERSION.trim();
    if let Ok(tag) = env::var("TAG") {
        ensure!(tag == format!("v{version}"), "Tag does not match drive/version.txt");
    }
    ensure!(fs::metadata(licenses)?.len() > 0, "Missing dependency notices");
    #[cfg(feature = "blood")]
    let assets = assemble(platform, &build, licenses, version)?;
    #[cfg(not(feature = "blood"))]
    let assets = match platform {
        "x64" => windows(platform, &build, licenses, version)?,
        "linux" => linux(&build, licenses, version)?,
        _ => anyhow::bail!("Unknown platform"),
    };
    fs::create_dir_all(out)?;
    let mut checks = String::new();
    for (name, bytes) in assets {
        checks.push_str(&format!("{:x}  {name}\n", Sha256::digest(&bytes)));
        fs::write(out.join(name), bytes)?;
    }
    fs::write(out.join(format!("SHA256SUMS-{platform}.txt")), &checks)?;
    print!("{checks}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_stale_blood_library() {
        let stamp = format!("raptor-blood-sha256={:x}", Sha256::digest(b"matching"));
        assert!(check_blood(stamp.as_bytes(), b"matching").is_ok());
        assert!(check_blood(stamp.as_bytes(), b"stale").is_err());
        assert!(check_blood(b"standard", b"matching").is_err());
    }

    #[test]
    fn rejects_browser_wrong_role_and_mixed_revisions() {
        let desktop = format!("{} (native, candidate) desktop", VERSION.trim());
        assert!(check_program(desktop.as_bytes(), "RaptorLLM", "candidate").is_ok());
        assert!(check_program(desktop.as_bytes(), "raptor-server", "candidate").is_err());
        assert!(check_program(desktop.as_bytes(), "RaptorLLM", "previous").is_err());
        assert!(check_program(b"<html>RaptorLLM</html>", "RaptorLLM", "candidate").is_err());
    }
}
