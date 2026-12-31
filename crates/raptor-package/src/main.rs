//! Build native packages on the host, including from cross-compiled artifacts.
use anyhow::{ensure, Context, Result};
use flate2::{write::GzEncoder, Compression};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{Cursor, Write},
    path::{Path, PathBuf},
};
use zip::{write::SimpleFileOptions, ZipWriter};

const VERSION: &str = include_str!("../../../drive/version.txt");
const BLOOD_DLL: &str = "raptor_blood.dll";
const PROGRAMS: [&str; 3] = ["RaptorLLM", "raptor-cli", "raptor-server"];
const DOCS: [&str; 5] = [
    "LICENSE",
    "README.md",
    "docs/KV-COMPARISON.md",
    "docs/RAPTOR-DRIVE.md",
    "docs/DESKTOP.md",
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
        let header: &[u8] = if platform == "arm64" {
            b"PE\0\0\x64\xaa"
        } else {
            b"PE\0\0\x64\x86"
        };
        ensure!(
            data.get(offset..offset + 6) == Some(header),
            "Wrong Windows architecture at {}",
            path.display()
        );
    }
    Ok(data)
}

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

fn windows(platform: &str, build: &Path, licenses: &Path, version: &str) -> Result<Vec<(String, Vec<u8>)>> {
    let arch = if platform == "arm64" { "aarch64" } else { "x86_64" };
    let base = format!("RaptorLLM-v{version}-{arch}-windows");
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
    // Vendor add-ons are opt-in. Do not sweep SDKs, weights or unrelated DLLs
    // into a portable package from a local build directory.
    if let Some(value) = env::var_os("RAPTOR_PACKAGE_LLAMA") {
        ensure!(
            linked == Some(true) && platform == "x64",
            "llama.cpp requires the x64 Blood package"
        );
        let vendors = value.to_string_lossy();
        for vendor in vendors.split(',') {
            ensure!(matches!(vendor, "hip" | "cuda"), "Unknown llama.cpp vendor {vendor}");
            let base = format!("backends/llama-{vendor}");
            let gpu = format!("ggml-{vendor}.dll");
            for file in [
                "raptor_llama.dll",
                "llama.dll",
                "llama-common.dll",
                "ggml.dll",
                "ggml-base.dll",
                "ggml-cpu.dll",
                &gpu,
            ] {
                let name = format!("{base}/{file}");
                zip.start_file(&name, SimpleFileOptions::default())?;
                zip.write_all(&native_image(&build.join(name), platform)?)?;
            }
            for file in ["LICENSE.llama.cpp", "LICENSE-jsonhpp"] {
                let name = format!("{base}/{file}");
                let notice = fs::read(build.join(&name))?;
                ensure!(!notice.is_empty(), "Empty notice {name}");
                zip.start_file(name, SimpleFileOptions::default())?;
                zip.write_all(&notice)?;
            }
        }
        zip.start_file("docs/BLOOD.md", SimpleFileOptions::default())?;
        zip.write_all(&fs::read("docs/BLOOD.md")?)?;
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
    let info=format!("pkgname = raptorllm\npkgbase = raptorllm\npkgver = {version}-1\npkgdesc = Native desktop, CLI and inference API for GGUF models\nurl = https://github.com/pwoodman/RaptorLLM\nsize = {size}\narch = x86_64\nlicense = MIT\ndepend = glibc\ndepend = gcc-libs\ndepend = libglvnd\ndepend = libxkbcommon\ndepend = libxkbcommon-x11\ndepend = libx11\ndepend = libxcursor\ndepend = libxi\ndepend = wayland\ndepend = vulkan-icd-loader\ndepend = xdg-desktop-portal\n");
    files.insert(0, (".PKGINFO".into(), info.into_bytes(), 0o644));
    Ok(vec![
        (format!("raptorllm_{version}-1_amd64.deb"), deb.into_inner()?),
        (format!("raptorllm-{version}-1-x86_64.pkg.tar.gz"), archive(&files)?),
    ])
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    ensure!(
        args.len() == 4,
        "Usage: raptor-package <x64|arm64|linux> BUILD_DIR NOTICES OUTPUT_DIR"
    );
    let platform = args[0].to_str().unwrap_or_default();
    let build = PathBuf::from(&args[1]);
    let licenses = Path::new(&args[2]);
    let out = Path::new(&args[3]);
    let version = VERSION.trim();
    if let Ok(tag) = env::var("TAG") {
        ensure!(tag == format!("v{version}"), "Tag does not match drive/version.txt");
    }
    ensure!(fs::metadata(licenses)?.len() > 0, "Missing dependency notices");
    let assets = match platform {
        "x64" | "arm64" => windows(platform, &build, licenses, version)?,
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
