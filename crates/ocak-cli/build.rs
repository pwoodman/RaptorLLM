use winresource::{VersionInfo, WindowsResource};

fn main() -> std::io::Result<()> {
    const ICON: &str = "../../packaging/RaptorLLM.ico";
    println!("cargo:rerun-if-changed={ICON}");
    println!("cargo:rerun-if-changed=../../drive/version.txt");
    println!("cargo:rerun-if-env-changed=GITHUB_SHA");
    let release = include_str!("../../drive/version.txt").trim();
    let revision = std::env::var("GITHUB_SHA").unwrap_or_else(|_| "local".into());
    println!("cargo:rustc-env=RAPTOR_BUILD={release} (native, {revision})");

    // Share the 256px PNG in the multi-resolution ICO with the native UI on all platforms.
    let ico = std::fs::read(ICON)?;
    let frames = usize::from(u16::from_le_bytes([ico[4], ico[5]]));
    let entry = ico[6..]
        .chunks_exact(16)
        .take(frames)
        .find(|e| e[0] == 0 && e[1] == 0)
        .expect("256px application icon");
    let len = u32::from_le_bytes(entry[8..12].try_into().unwrap()) as usize;
    let start = u32::from_le_bytes(entry[12..16].try_into().unwrap()) as usize;
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    std::fs::write(out.join("raptor.png"), &ico[start..start + len])?;

    if std::env::var_os("CARGO_CFG_WINDOWS").is_none() {
        return Ok(());
    }
    // Display the product release in Explorer.
    let mut parts = release.split('.').map(|n| n.parse::<u16>().expect("numeric release version"));
    let mut version = 0u64;
    for shift in [48, 32, 16, 0] {
        version |= u64::from(parts.next().unwrap_or_default()) << shift;
    }
    WindowsResource::new()
        .set_icon(ICON)
        .set("FileDescription", "RaptorLLM Engine")
        .set("ProductName", "RaptorLLM")
        .set("FileVersion", release)
        .set("ProductVersion", release)
        .set_version_info(VersionInfo::FILEVERSION, version)
        .set_version_info(VersionInfo::PRODUCTVERSION, version)
        .compile()
}
