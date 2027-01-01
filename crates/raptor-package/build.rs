//! The installer cannot import the model engine before installation.
//! Embed a separate distribution-only Blood library in each host binary.
use std::{env, path::PathBuf, process::Command};

fn main() {
    assert_eq!(
        env::var("CARGO_CFG_TARGET_ARCH").as_deref(),
        Ok("x86_64"),
        "RaptorLLM packages require x86-64"
    );
    println!("cargo:rerun-if-changed=blood");
    if env::var_os("CARGO_FEATURE_BLOOD").is_none() {
        return;
    }
    for key in ["BLOOD", "BLOOD_CC", "BLOOD_CPU"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let target = env::var("TARGET").unwrap();
    assert_eq!(target, env::var("HOST").unwrap(), "Build the Blood packager on the host");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut cmd = Command::new(env::var_os("BLOOD").unwrap_or_else(|| "blood".into()));
    let file = if target.starts_with("x86_64-pc-windows-") {
        cmd.env(
            "LINK",
            "libcmt.lib libvcruntime.lib libucrt.lib /nodefaultlib:msvcrt.lib /nodefaultlib:vcruntime.lib /nodefaultlib:ucrt.lib",
        );
        "distribution.dll"
    } else {
        assert_eq!(target, "x86_64-unknown-linux-gnu");
        "libdistribution.so"
    };
    let path = out.join(file);
    let result = cmd
        .current_dir("blood")
        .env_remove("BLOOD_DB")
        .args([
            "--frozen",
            "build",
            "distribution",
            "--release",
            "--emit",
            "cdylib",
            "--emit-header",
        ])
        .arg(out.join("distribution.h"))
        .arg("-o")
        .arg(&path)
        .status()
        .expect("Install Blood and Clang");
    assert!(result.success(), "Blood distribution build failed");
    println!("cargo:rustc-env=RAPTOR_DISTRIBUTION={}", path.display());
}
