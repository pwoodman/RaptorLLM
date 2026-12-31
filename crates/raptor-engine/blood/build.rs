//! Build the in-process decode library for the explicitly selected Blood configuration.
use sha2::{Digest, Sha256};
use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=.");
    if env::var_os("CARGO_FEATURE_NATIVE").is_none() {
        return;
    }
    for key in ["BLOOD", "BLOOD_CC", "BLOOD_CPU"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let target = env::var("TARGET").unwrap();
    assert_eq!(target, env::var("HOST").unwrap(), "Blood builds require a native toolchain");
    let (kind, file, link) = match target.as_str() {
        "x86_64-pc-windows-gnu" | "x86_64-pc-windows-msvc" => ("cdylib", "raptor_blood.dll", "dylib"),
        "x86_64-unknown-linux-gnu" => ("staticlib", "libraptor_blood.a", "static"),
        _ => panic!("Unsupported Blood target {target}"),
    };
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut compiler = Command::new(env::var_os("BLOOD").unwrap_or_else(|| "blood".into()));
    if target.contains("windows") {
        // Blood 0.0.27 links the dynamic CRT by default. Our portable package
        // must run on a clean machine without the VC++ redistributable.
        compiler.env(
            "LINK",
            "libcmt.lib libvcruntime.lib libucrt.lib /nodefaultlib:msvcrt.lib /nodefaultlib:vcruntime.lib /nodefaultlib:ucrt.lib",
        );
    }
    let status = compiler
        .current_dir(".")
        .env_remove("BLOOD_DB")
        .args(["--frozen", "build", "raptor", "--release", "--emit", kind, "--emit-header"])
        .arg(out.join("raptor.h"))
        .arg("-o")
        .arg(out.join(file))
        .status()
        .expect("Install Blood 0.0.27 and Clang, or set BLOOD and BLOOD_CC");
    assert!(status.success(), "Blood build failed");
    let hash = Sha256::digest(std::fs::read(out.join(file)).expect("Read compiled Blood library"));
    println!("cargo:rustc-env=RAPTOR_BLOOD_SHA256={hash:x}");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib={link}=raptor_blood");
}
