fn main() {
    // On MinGW the default linker discards interface registrations needed by
    // CubeCL 0.11.4. Restrict this workaround to this standalone executable.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        println!("cargo:rustc-link-arg=-Wl,--no-gc-sections");
    }
}
