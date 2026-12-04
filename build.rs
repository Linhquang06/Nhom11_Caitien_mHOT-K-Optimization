use std::env;
use std::process::Command;

fn parse_rustc_version(rustc: &std::ffi::OsStr) -> Option<(u32, u32, bool)> {
    let output = Command::new(rustc).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let is_nightly = text.contains("nightly") || env::var_os("RUSTC_BOOTSTRAP").is_some();
    let version_token = text.split_whitespace().nth(1)?;
    let mut parts = version_token.split(['.', '-']);
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor, is_nightly))
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rerun-if-env-changed=RUSTC_BOOTSTRAP");

    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    if let Some((major, minor, is_nightly)) = parse_rustc_version(&rustc) {
        if (major, minor) >= (1, 80) {
            println!("cargo:rustc-check-cfg=cfg(needs_avx512_feature)");
        }
        // AVX-512 intrinsics and target_feature stabilized in Rust 1.89; older nightlies
        // (such as ASB's nightly-2023-01-20) require stdsimd + avx512_target_feature.
        if (major, minor) < (1, 89) && is_nightly {
            println!("cargo:rustc-cfg=needs_avx512_feature");
        }
    }
}
