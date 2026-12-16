use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=POCKETAI_TEST_ADMIN_SECRET");
    println!("cargo:rerun-if-env-changed=POCKETAI_ALLOW_INTERNAL_TESTING_RELEASE");
    let internal_testing = env::var_os("CARGO_FEATURE_INTERNAL_TESTING").is_some();
    if internal_testing {
        let has_secret = env::var("POCKETAI_TEST_ADMIN_SECRET").is_ok_and(|secret| !secret.trim().is_empty());
        if !has_secret {
            panic!("internal-testing requires POCKETAI_TEST_ADMIN_SECRET in the local build environment; never commit it");
        }
        let release_build = env::var("PROFILE").is_ok_and(|profile| profile == "release");
        let explicitly_internal = env::var("POCKETAI_ALLOW_INTERNAL_TESTING_RELEASE").is_ok_and(|value| value == "1");
        if release_build && !explicitly_internal {
            panic!("Refusing a normal release build with internal-testing enabled. Use scripts/build-internal-testing.ps1 for a private test package.");
        }
    }
    tauri_build::build()
}
