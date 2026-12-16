//! Compile-time secret boundary for the private internal-testing build.
//! The actual value is supplied through the local build environment and must
//! never be placed in this tracked source file.

pub const TEST_ADMIN_SECRET: &str = env!("POCKETAI_TEST_ADMIN_SECRET");
