//! PocketAI Server core: model vocabulary, runtime contract, capability
//! router, Hugging Face analysis, downloader, planner and storage.
//! Contains no platform- or runtime-specific code.

pub mod analysis;
pub mod backend;
pub mod budget;
pub mod catalog;
pub mod cuda_dirs;
pub mod db;
pub mod download;
pub mod gguf;
pub mod hardware;
pub mod hf;
pub mod host;
pub mod install;
pub mod migration;
pub mod model;
pub mod planner;
pub mod router;
pub mod runtime;
pub mod store;

/// The bundled curated catalogue carried over from the Flutter app.
pub const BUNDLED_CATALOG: &str = include_str!("../catalog.json");
