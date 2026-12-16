//! One-way, read-only import of Flutter-era Windows data.
//!
//! Source: `%APPDATA%\Miraidyo\PocketAI Server\` (path_provider's
//! application-support directory for CompanyName "Miraidyo", ProductName
//! "PocketAI Server").
//!
//! Guarantees:
//! * The Flutter directory is never written to. The chat DB is first copied
//!   (with its `-wal`/`-shm` siblings) into our data dir and read from the copy.
//! * Installed GGUF files are *referenced in place* (`external = true`) —
//!   nothing is re-downloaded or moved, and deleting the model in the new app
//!   never deletes those files.
//! * Each source is imported once (`migration_log`). Chats are marked done
//!   separately from models/settings so a retry (e.g. after an unplugged
//!   drive is reconnected) never resurrects chats the user has since deleted.
//! * The Flutter models directory is **not** assumed to be
//!   `<flutter_dir>/models`: the Flutter app lets the user pick any folder
//!   (`DesktopShellSettings.modelsFolder`, stored as a JSON string under the
//!   `flutter.pocketai_desktop_shell_settings_v1` key of
//!   `shared_preferences.json`; the value *is* the models root, no suffix is
//!   appended). [`legacy_models_dir`] reads that key.
//! * Secrets in Windows Credential Manager (device token, API key, local
//!   access key) are **not** read; see docs/CONTROLLER_INTEGRATION.md.
//!
//! Start-up order matters: [`startup`] must run *before* the `ModelStore` is
//! created so the store is built from the effective, post-import models
//! folder. [`resolve_models_root`] never fails: an unusable configured folder
//! (unplugged drive, deleted directory) falls back to the default root with a
//! warning, and the stored setting is left untouched so it works again once
//! the drive returns.

use crate::db::Db;
use crate::gguf;
use crate::model::*;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MigrationReport {
    pub source_found: bool,
    pub conversations: usize,
    pub messages: usize,
    pub memories: usize,
    pub models_linked: Vec<String>,
    pub models_skipped: Vec<(String, String)>,
    pub settings_imported: Vec<String>,
    pub already_done: bool,
    /// Directory the Flutter models were read from (default or custom).
    pub models_dir: Option<String>,
    pub models_dir_custom: bool,
    /// Registered earlier (same id or same file) — left untouched.
    pub models_already_present: Vec<String>,
    pub warnings: Vec<String>,
    /// Models/settings could not be fully imported yet (e.g. the custom
    /// folder is unavailable). Nothing was marked complete; run again later.
    pub pending: bool,
    /// Set by the Tauri command when the imported settings change the
    /// effective models folder, which only takes effect after a restart.
    pub restart_required: bool,
}

pub fn flutter_data_dir(appdata_roaming: &Path) -> PathBuf {
    appdata_roaming.join("Miraidyo").join("PocketAI Server")
}

#[derive(Deserialize)]
struct LegacyIndex { #[serde(rename = "schemaVersion")] _v: Option<u32>, records: Vec<LegacyRecord> }
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct LegacyRecord {
    artifact_id: String,
    model_id: String,
    filename: String,
    quantization: String,
    format: String,
    size: u64,
    relative_path: String,
    verification: String,
}

/// Catalogue SHA lookup so legacy files can be marked publisher-verified when
/// their `.verified` marker equals the catalogue's Hub-sourced SHA-256.
pub fn catalog_sha(catalog: &serde_json::Value, artifact_id: &str) -> Option<(String, String, Option<String>, Option<String>)> {
    for m in catalog.get("models")?.as_array()? {
        for a in m.get("artifacts")?.as_array()? {
            if a.get("id")?.as_str()? == artifact_id {
                let src = a.get("source");
                return Some((
                    a.get("expectedSha256")?.as_str()?.to_string(),
                    m.get("displayName").and_then(|v| v.as_str()).unwrap_or(artifact_id).to_string(),
                    src.and_then(|s| s.get("repoId")).and_then(|v| v.as_str()).map(str::to_string),
                    src.and_then(|s| s.get("revision")).and_then(|v| v.as_str()).map(str::to_string),
                ));
            }
        }
    }
    None
}

const PREFS_FILE: &str = "shared_preferences.json";
const SHELL_KEY: &str = "flutter.pocketai_desktop_shell_settings_v1";
const LOG_SOURCE: &str = "flutter-windows";
const LOG_CHATS: &str = "flutter-windows:chats";

/// Where the Flutter app kept its models and whether that location is usable.
#[derive(Debug, Clone)]
pub struct LegacyModelsDir {
    pub dir: PathBuf,
    pub custom: bool,
    /// Why the directory cannot be read (custom folder only). `None` = usable.
    pub problem: Option<String>,
}

fn read_flutter_shell(flutter_dir: &Path) -> Option<serde_json::Value> {
    let raw = std::fs::read(flutter_dir.join(PREFS_FILE)).ok()?;
    let map = serde_json::from_slice::<serde_json::Value>(&raw).ok()?;
    // The value is itself a JSON document stored as a string.
    serde_json::from_str(map.get(SHELL_KEY)?.as_str()?).ok()
}

/// Effective Flutter models directory: `modelsFolder` from the old shell
/// settings when set, otherwise `<flutter_dir>/models`. A custom folder is
/// validated (absolute, exists, is a directory, listable).
pub fn legacy_models_dir(flutter_dir: &Path) -> LegacyModelsDir {
    let default = flutter_dir.join("models");
    let custom = read_flutter_shell(flutter_dir)
        .and_then(|v| v.get("modelsFolder").and_then(|f| f.as_str()).map(|s| s.trim().to_string()))
        .filter(|s| !s.is_empty());
    let Some(custom) = custom else { return LegacyModelsDir { dir: default, custom: false, problem: None } };
    let dir = PathBuf::from(&custom);
    let problem = if !dir.is_absolute() {
        Some(format!("configured models folder '{custom}' is not an absolute path"))
    } else {
        match std::fs::metadata(&dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(format!("configured models folder '{custom}' does not exist (is the drive connected?)")),
            Err(e) => Some(format!("configured models folder '{custom}' is not accessible: {e}")),
            Ok(m) if !m.is_dir() => Some(format!("configured models folder '{custom}' is not a directory")),
            Ok(_) => std::fs::read_dir(&dir).err().map(|e| format!("configured models folder '{custom}' cannot be read: {e}")),
        }
    };
    LegacyModelsDir { dir, custom: true, problem }
}

pub struct ModelsRoot { pub path: PathBuf, pub warning: Option<String> }

/// Checks that an already-configured models folder can be used *as it is*.
///
/// This deliberately never creates the folder. A configured folder is either
/// imported from the Flutter app (where it holds the user's existing models)
/// or chosen by the user. If it is missing (unplugged/unmapped drive, renamed
/// or deleted folder), re-creating it empty on a writable parent would make
/// the app adopt an empty directory while the real models live elsewhere.
fn configured_folder_usable(p: &Path) -> Result<(), String> {
    if !p.is_absolute() {
        return Err("not an absolute path".into());
    }
    match std::fs::metadata(p) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err("folder does not exist (is the drive connected?)".into()),
        Err(e) => return Err(format!("not accessible: {e}")),
        Ok(m) if !m.is_dir() => return Err("not a directory".into()),
        Ok(_) => {}
    }
    std::fs::read_dir(p).map_err(|e| format!("cannot be read: {e}"))?;
    let probe = p.join(format!(".pocketai-write-test-{}", std::process::id()));
    std::fs::write(&probe, b"").map_err(|e| format!("not writable: {e}"))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

/// Picks the folder the new app's `ModelStore` should use. Never fails and
/// never creates a *configured* folder; only the application's own default
/// root may be created by the caller.
pub fn resolve_models_root(configured: Option<&str>, default_root: &Path) -> ModelsRoot {
    if let Some(c) = configured.map(str::trim).filter(|c| !c.is_empty()) {
        let p = PathBuf::from(c);
        match configured_folder_usable(&p) {
            Ok(()) => return ModelsRoot { path: p, warning: None },
            Err(why) => {
                let warning = format!("Models folder '{c}' is unavailable ({why}); using '{}' for now. Existing models in that folder are untouched and the setting was kept; it applies again once the folder is available.", default_root.display());
                return ModelsRoot { path: default_root.to_path_buf(), warning: Some(warning) };
            }
        }
    }
    ModelsRoot { path: default_root.to_path_buf(), warning: None }
}

pub struct StartupResolution {
    pub models_root: PathBuf,
    pub warning: Option<String>,
    pub migration: Option<MigrationReport>,
    pub migration_error: Option<String>,
}

/// Start-up sequence: migrate legacy data/settings first, then resolve the
/// models root from the (possibly just-imported) `shell` setting. Failures in
/// the import never prevent start-up.
pub fn startup(db: &Db, flutter_dir: Option<&Path>, our_data_dir: &Path, default_models_root: &Path, catalog: &serde_json::Value) -> StartupResolution {
    let (migration, migration_error) = match flutter_dir {
        Some(dir) => match run(db, dir, our_data_dir, catalog) {
            Ok(r) => (Some(r), None),
            Err(e) => (None, Some(format!("{e:#}"))),
        },
        None => (None, None),
    };
    let configured = db.setting("shell").and_then(|v| v.get("modelsFolder").and_then(|f| f.as_str()).map(str::to_string));
    let root = resolve_models_root(configured.as_deref(), default_models_root);
    StartupResolution { models_root: root.path, warning: root.warning, migration, migration_error }
}

fn done(db: &Db, source: &str) -> rusqlite::Result<bool> {
    Ok(db.conn.query_row("SELECT completed_at FROM migration_log WHERE source=?1", [source], |r| r.get::<_, String>(0)).optional()?.is_some())
}
fn mark(db: &Db, source: &str, detail: &str) -> rusqlite::Result<()> {
    db.conn.execute("INSERT OR REPLACE INTO migration_log(source, completed_at, detail) VALUES(?1, ?2, ?3)", params![source, chrono::Utc::now().to_rfc3339(), detail]).map(|_| ())
}

/// Copies the Flutter chat DB (plus WAL/SHM) to a private snapshot and merges
/// it with `INSERT OR IGNORE`. Always detaches, even on error.
fn import_chats(db: &Db, src_db: &Path, our_data_dir: &Path, rep: &mut MigrationReport) -> anyhow::Result<()> {
    let snap_dir = our_data_dir.join("migration");
    std::fs::create_dir_all(&snap_dir)?;
    let snap = snap_dir.join("flutter_chat_snapshot.db");
    // Stale siblings from an interrupted earlier run must not be replayed
    // onto the fresh copy.
    for ext in ["", "-wal", "-shm"] { let _ = std::fs::remove_file(PathBuf::from(format!("{}{ext}", snap.display()))); }
    std::fs::copy(src_db, &snap)?;
    for ext in ["-wal", "-shm"] {
        let s = PathBuf::from(format!("{}{ext}", src_db.display()));
        if s.is_file() { std::fs::copy(&s, PathBuf::from(format!("{}{ext}", snap.display())))?; }
    }
    let _ = db.conn.execute("DETACH DATABASE old", []); // leftover from a failed earlier attempt
    db.conn.execute("ATTACH DATABASE ?1 AS old", [snap.to_string_lossy()])?;
    let result = (|| -> anyhow::Result<()> {
        // Explicit, intersected column lists: Flutter DBs upgraded from v1 have
        // ALTER-added columns in a different physical order.
        let cols = |schema: &str, table: &str| -> rusqlite::Result<Vec<String>> {
            let mut st = db.conn.prepare(&format!("PRAGMA {schema}.table_info({table})"))?;
            let v = st.query_map([], |r| r.get::<_, String>(1))?.filter_map(|r| r.ok()).collect();
            Ok(v)
        };
        let copy = |table: &str| -> rusqlite::Result<usize> {
            let old_cols = cols("old", table)?;
            if old_cols.is_empty() { return Ok(0); }
            let shared: Vec<String> = cols("main", table)?.into_iter().filter(|c| old_cols.contains(c)).map(|c| format!("\"{c}\"")).collect();
            let list = shared.join(",");
            db.conn.execute(&format!("INSERT OR IGNORE INTO main.{table} ({list}) SELECT {list} FROM old.{table}"), [])
        };
        let tx = db.conn.unchecked_transaction()?;
        rep.conversations = copy("conversations")?;
        rep.messages = copy("messages")?;
        copy("summary_checkpoints")?;
        rep.memories = copy("memories")?;
        copy("memory_sources")?;
        copy("app_memory_settings")?;
        tx.commit()?;
        Ok(())
    })();
    let _ = db.conn.execute("DETACH DATABASE old", []);
    result
}

fn norm(p: &Path) -> String {
    let c = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let s = c.to_string_lossy().into_owned();
    if cfg!(windows) { s.to_lowercase() } else { s }
}

pub fn run(db: &Db, flutter_dir: &Path, our_data_dir: &Path, catalog: &serde_json::Value) -> anyhow::Result<MigrationReport> {
    let mut rep = MigrationReport { source_found: flutter_dir.is_dir(), ..Default::default() };
    if !rep.source_found { return Ok(rep); }
    if done(db, LOG_SOURCE)? { rep.already_done = true; return Ok(rep); }

    // ---- chats (once)
    let src_db = flutter_dir.join("pocketai_chat.db");
    if src_db.is_file() && !done(db, LOG_CHATS)? {
        import_chats(db, &src_db, our_data_dir, &mut rep)?;
        mark(db, LOG_CHATS, &format!("{} conversations, {} messages", rep.conversations, rep.messages))?;
    }

    // ---- models (referenced in place, from the *actual* Flutter models folder)
    let legacy = legacy_models_dir(flutter_dir);
    rep.models_dir = Some(legacy.dir.display().to_string());
    rep.models_dir_custom = legacy.custom;
    if let Some(problem) = &legacy.problem {
        rep.warnings.push(problem.clone());
        rep.pending = true;
    } else {
        let index = legacy.dir.join("installed_models.json");
        match std::fs::read(&index) {
            Ok(raw) => match serde_json::from_slice::<LegacyIndex>(&raw) {
                Ok(idx) => {
                    let mut known: std::collections::HashSet<String> = {
                        let mut st = db.conn.prepare("SELECT absolute_path FROM model_files")?;
                        let v = st.query_map([], |r| r.get::<_, String>(0))?.filter_map(|r| r.ok()).map(|p| norm(Path::new(&p))).collect();
                        v
                    };
                    for r in idx.records {
                        let id = legacy_id(&r.artifact_id);
                        match legacy_file(&legacy.dir, &r) {
                            Ok(path) => {
                                let key = norm(&path);
                                let id_known = db.model(&id)?.is_some();
                                if id_known || known.contains(&key) { rep.models_already_present.push(id); continue; }
                                match link_legacy_model(db, &path, &r, catalog) {
                                    Ok(id) => { known.insert(key); rep.models_linked.push(id) }
                                    Err(e) => rep.models_skipped.push((r.artifact_id.clone(), e.to_string())),
                                }
                            }
                            Err(e) => rep.models_skipped.push((r.artifact_id.clone(), e.to_string())),
                        }
                    }
                }
                Err(e) => rep.warnings.push(format!("{} is not a valid model index and was skipped: {e}", index.display())),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => { rep.warnings.push(format!("cannot read {}: {e}", index.display())); rep.pending = true; }
        }
    }

    // ---- settings (shared_preferences.json; Flutter prefixes keys with "flutter.")
    if let Ok(raw) = std::fs::read(flutter_dir.join(PREFS_FILE)) {
        if let Ok(serde_json::Value::Object(map)) = serde_json::from_slice::<serde_json::Value>(&raw) {
            for (k, ours) in [
                ("flutter.pocketai_desktop_engine_settings_v1", "legacy.engine"),
                ("flutter.pocketai_desktop_server_settings_v1", "server"),
                (SHELL_KEY, "shell"),
            ] {
                if let Some(s) = map.get(k).and_then(|v| v.as_str()) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
                        if db.setting(ours).is_none() { db.set_setting(ours, &v)?; rep.settings_imported.push(ours.into()); }
                    }
                }
            }
        }
    }

    // Only a fully handled run is recorded; a pending one is retried later.
    if !rep.pending { mark(db, LOG_SOURCE, &serde_json::to_string(&rep)?)?; }
    Ok(rep)
}

fn legacy_id(artifact_id: &str) -> String { format!("legacy-{}", artifact_id.replace(':', "-").to_ascii_lowercase()) }

/// Resolves `relativePath` under the models root, refusing anything that could
/// escape it (`..`, absolute paths, drive prefixes).
fn legacy_file(models_dir: &Path, r: &LegacyRecord) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(r.format == "gguf", "format {} is not importable", r.format);
    let rel = Path::new(&r.relative_path);
    anyhow::ensure!(!r.relative_path.is_empty() && rel.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) && !r.relative_path.starts_with(['/', '\\']), "unsafe path");
    Ok(models_dir.join(r.relative_path.replace('/', std::path::MAIN_SEPARATOR_STR)))
}

fn link_legacy_model(db: &Db, path: &Path, r: &LegacyRecord, catalog: &serde_json::Value) -> anyhow::Result<String> {
    let md = std::fs::metadata(path).map_err(|_| anyhow::anyhow!("file is missing"))?;
    anyhow::ensure!(md.len() == r.size, "size mismatch (file may be incomplete)");
    let header = gguf::read_metadata_file(path)?;
    let marker = std::fs::read_to_string(PathBuf::from(format!("{}.verified", path.display()))).ok();
    let cat = catalog_sha(catalog, &r.artifact_id);
    let integrity = match (&cat, &marker) {
        (Some((sha, ..)), Some(m)) if m.trim().eq_ignore_ascii_case(sha) && r.verification == "verified" => IntegrityStatus::PublisherVerified,
        _ => IntegrityStatus::Unverified,
    };
    let arch = ArchitectureInfo {
        model_type: header.architecture().map(str::to_string),
        context_length: header.context_length(),
        block_count: header.block_count().map(|v| v as u32),
        attention_heads: header.head_count().map(|v| v as u32),
        kv_heads: header.head_count_kv().map(|v| v as u32),
        head_dim: header.key_length().map(|v| v as u32),
        hidden_size: header.embedding_length().map(|v| v as u32),
        quantization: Some(r.quantization.clone()),
        ..Default::default()
    };
    let id = legacy_id(&r.artifact_id);
    let tasks = crate::analysis::tasks_from_gguf(&header, false);
    let desc = ModelDescriptor {
        id: id.clone(),
        display_name: cat.as_ref().map(|c| format!("{} {}", c.1, r.quantization)).unwrap_or_else(|| r.filename.clone()),
        publisher: cat.as_ref().and_then(|c| c.2.as_ref()).and_then(|s| s.split('/').next()).map(str::to_string),
        repository: cat.as_ref().and_then(|c| c.2.clone()),
        revision: cat.as_ref().and_then(|c| c.3.clone()),
        tasks,
        format: ModelFormat::Gguf,
        architecture: arch,
        files: vec![ModelFile { path: r.filename.clone(), size: Some(r.size), role: FileRole::Weights, publisher_sha256: cat.as_ref().map(|c| c.0.clone()), component: None }],
        total_size: r.size,
        install_dir: path.parent().unwrap().to_string_lossy().into_owned(),
        external: true,
        preferred_runtime: Some(RuntimeId::LlamaCpp),
        integrity,
        compatibility: CompatibilityStatus::Ready,
        input_modalities: vec![Modality::Text],
        trusted_custom_code_hash: None,
        installed_at: chrono::Utc::now(),
    };
    let _ = &r.model_id;
    db.upsert_model(&desc, &[(r.filename.clone(), None, path.to_string_lossy().into_owned(), Some(r.size))])?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{write_test_header, GgufValue};
    use crate::store::ModelStore;

    fn catalog() -> serde_json::Value { serde_json::from_str(include_str!("../catalog.json")).unwrap() }
    fn gguf_bytes() -> Vec<u8> { write_test_header(&[("general.architecture", GgufValue::Str("llama".into())), ("llama.block_count", GgufValue::U64(30))]) }

    /// Synthetic Flutter install. `models_root` is where installed_models.json
    /// and the GGUFs live (inside the flutter dir by default, or elsewhere).
    struct Fixture { _tmp: tempfile::TempDir, flutter: PathBuf, models: PathBuf, ours: PathBuf, db: Db, size: usize }

    fn fixture(custom_models: Option<&str>) -> Fixture {
        let tmp = tempfile::tempdir().unwrap();
        let flutter = tmp.path().join("Miraidyo").join("PocketAI Server");
        std::fs::create_dir_all(&flutter).unwrap();
        let models = match custom_models { Some(n) => tmp.path().join(n), None => flutter.join("models") };
        let art = models.join("artifacts").join("x");
        std::fs::create_dir_all(&art).unwrap();
        let bytes = gguf_bytes();
        std::fs::write(art.join("m.gguf"), &bytes).unwrap();
        std::fs::write(art.join("m.gguf.verified"), "aa").unwrap();
        let idx = serde_json::json!({"schemaVersion":1,"records":[
            {"artifactId":"smollm2-135m-instruct:Q4_K_M","modelId":"smollm2-135m-instruct","filename":"m.gguf","quantization":"Q4_K_M","format":"gguf","size":bytes.len(),"relativePath":"artifacts/x/m.gguf","installedAt":"2026-01-01T00:00:00Z","verification":"verified"}]});
        std::fs::write(models.join("installed_models.json"), idx.to_string()).unwrap();
        if let Some(_) = custom_models {
            let shell = serde_json::json!({"darkMode":false,"minimizeToTray":true,"launchAtStartup":false,"modelsFolder":models.to_string_lossy(),"lastActiveArtifactId":null});
            std::fs::write(flutter.join(PREFS_FILE), serde_json::json!({SHELL_KEY: shell.to_string()}).to_string()).unwrap();
        }
        let ours = tmp.path().join("new");
        std::fs::create_dir_all(&ours).unwrap();
        let db = Db::open(&ours.join("app.db")).unwrap();
        Fixture { _tmp: tmp, flutter, models, ours, db, size: bytes.len() }
    }

    fn write_prefs_models_folder(f: &Fixture, folder: &str) {
        let shell = serde_json::json!({"modelsFolder": folder});
        std::fs::write(f.flutter.join(PREFS_FILE), serde_json::json!({SHELL_KEY: shell.to_string()}).to_string()).unwrap();
    }

    #[test]
    fn imports_without_touching_source() {
        let f = fixture(None);
        {
            let old = Db::open(&f.flutter.join("pocketai_chat.db")).unwrap();
            old.conn.execute("INSERT INTO conversations(id,title,created_at,updated_at,last_message_at) VALUES('c1','Hi',1,1,1)", []).unwrap();
            old.conn.execute("INSERT INTO messages(id,conversation_id,sequence_no,role,content,created_at,updated_at) VALUES('m1','c1',0,'user','hello',1,1)", []).unwrap();
        }
        let mut idx: serde_json::Value = serde_json::from_slice(&std::fs::read(f.models.join("installed_models.json")).unwrap()).unwrap();
        idx["records"].as_array_mut().unwrap().push(serde_json::json!({"artifactId":"gone:Q4","modelId":"gone","filename":"g.gguf","quantization":"Q4","format":"gguf","size":5,"relativePath":"artifacts/y/g.gguf","installedAt":"2026-01-01T00:00:00Z","verification":"verified"}));
        std::fs::write(f.models.join("installed_models.json"), idx.to_string()).unwrap();
        std::fs::write(f.flutter.join(PREFS_FILE), serde_json::json!({"flutter.pocketai_desktop_server_settings_v1":"{\"port\":11434,\"lanEnabled\":true}"}).to_string()).unwrap();
        let before = std::fs::read(f.flutter.join("pocketai_chat.db")).unwrap();

        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert_eq!((rep.conversations, rep.messages), (1, 1));
        assert_eq!(rep.models_linked.len(), 1);
        assert_eq!(rep.models_skipped.len(), 1);
        assert_eq!(rep.settings_imported, vec!["server".to_string()]);
        assert!(!rep.models_dir_custom);
        let m = &f.db.models().unwrap()[0];
        assert!(m.external);
        assert_eq!(m.architecture.block_count, Some(30));
        assert_eq!(m.integrity, IntegrityStatus::Unverified, "marker 'aa' != catalogue sha");
        assert_eq!(std::fs::read(f.flutter.join("pocketai_chat.db")).unwrap(), before, "source untouched");
        assert!(f.db.delete_model(&m.id).unwrap().is_empty());
        assert!(f.models.join("artifacts/x/m.gguf").exists(), "external file must survive deletion");
        assert!(run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap().already_done);
    }

    #[test]
    fn default_directory_links_in_place() {
        let f = fixture(None);
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert_eq!(rep.models_linked, vec!["legacy-smollm2-135m-instruct-q4_k_m".to_string()]);
        let m = f.db.model(&rep.models_linked[0]).unwrap().unwrap();
        assert_eq!(PathBuf::from(&m.install_dir), f.models.join("artifacts").join("x"));
        assert_eq!(m.total_size as usize, f.size);
        assert!(!f.ours.join("blobs").exists() && !f.ours.join("snapshots").exists(), "no copy of the weights");
    }

    #[test]
    fn custom_directory_is_read_from_flutter_settings_and_not_copied() {
        let f = fixture(Some("nvme_models"));
        let ld = legacy_models_dir(&f.flutter);
        assert!(ld.custom && ld.problem.is_none());
        assert_eq!(ld.dir, f.models);
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert!(rep.models_dir_custom);
        assert_eq!(rep.models_linked.len(), 1, "{rep:?}");
        let m = f.db.model(&rep.models_linked[0]).unwrap().unwrap();
        assert!(m.external);
        assert_eq!(PathBuf::from(&m.install_dir), f.models.join("artifacts").join("x"), "file stays on the custom drive");
        assert!(rep.settings_imported.contains(&"shell".to_string()));
        let shell = f.db.setting("shell").unwrap();
        assert_eq!(shell["modelsFolder"], f.models.to_string_lossy().as_ref());
    }

    #[test]
    fn missing_custom_directory_is_pending_and_recovers_when_it_returns() {
        let f = fixture(Some("nvme_models"));
        let moved = f.models.with_file_name("nvme_models_away");
        std::fs::rename(&f.models, &moved).unwrap();
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert!(rep.pending && rep.models_linked.is_empty());
        assert!(rep.warnings[0].contains("does not exist"), "{:?}", rep.warnings);
        assert!(f.db.models().unwrap().is_empty());
        // Not recorded as finished → retried later. Other data is not blocked.
        std::fs::rename(&moved, &f.models).unwrap();
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert!(!rep.pending && !rep.already_done);
        assert_eq!(rep.models_linked.len(), 1);
        assert!(run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap().already_done);
    }

    #[test]
    fn inaccessible_custom_directory_is_rejected_gracefully() {
        // A path that exists but is a regular file (not a directory) and a
        // relative path are both unusable; neither may panic or import.
        let f = fixture(None);
        let file = f.ours.join("not_a_dir");
        std::fs::write(&file, b"x").unwrap();
        write_prefs_models_folder(&f, &file.to_string_lossy());
        let ld = legacy_models_dir(&f.flutter);
        assert!(ld.problem.as_deref().unwrap().contains("not a directory"));
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert!(rep.pending && rep.models_linked.is_empty());

        write_prefs_models_folder(&f, "relative/dir");
        assert!(legacy_models_dir(&f.flutter).problem.unwrap().contains("not an absolute path"));
    }

    #[cfg(unix)]
    #[test]
    fn permission_denied_custom_directory_is_reported() {
        use std::os::unix::fs::PermissionsExt;
        let f = fixture(Some("locked"));
        std::fs::set_permissions(&f.models, std::fs::Permissions::from_mode(0o000)).unwrap();
        let ld = legacy_models_dir(&f.flutter);
        let running_as_root = std::fs::read_dir(&f.models).is_ok(); // root ignores mode bits
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        std::fs::set_permissions(&f.models, std::fs::Permissions::from_mode(0o755)).unwrap();
        if !running_as_root {
            assert!(ld.problem.is_some());
            assert!(rep.pending && rep.models_linked.is_empty());
        }
    }

    #[test]
    fn existing_models_in_new_app_are_not_duplicated_or_overwritten() {
        let f = fixture(None);
        // Same file already registered by the new app under a different id.
        let path = f.models.join("artifacts/x/m.gguf");
        let header = gguf::read_metadata_file(&path).unwrap();
        let _ = header;
        let rep1 = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        let id = rep1.models_linked[0].clone();
        let mut d = f.db.model(&id).unwrap().unwrap();
        // Simulate the user having re-imported the same file as a different model id.
        f.db.conn.execute("DELETE FROM migration_log", []).unwrap();
        f.db.conn.execute("DELETE FROM models WHERE id=?1", [&id]).unwrap();
        d.id = "user-import-1".into();
        d.display_name = "My own name".into();
        f.db.upsert_model(&d, &[("m.gguf".into(), None, path.to_string_lossy().into_owned(), Some(f.size as u64))]).unwrap();
        let rep2 = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert!(rep2.models_linked.is_empty(), "same file must not be registered twice");
        assert_eq!(rep2.models_already_present.len(), 1);
        assert_eq!(f.db.models().unwrap().len(), 1);
        assert_eq!(f.db.model("user-import-1").unwrap().unwrap().display_name, "My own name");
    }

    #[test]
    fn duplicate_records_in_index_register_once() {
        let f = fixture(None);
        let p = f.models.join("installed_models.json");
        let mut idx: serde_json::Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let rec = idx["records"][0].clone();
        idx["records"].as_array_mut().unwrap().push(rec);
        std::fs::write(&p, idx.to_string()).unwrap();
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert_eq!(rep.models_linked.len(), 1);
        assert_eq!(rep.models_already_present.len(), 1);
        assert_eq!(f.db.models().unwrap().len(), 1);
    }

    #[test]
    fn interrupted_migration_resumes_without_duplicating_chats() {
        let f = fixture(None);
        {
            let old = Db::open(&f.flutter.join("pocketai_chat.db")).unwrap();
            old.conn.execute("INSERT INTO conversations(id,title,created_at,updated_at,last_message_at) VALUES('c1','Hi',1,1,1)", []).unwrap();
        }
        // Interruption after chats were imported but before the final marker
        // (and with a stale half-written snapshot left behind).
        let mut rep = MigrationReport::default();
        import_chats(&f.db, &f.flutter.join("pocketai_chat.db"), &f.ours, &mut rep).unwrap();
        mark(&f.db, LOG_CHATS, "partial").unwrap();
        std::fs::write(f.ours.join("migration").join("flutter_chat_snapshot.db-wal"), b"garbage").unwrap();
        f.db.conn.execute("DELETE FROM conversations", []).unwrap(); // user deleted it meanwhile
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert_eq!(rep.conversations, 0, "chats already imported once are not resurrected");
        assert_eq!(rep.models_linked.len(), 1, "remaining work completes");
        assert!(run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap().already_done);
    }

    #[test]
    fn repeated_migration_is_idempotent() {
        let f = fixture(Some("nvme_models"));
        run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        let shell_before = f.db.setting("shell").unwrap();
        for _ in 0..3 {
            let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
            assert!(rep.already_done && rep.models_linked.is_empty() && rep.settings_imported.is_empty());
        }
        assert_eq!(f.db.models().unwrap().len(), 1);
        assert_eq!(f.db.setting("shell").unwrap(), shell_before);
    }

    #[test]
    fn existing_new_app_settings_are_not_overwritten() {
        let f = fixture(Some("nvme_models"));
        f.db.set_setting("shell", &serde_json::json!({"modelsFolder": "D:\\mine"})).unwrap();
        let rep = run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        assert!(!rep.settings_imported.contains(&"shell".to_string()));
        assert_eq!(f.db.setting("shell").unwrap()["modelsFolder"], "D:\\mine");
    }

    #[test]
    fn unsafe_relative_paths_are_refused() {
        for bad in ["../x.gguf", "/etc/x.gguf", "\\x.gguf", "a/../../x.gguf", "C:/x.gguf", ""] {
            let r = LegacyRecord { artifact_id: "a".into(), model_id: "a".into(), filename: "x".into(), quantization: "q".into(), format: "gguf".into(), size: 1, relative_path: bad.into(), verification: "verified".into() };
            let res = legacy_file(Path::new("/models"), &r);
            // "C:/x.gguf" is a normal component on unix; it only resolves
            // under the models root there, so it is allowed.
            if bad == "C:/x.gguf" && !cfg!(windows) { continue; }
            assert!(res.is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn model_store_uses_imported_directory_after_startup() {
        let f = fixture(Some("nvme_models"));
        let default_root = f.ours.join("local_models");
        let res = startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());
        assert!(res.migration_error.is_none() && res.warning.is_none());
        assert_eq!(res.models_root, f.models, "imported modelsFolder is the effective root");
        let store = ModelStore::new(&res.models_root);
        assert_eq!(store.root, f.models);
        assert!(!default_root.exists(), "no second, conflicting store directory is created");
        // Restart: second startup sees the persisted setting and the same root.
        let res2 = startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());
        assert_eq!(res2.models_root, res.models_root);
        assert!(res2.migration.unwrap().already_done);
        // Original Flutter files are intact.
        assert!(f.models.join("artifacts/x/m.gguf").exists() && f.models.join("installed_models.json").exists());
    }

    #[test]
    fn startup_falls_back_when_configured_folder_is_unavailable_and_keeps_setting() {
        let f = fixture(Some("nvme_models"));
        run(&f.db, &f.flutter, &f.ours, &catalog()).unwrap();
        std::fs::remove_dir_all(&f.models).unwrap(); // unplugged drive
        let file = f.ours.join("blocker");
        std::fs::write(&file, b"x").unwrap();
        f.db.set_setting("shell", &serde_json::json!({"modelsFolder": file.join("sub").to_string_lossy()})).unwrap();
        let default_root = f.ours.join("local_models");
        let res = startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());
        assert_eq!(res.models_root, default_root);
        assert!(res.warning.unwrap().contains("unavailable"));
        assert!(f.db.setting("shell").unwrap()["modelsFolder"].as_str().unwrap().ends_with("sub"), "setting preserved");
    }

    /// Regression: a missing legacy folder whose parent is writable used to be
    /// re-created empty by `resolve_models_root` and adopted as the active
    /// root while the real models lived elsewhere.
    #[test]
    fn startup_never_recreates_missing_legacy_folder_even_when_parent_is_writable() {
        let f = fixture(Some("nvme_models"));
        let moved = f.models.with_file_name("nvme_models_away");
        std::fs::rename(&f.models, &moved).unwrap(); // drive/folder unavailable
        let default_root = f.ours.join("local_models");
        let res = startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());

        assert!(!f.models.exists(), "missing legacy folder must not be re-created");
        assert_eq!(res.models_root, default_root, "default root is used while the legacy one is unavailable");
        let w = res.warning.expect("user is told the folder is unavailable");
        assert!(w.contains("does not exist") && w.contains("untouched"), "{w}");
        let rep = res.migration.unwrap();
        assert!(rep.pending && rep.models_linked.is_empty());
        assert!(rep.settings_imported.contains(&"shell".to_string()), "setting preserved for when the folder returns");
        assert_eq!(f.db.setting("shell").unwrap()["modelsFolder"], f.models.to_string_lossy().as_ref());
        // The models themselves were not touched.
        assert!(moved.join("artifacts/x/m.gguf").exists());

        // Folder comes back: next start-up links the models and uses the folder.
        std::fs::rename(&moved, &f.models).unwrap();
        let res = startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());
        assert!(res.warning.is_none());
        assert_eq!(res.models_root, f.models);
        let rep = res.migration.unwrap();
        assert_eq!(rep.models_linked.len(), 1);
        assert!(!rep.pending);
    }

    #[test]
    fn missing_folder_is_not_created_by_resolve_models_root() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("gone");
        let default_root = tmp.path().join("default");
        let r = resolve_models_root(Some(&missing.to_string_lossy()), &default_root);
        assert_eq!(r.path, default_root);
        assert!(r.warning.is_some());
        assert!(!missing.exists(), "configured folder must never be created");
        // The default root is the caller's to create; resolve does not.
        assert!(!default_root.exists());
    }

    /// A drive letter that is not mounted. On Windows `Z:\` is only used when
    /// it genuinely does not exist; on Unix the path is not absolute at all, so
    /// both platforms must fall back without creating anything.
    #[test]
    fn missing_drive_falls_back_without_creating_anything() {
        let tmp = tempfile::tempdir().unwrap();
        let default_root = tmp.path().join("default");
        let drive_path = if cfg!(windows) {
            // Pick a drive letter that is not present.
            ('D'..='Z').map(|c| format!("{c}:\\")).find(|d| !Path::new(d).exists()).map(|d| format!("{d}PocketAI\\models"))
        } else {
            Some("Z:\\PocketAI\\models".to_string())
        };
        let Some(drive_path) = drive_path else { return }; // every letter mounted: nothing to test
        let r = resolve_models_root(Some(&drive_path), &default_root);
        assert_eq!(r.path, default_root);
        assert!(r.warning.unwrap().contains("unavailable"));
        assert!(!Path::new(&drive_path).exists());
    }

    #[test]
    fn existing_directory_on_another_volume_is_used_in_place() {
        // A second temp dir stands in for a second drive: same code path as a
        // custom folder that is not under the Flutter data directory.
        let other_drive = tempfile::tempdir().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let default_root = tmp.path().join("default");
        let r = resolve_models_root(Some(&other_drive.path().to_string_lossy()), &default_root);
        assert_eq!(r.path, other_drive.path());
        assert!(r.warning.is_none());
        assert!(!default_root.exists());
        // The write probe is removed again.
        assert_eq!(std::fs::read_dir(other_drive.path()).unwrap().count(), 0);
    }

    #[test]
    fn existing_tauri_install_with_migrated_settings_keeps_its_folder() {
        let f = fixture(Some("nvme_models"));
        let default_root = f.ours.join("local_models");
        startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());
        // Later launches (migration recorded as done) must resolve identically
        // and must not link or copy anything again.
        for _ in 0..2 {
            let res = startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());
            assert_eq!(res.models_root, f.models);
            assert!(res.warning.is_none());
            let rep = res.migration.unwrap();
            assert!(rep.already_done && rep.models_linked.is_empty());
        }
        assert_eq!(f.db.models().unwrap().len(), 1);
        // Same, with the Flutter install gone entirely (user uninstalled it).
        let res = startup(&f.db, None, &f.ours, &default_root, &catalog());
        assert_eq!(res.models_root, f.models);
    }

    #[test]
    fn existing_tauri_install_is_not_affected_when_default_folder_is_used() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        db.set_setting("shell", &serde_json::json!({"modelsFolder": null})).unwrap();
        let default_root = tmp.path().join("default");
        let res = startup(&db, None, tmp.path(), &default_root, &catalog());
        assert_eq!(res.models_root, default_root);
        assert!(res.warning.is_none());
    }

    #[test]
    fn startup_without_flutter_install_uses_default() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let res = startup(&db, Some(&tmp.path().join("absent")), tmp.path(), &tmp.path().join("m"), &catalog());
        assert_eq!(res.models_root, tmp.path().join("m"));
        assert!(!res.migration.unwrap().source_found);
    }

    #[test]
    fn corrupt_prefs_and_index_do_not_fail_startup() {
        let f = fixture(None);
        std::fs::write(f.flutter.join(PREFS_FILE), b"{not json").unwrap();
        std::fs::write(f.models.join("installed_models.json"), b"garbage").unwrap();
        let res = startup(&f.db, Some(&f.flutter), &f.ours, &f.ours.join("m"), &catalog());
        assert!(res.migration_error.is_none());
        assert!(res.migration.unwrap().warnings[0].contains("not a valid model index"));
    }

    /// (relative path, bytes) for every file below `root`, sorted.
    fn tree_snapshot(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        fn walk(dir: &Path, root: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() { walk(&p, root, out) } else { out.push((p.strip_prefix(root).unwrap().to_path_buf(), std::fs::read(&p).unwrap())) }
            }
        }
        let mut v = vec![];
        walk(root, root, &mut v);
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// The Flutter data directory and its models folder (default and custom)
    /// must be byte-for-byte unchanged, with no file added, after start-up and
    /// after a repeated start-up.
    #[test]
    fn startup_never_modifies_flutter_data_or_models() {
        for custom in [None, Some("nvme_models")] {
            let f = fixture(custom);
            {
                let old = Db::open(&f.flutter.join("pocketai_chat.db")).unwrap();
                old.conn.execute("INSERT INTO conversations(id,title,created_at,updated_at,last_message_at) VALUES('c1','Hi',1,1,1)", []).unwrap();
            }
            let flutter_before = tree_snapshot(&f.flutter);
            let models_before = tree_snapshot(&f.models);
            let default_root = f.ours.join("local_models");
            for _ in 0..2 {
                let res = startup(&f.db, Some(&f.flutter), &f.ours, &default_root, &catalog());
                assert!(res.migration_error.is_none());
                assert_eq!(tree_snapshot(&f.flutter), flutter_before, "flutter dir changed (custom={custom:?})");
                assert_eq!(tree_snapshot(&f.models), models_before, "models dir changed (custom={custom:?})");
            }
        }
    }
}
