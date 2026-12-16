//! Versioned SQLite store: model registry, blob references, downloads,
//! conversations / memories (schema-compatible with the Flutter
//! `pocketai_chat.db` v2 tables so migration is a straight copy), settings.

use crate::model::*;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::Path;

/// Re-exported so the app crate does not need its own rusqlite version.
pub use rusqlite as sql;

pub const SCHEMA_VERSION: i64 = 1;

const MIGRATIONS: &[(i64, &str)] = &[(1, r#"
CREATE TABLE IF NOT EXISTS models (
  id TEXT PRIMARY KEY,
  descriptor_json TEXT NOT NULL,
  format TEXT NOT NULL,
  tasks TEXT NOT NULL,
  architecture TEXT,
  repository TEXT,
  revision TEXT,
  total_size INTEGER NOT NULL,
  external INTEGER NOT NULL DEFAULT 0,
  installed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_files (
  model_id TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
  path TEXT NOT NULL,
  blob_sha256 TEXT,
  absolute_path TEXT NOT NULL,
  size INTEGER,
  PRIMARY KEY (model_id, path)
);
CREATE INDEX IF NOT EXISTS idx_model_files_blob ON model_files(blob_sha256);
CREATE TABLE IF NOT EXISTS downloads (
  id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  revision TEXT NOT NULL,
  variant_key TEXT NOT NULL,
  state TEXT NOT NULL,
  plan_json TEXT NOT NULL,
  error TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS conversations (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
  last_message_at INTEGER NOT NULL, selected_model_artifact_id TEXT, is_temporary INTEGER NOT NULL DEFAULT 0,
  title_user_edited INTEGER NOT NULL DEFAULT 0, schema_version INTEGER NOT NULL DEFAULT 2
);
CREATE INDEX IF NOT EXISTS idx_conversations_last_message ON conversations(last_message_at DESC);
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  sequence_no INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'completed',
  created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL, originating_model_id TEXT, originating_artifact_id TEXT,
  error_text TEXT, token_count INTEGER, parent_message_id TEXT, metadata_json TEXT, UNIQUE(conversation_id, sequence_no)
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, sequence_no);
CREATE TABLE IF NOT EXISTS summary_checkpoints (
  id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  start_sequence_no INTEGER NOT NULL, end_sequence_no INTEGER NOT NULL, summary_text TEXT NOT NULL,
  generated_by_model_id TEXT NOT NULL, prompt_version INTEGER NOT NULL DEFAULT 1,
  verification_status TEXT NOT NULL DEFAULT 'model_generated', source_hash TEXT NOT NULL DEFAULT '',
  created_at INTEGER NOT NULL, is_valid INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY, key TEXT NOT NULL, value TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'fact',
  scope TEXT NOT NULL DEFAULT 'global', is_enabled INTEGER NOT NULL DEFAULT 1, user_approved INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL, source_conversation_id TEXT, status TEXT NOT NULL DEFAULT 'active'
);
CREATE TABLE IF NOT EXISTS memory_sources (
  memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
  message_id TEXT REFERENCES messages(id) ON DELETE CASCADE,
  source_type TEXT NOT NULL DEFAULT 'explicit_user', added_at INTEGER NOT NULL,
  PRIMARY KEY (memory_id, conversation_id, message_id)
);
CREATE TABLE IF NOT EXISTS app_memory_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS migration_log (source TEXT PRIMARY KEY, completed_at TEXT NOT NULL, detail TEXT);
"#)];

pub struct Db {
    pub conn: Connection,
}

impl Db {
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        let conn = Connection::open(path)?;
        Self::init(conn)
    }
    pub fn open_in_memory() -> rusqlite::Result<Self> { Self::init(Connection::open_in_memory()?) }

    fn init(conn: Connection) -> rusqlite::Result<Self> {
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;")?;
        let current: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        for (v, sql) in MIGRATIONS {
            if *v > current {
                let tx = conn.unchecked_transaction()?;
                tx.execute_batch(sql)?;
                tx.execute_batch(&format!("PRAGMA user_version = {v}"))?;
                tx.commit()?;
            }
        }
        Ok(Self { conn })
    }

    pub fn user_version(&self) -> i64 { self.conn.query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap_or(0) }

    // ---------------------------------------------------------- models
    pub fn upsert_model(&self, d: &ModelDescriptor, file_rows: &[(String, Option<String>, String, Option<u64>)]) -> rusqlite::Result<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO models (id, descriptor_json, format, tasks, architecture, repository, revision, total_size, external, installed_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
             ON CONFLICT(id) DO UPDATE SET descriptor_json=excluded.descriptor_json, format=excluded.format, tasks=excluded.tasks,
               architecture=excluded.architecture, total_size=excluded.total_size",
            params![
                d.id, serde_json::to_string(d).unwrap(), d.format.to_string(), serde_json::to_string(&d.tasks).unwrap(),
                d.architecture.model_type, d.repository, d.revision, d.total_size as i64, d.external as i64, d.installed_at.to_rfc3339()
            ],
        )?;
        tx.execute("DELETE FROM model_files WHERE model_id = ?1", [&d.id])?;
        for (path, blob, abs, size) in file_rows {
            tx.execute("INSERT INTO model_files (model_id, path, blob_sha256, absolute_path, size) VALUES (?1,?2,?3,?4,?5)",
                params![d.id, path, blob, abs, size.map(|s| s as i64)])?;
        }
        tx.commit()
    }

    pub fn models(&self) -> rusqlite::Result<Vec<ModelDescriptor>> {
        let mut st = self.conn.prepare("SELECT descriptor_json FROM models ORDER BY installed_at DESC")?;
        let rows = st.query_map([], |r| r.get::<_, String>(0))?;
        Ok(rows.filter_map(|r| r.ok()).filter_map(|j| serde_json::from_str(&j).ok()).collect())
    }

    pub fn model(&self, id: &str) -> rusqlite::Result<Option<ModelDescriptor>> {
        Ok(self.conn.query_row("SELECT descriptor_json FROM models WHERE id=?1", [id], |r| r.get::<_, String>(0)).optional()?
            .and_then(|j| serde_json::from_str(&j).ok()))
    }

    /// Removes the model row and returns blobs that are no longer referenced
    /// by any model and may be deleted. External files are never returned.
    pub fn delete_model(&self, id: &str) -> rusqlite::Result<Vec<String>> {
        let tx = self.conn.unchecked_transaction()?;
        let external: bool = tx.query_row("SELECT external FROM models WHERE id=?1", [id], |r| r.get::<_, i64>(0)).optional()?.unwrap_or(0) != 0;
        let blobs: Vec<String> = {
            let mut st = tx.prepare("SELECT DISTINCT blob_sha256 FROM model_files WHERE model_id=?1 AND blob_sha256 IS NOT NULL")?;
            let v = st.query_map([id], |r| r.get(0))?.filter_map(|r| r.ok()).collect();
            v
        };
        tx.execute("DELETE FROM models WHERE id=?1", [id])?;
        let mut orphans = vec![];
        if !external {
            for b in blobs {
                let still: i64 = tx.query_row("SELECT COUNT(*) FROM model_files WHERE blob_sha256=?1", [&b], |r| r.get(0))?;
                if still == 0 { orphans.push(b); }
            }
        }
        tx.commit()?;
        Ok(orphans)
    }

    pub fn blob_ref_count(&self, sha: &str) -> rusqlite::Result<i64> {
        self.conn.query_row("SELECT COUNT(*) FROM model_files WHERE blob_sha256=?1", [sha], |r| r.get(0))
    }

    // ---------------------------------------------------------- settings
    pub fn set_setting(&self, key: &str, v: &serde_json::Value) -> rusqlite::Result<()> {
        self.conn.execute("INSERT INTO settings(key, value_json) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json", params![key, v.to_string()])?;
        Ok(())
    }
    pub fn setting(&self, key: &str) -> Option<serde_json::Value> {
        self.conn.query_row("SELECT value_json FROM settings WHERE key=?1", [key], |r| r.get::<_, String>(0)).optional().ok().flatten()
            .and_then(|s| serde_json::from_str(&s).ok())
    }

    // ---------------------------------------------------------- downloads
    pub fn save_download(&self, id: &str, repo: &str, rev: &str, variant: &str, state: &str, plan: &serde_json::Value, error: Option<&str>) -> rusqlite::Result<()> {
        let now = chrono::Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO downloads(id, repo_id, revision, variant_key, state, plan_json, error, created_at, updated_at) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?8)
             ON CONFLICT(id) DO UPDATE SET state=excluded.state, error=excluded.error, updated_at=excluded.updated_at, plan_json=excluded.plan_json",
            params![id, repo, rev, variant, state, plan.to_string(), error, now])?;
        Ok(())
    }
    /// Downloads that were running when the app closed (for resume).
    pub fn unfinished_downloads(&self) -> rusqlite::Result<Vec<(String, serde_json::Value, String)>> {
        let mut st = self.conn.prepare("SELECT id, plan_json, state FROM downloads WHERE state IN ('queued','running','paused')")?;
        let v = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?
            .filter_map(|r| r.ok()).filter_map(|(a, b, c)| Some((a, serde_json::from_str(&b).ok()?, c))).collect();
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(id: &str, external: bool) -> ModelDescriptor {
        ModelDescriptor {
            id: id.into(), display_name: id.into(), publisher: None, repository: Some("o/r".into()), revision: Some("abc".into()),
            tasks: vec![ModelTask::TextGeneration], format: ModelFormat::Gguf, architecture: Default::default(), files: vec![], total_size: 10,
            install_dir: "x".into(), external, preferred_runtime: None, integrity: IntegrityStatus::PublisherVerified,
            compatibility: CompatibilityStatus::Ready, input_modalities: vec![Modality::Text], trusted_custom_code_hash: None, installed_at: chrono::Utc::now(),
        }
    }

    #[test]
    fn migrations_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.db");
        assert_eq!(Db::open(&p).unwrap().user_version(), SCHEMA_VERSION);
        assert_eq!(Db::open(&p).unwrap().user_version(), SCHEMA_VERSION);
    }

    #[test]
    fn shared_blobs_survive_until_last_reference() {
        let db = Db::open_in_memory().unwrap();
        let row = |b: &str| vec![("w.gguf".to_string(), Some(b.to_string()), "C:/x".to_string(), Some(10u64))];
        db.upsert_model(&d("a", false), &row("H1")).unwrap();
        db.upsert_model(&d("b", false), &row("H1")).unwrap();
        assert_eq!(db.blob_ref_count("H1").unwrap(), 2);
        assert!(db.delete_model("a").unwrap().is_empty(), "b still uses H1");
        assert_eq!(db.delete_model("b").unwrap(), vec!["H1".to_string()]);
        assert_eq!(db.models().unwrap().len(), 0);
    }

    #[test]
    fn external_files_never_orphaned() {
        let db = Db::open_in_memory().unwrap();
        db.upsert_model(&d("legacy", true), &[("q.gguf".into(), Some("H2".into()), "C:/old/q.gguf".into(), Some(1))]).unwrap();
        assert!(db.delete_model("legacy").unwrap().is_empty());
    }

    #[test]
    fn settings_and_downloads() {
        let db = Db::open_in_memory().unwrap();
        db.set_setting("engine", &serde_json::json!({"ctx": 8192})).unwrap();
        assert_eq!(db.setting("engine").unwrap()["ctx"], 8192);
        db.save_download("j1", "o/r", "abc", "gguf:x", "running", &serde_json::json!({}), None).unwrap();
        db.save_download("j2", "o/r", "abc", "gguf:y", "completed", &serde_json::json!({}), None).unwrap();
        assert_eq!(db.unfinished_downloads().unwrap().len(), 1);
    }
}
