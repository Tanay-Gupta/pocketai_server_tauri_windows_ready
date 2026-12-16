//! Content-addressed model store.
//!
//! ```text
//! <root>/blobs/sha256/<hash>                  large weights, stored once
//! <root>/snapshots/<model-id>/<repo path>     hard links into blobs + small files
//! <root>/staging/<job-id>/...                 in-flight downloads
//! ```
//! A GGUF used by two model configurations (e.g. the same weights with two
//! projectors, or a SafeTensors snapshot routed to two runtimes) is stored
//! once. Hard links work without elevation on NTFS within one volume, and
//! `blobs/` and `snapshots/` always share a volume. Blobs are deleted only
//! when [`crate::db::Db::delete_model`] reports them orphaned.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct ModelStore {
    pub root: PathBuf,
}

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("unsafe path in model snapshot: {0}")]
    UnsafePath(String),
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
}

impl ModelStore {
    pub fn new(root: impl Into<PathBuf>) -> Self { Self { root: root.into() } }

    pub fn blob_path(&self, sha256: &str) -> PathBuf { self.root.join("blobs").join("sha256").join(sha256.to_ascii_lowercase()) }
    pub fn snapshot_dir(&self, model_id: &str) -> PathBuf { self.root.join("snapshots").join(sanitize_id(model_id)) }
    pub fn staging_dir(&self, job: &str) -> PathBuf { self.root.join("staging").join(sanitize_id(job)) }

    /// Resolve a repository-relative path under `base`, refusing traversal.
    pub fn safe_join(base: &Path, rel: &str) -> Result<PathBuf, StoreError> {
        if !crate::hf::valid_repo_path(rel) { return Err(StoreError::UnsafePath(rel.into())); }
        let mut p = base.to_path_buf();
        for seg in rel.split('/') {
            if seg.contains(':') || seg.ends_with('.') || seg.ends_with(' ') { return Err(StoreError::UnsafePath(rel.into())); }
            let upper = seg.split('.').next().unwrap_or("").to_ascii_uppercase();
            if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "COM1" | "COM2" | "COM3" | "COM4" | "LPT1" | "LPT2" | "LPT3") {
                return Err(StoreError::UnsafePath(rel.into()));
            }
            p.push(seg);
        }
        Ok(p)
    }

    /// Move a verified staged file into the blob store (or drop it if an
    /// identical blob already exists) and hard-link it into the snapshot.
    pub fn commit_blob(&self, staged: &Path, sha256: &str, model_id: &str, rel: &str) -> Result<PathBuf, StoreError> {
        let blob = self.blob_path(sha256);
        std::fs::create_dir_all(blob.parent().unwrap())?;
        if blob.exists() {
            std::fs::remove_file(staged)?;
        } else {
            std::fs::rename(staged, &blob)?;
        }
        let dest = Self::safe_join(&self.snapshot_dir(model_id), rel)?;
        std::fs::create_dir_all(dest.parent().unwrap())?;
        if dest.exists() { std::fs::remove_file(&dest)?; }
        std::fs::hard_link(&blob, &dest)?;
        Ok(dest)
    }

    /// Small, non-LFS files are copied into the snapshot directly.
    pub fn commit_plain(&self, staged: &Path, model_id: &str, rel: &str) -> Result<PathBuf, StoreError> {
        let dest = Self::safe_join(&self.snapshot_dir(model_id), rel)?;
        std::fs::create_dir_all(dest.parent().unwrap())?;
        std::fs::rename(staged, &dest)?;
        Ok(dest)
    }

    pub fn remove_snapshot(&self, model_id: &str) -> std::io::Result<()> {
        let d = self.snapshot_dir(model_id);
        if d.exists() { std::fs::remove_dir_all(d)?; }
        Ok(())
    }

    pub fn remove_blob(&self, sha256: &str) -> std::io::Result<()> {
        let p = self.blob_path(sha256);
        if p.exists() { std::fs::remove_file(p)?; }
        Ok(())
    }
}

pub fn sanitize_id(id: &str) -> String {
    let s: String = id.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c.to_ascii_lowercase() } else { '-' }).collect();
    let s = s.trim_matches(|c| c == '.' || c == '-').to_string();
    if s.is_empty() { "model".into() } else { s.chars().take(120).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_and_links() {
        let t = tempfile::tempdir().unwrap();
        let s = ModelStore::new(t.path());
        let a = t.path().join("a.part");
        std::fs::write(&a, b"W").unwrap();
        let p1 = s.commit_blob(&a, "ABC", "m1", "w.gguf").unwrap();
        let b = t.path().join("b.part");
        std::fs::write(&b, b"W").unwrap();
        let p2 = s.commit_blob(&b, "abc", "m2", "sub/w.gguf").unwrap();
        assert_eq!(std::fs::read(&p1).unwrap(), b"W");
        assert_eq!(std::fs::read(&p2).unwrap(), b"W");
        assert!(!b.exists());
        s.remove_snapshot("m1").unwrap();
        assert!(s.blob_path("abc").exists() && p2.exists());
    }

    #[test]
    fn unsafe_paths() {
        let b = Path::new("/r");
        assert!(ModelStore::safe_join(b, "../x").is_err());
        assert!(ModelStore::safe_join(b, "a/../../x").is_err());
        assert!(ModelStore::safe_join(b, "C:x").is_err());
        assert!(ModelStore::safe_join(b, "con.txt").is_err());
        assert!(ModelStore::safe_join(b, "unet/model.safetensors").is_ok());
        assert_eq!(sanitize_id("Qwen/Qwen2.5:Q4"), "qwen-qwen2.5-q4");
    }
}
