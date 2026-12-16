//! Reliable model downloader (port of the Flutter P3/P4 download stack).
//!
//! Preserved behaviour:
//! * streaming, HTTP Range, manual redirect validation ([`policy`]);
//! * segmented parallel download for files ≥ 128 MiB: 16 MiB work units,
//!   2 workers, 4 for files ≥ 256 MiB ([`SEGMENT_*`]);
//! * crash-safe resume: `<file>.part` + atomically replaced `<file>.part.meta`
//!   that records only bytes that were `fsync`ed (≤ 8 MiB redone per unit);
//! * retry with backoff and `Retry-After` ([`retry`]);
//! * pause (keep partial) vs cancel (delete partial);
//! * SHA-256 verified against the **publisher** hash; a locally computed hash
//!   with no publisher hash is recorded as `LocallyHashed`, never "verified";
//! * atomic placement: rename `.part` → final only after verification, then a
//!   `.verified` marker;
//! * storage preflight and per-target locking to prevent duplicates.

pub mod policy;
pub mod retry;

use crate::gguf::{self, GgufMetadata};
use crate::model::IntegrityStatus;
use futures::StreamExt;
use policy::RedirectChain;
use retry::RetryPolicy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;
use url::Url;

pub const SEGMENT_THRESHOLD: u64 = 128 * 1024 * 1024;
pub const SEGMENT_UNIT: u64 = 16 * 1024 * 1024;
pub const SEGMENT_LARGE_THRESHOLD: u64 = 256 * 1024 * 1024;
pub const SEGMENT_WORKERS_INITIAL: usize = 2;
pub const SEGMENT_WORKERS_MAX: usize = 4;
pub const DURABLE_STRIDE: u64 = 8 * 1024 * 1024;
pub const STORAGE_MARGIN: u64 = 512 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    #[error("cancelled")]
    Cancelled,
    #[error("paused")]
    Paused,
    #[error("{0}")]
    Policy(#[from] policy::PolicyError),
    #[error("HTTP {0}")]
    Http(u16),
    #[error("authentication required (HTTP {0}); this repository may be gated or private")]
    Auth(u16),
    #[error("network error: {0}")]
    Network(String),
    #[error("server returned {actual} bytes, expected {expected}")]
    SizeMismatch { expected: u64, actual: u64 },
    #[error("SHA-256 mismatch: expected {expected}, got {actual}")]
    Integrity { expected: String, actual: String },
    #[error("not enough disk space: need {needed} bytes, {free} free")]
    InsufficientStorage { needed: u64, free: u64 },
    #[error("this file is already being downloaded")]
    Duplicate,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl DownloadError {
    fn retryable(&self) -> bool {
        match self {
            Self::Network(_) => true,
            Self::Http(s) => RetryPolicy::is_transient_status(*s),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileTarget {
    pub url: String,
    pub dest: PathBuf,
    pub expected_size: Option<u64>,
    pub publisher_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileOutcome {
    pub dest: PathBuf,
    pub size: u64,
    pub sha256: String,
    pub integrity: IntegrityStatus,
    pub resumed_from: u64,
}

/// Shared live counters for progress UI and metrics.
#[derive(Debug, Default)]
pub struct Progress {
    pub downloaded: AtomicU64,
    pub total: AtomicU64,
}

pub fn preflight(needed: u64, free: u64) -> Result<(), DownloadError> {
    if free < needed.saturating_add(STORAGE_MARGIN) {
        return Err(DownloadError::InsufficientStorage { needed: needed + STORAGE_MARGIN, free });
    }
    Ok(())
}

pub fn part_path(dest: &Path) -> PathBuf { suffixed(dest, ".part") }
pub fn meta_path(dest: &Path) -> PathBuf { suffixed(dest, ".part.meta") }
pub fn marker_path(dest: &Path) -> PathBuf { suffixed(dest, ".verified") }
fn suffixed(p: &Path, s: &str) -> PathBuf {
    let mut o = p.as_os_str().to_owned();
    o.push(s);
    PathBuf::from(o)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SegmentMeta {
    pub schema: u32,
    pub identity: String,
    pub size: u64,
    /// Durable bytes from the start of each unit.
    pub filled: Vec<u64>,
}

impl SegmentMeta {
    pub fn new(identity: String, size: u64) -> Self {
        let n = size.div_ceil(SEGMENT_UNIT).max(1) as usize;
        Self { schema: 1, identity, size, filled: vec![0; n] }
    }
    pub fn unit_range(&self, i: usize) -> (u64, u64) {
        let start = i as u64 * SEGMENT_UNIT;
        (start, (start + SEGMENT_UNIT).min(self.size))
    }
    pub fn committed(&self) -> u64 { self.filled.iter().sum() }
    pub fn pending_units(&self) -> Vec<usize> {
        (0..self.filled.len()).filter(|&i| { let (s, e) = self.unit_range(i); self.filled[i] < e - s }).collect()
    }
    fn valid(&self) -> bool {
        self.schema == 1
            && self.filled.len() == self.size.div_ceil(SEGMENT_UNIT).max(1) as usize
            && self.filled.iter().enumerate().all(|(i, f)| { let (s, e) = self.unit_range(i); *f <= e - s })
    }
}

fn write_meta_atomic(path: &Path, meta: &SegmentMeta) -> std::io::Result<()> {
    let tmp = suffixed(path, ".tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        std::io::Write::write_all(&mut f, &serde_json::to_vec(meta).expect("meta json"))?;
        f.sync_all()?;
    }
    std::fs::rename(tmp, path)
}

fn read_meta(path: &Path) -> Option<SegmentMeta> {
    let m: SegmentMeta = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    m.valid().then_some(m)
}

/// Prevents two jobs writing the same destination (port of `artifact_lock`).
#[derive(Default, Clone)]
pub struct TargetLocks(Arc<Mutex<HashSet<PathBuf>>>);

pub struct TargetGuard { locks: TargetLocks, key: PathBuf }
impl Drop for TargetGuard {
    fn drop(&mut self) { self.locks.0.lock().unwrap().remove(&self.key); }
}
impl TargetLocks {
    pub fn acquire(&self, p: &Path) -> Result<TargetGuard, DownloadError> {
        let key = PathBuf::from(p.to_string_lossy().to_lowercase());
        if !self.0.lock().unwrap().insert(key.clone()) {
            return Err(DownloadError::Duplicate);
        }
        Ok(TargetGuard { locks: self.clone(), key })
    }
}

#[derive(Clone)]
pub struct Downloader {
    http: reqwest::Client,
    token: Option<String>,
    retry: RetryPolicy,
    locks: TargetLocks,
}

struct Probe { total: u64, ranges: bool }

impl Downloader {
    pub fn new(token: Option<String>) -> Self {
        Self { http: http_client(), token, retry: RetryPolicy::default(), locks: TargetLocks::default() }
    }
    pub fn with_retry(mut self, r: RetryPolicy) -> Self { self.retry = r; self }
    pub fn http(&self) -> &reqwest::Client { &self.http }

    /// Sends a GET following validated redirects. Auth only on huggingface.co.
    async fn get(&self, url: &str, range: Option<(u64, Option<u64>)>) -> Result<reqwest::Response, DownloadError> {
        send_validated(&self.http, self.token.as_deref(), url, range).await
    }

    async fn with_retries<T, F, Fut>(&self, cancel: &CancellationToken, mut f: F) -> Result<T, DownloadError>
    where F: FnMut() -> Fut, Fut: std::future::Future<Output = Result<T, (DownloadError, Option<std::time::Duration>)>> {
        let mut attempt = 0;
        loop {
            match f().await {
                Ok(v) => return Ok(v),
                Err((e, ra)) if e.retryable() && attempt < self.retry.max_retries => {
                    attempt += 1;
                    let d = self.retry.delay(attempt, ra, rand::random::<f64>());
                    tracing::warn!(attempt, delay_ms = d.as_millis() as u64, "download retry: {e}");
                    tokio::select! { _ = cancel.cancelled() => return Err(DownloadError::Cancelled), _ = tokio::time::sleep(d) => {} }
                }
                Err((e, _)) => return Err(e),
            }
        }
    }

    async fn probe(&self, url: &str, cancel: &CancellationToken) -> Result<Probe, DownloadError> {
        self.with_retries(cancel, || async move {
            let r = self.get(url, Some((0, Some(0)))).await.map_err(|e| (e, None))?;
            let st = r.status().as_u16();
            let ra = RetryPolicy::parse_retry_after(r.headers().get("retry-after").and_then(|v| v.to_str().ok()));
            match st {
                206 => {
                    let total = r.headers().get("content-range").and_then(|v| v.to_str().ok()).and_then(|v| v.rsplit('/').next()).and_then(|v| v.parse().ok());
                    total.map(|t| Probe { total: t, ranges: true }).ok_or((DownloadError::Network("missing Content-Range".into()), None))
                }
                200 => Ok(Probe { total: r.content_length().unwrap_or(0), ranges: false }),
                401 | 403 => Err((DownloadError::Auth(st), None)),
                s => Err((DownloadError::Http(s), ra)),
            }
        }).await
    }

    /// Downloads one file to `target.dest`. Cancelling `cancel` with
    /// `pause == true` keeps the partial file for resume.
    pub async fn download(&self, target: &FileTarget, progress: Arc<Progress>, cancel: CancellationToken, pause: CancellationToken) -> Result<FileOutcome, DownloadError> {
        let _guard = self.locks.acquire(&target.dest)?;
        Url::parse(&target.url).map_err(|_| policy::PolicyError::Untrusted).and_then(|u| policy::check_url(&u, false).map(|_| u))?;
        if let Some(parent) = target.dest.parent() { tokio::fs::create_dir_all(parent).await?; }

        // Already installed and verified?
        if let (Ok(md), Ok(marker)) = (std::fs::metadata(&target.dest), std::fs::read_to_string(marker_path(&target.dest))) {
            if target.expected_size.map_or(true, |s| s == md.len()) && target.publisher_sha256.as_deref().map_or(true, |h| marker.trim().eq_ignore_ascii_case(h)) {
                progress.total.store(md.len(), Ordering::Relaxed);
                progress.downloaded.store(md.len(), Ordering::Relaxed);
                let integrity = if target.publisher_sha256.is_some() { IntegrityStatus::PublisherVerified } else { IntegrityStatus::LocallyHashed };
                return Ok(FileOutcome { dest: target.dest.clone(), size: md.len(), sha256: marker.trim().to_string(), integrity, resumed_from: md.len() });
            }
        }

        let combined = CancellationToken::new();
        let (c1, c2, cc) = (cancel.clone(), pause.clone(), combined.clone());
        let watcher = tokio::spawn(async move { tokio::select! { _ = c1.cancelled() => {}, _ = c2.cancelled() => {} } cc.cancel(); });

        let res = self.download_inner(target, &progress, &combined).await;
        watcher.abort();
        match res {
            Err(DownloadError::Cancelled) if pause.is_cancelled() && !cancel.is_cancelled() => Err(DownloadError::Paused),
            Err(DownloadError::Cancelled) => {
                let _ = std::fs::remove_file(part_path(&target.dest));
                let _ = std::fs::remove_file(meta_path(&target.dest));
                Err(DownloadError::Cancelled)
            }
            other => other,
        }
    }

    async fn download_inner(&self, t: &FileTarget, progress: &Arc<Progress>, cancel: &CancellationToken) -> Result<FileOutcome, DownloadError> {
        let probe = self.probe(&t.url, cancel).await?;
        if let Some(exp) = t.expected_size {
            if probe.total != 0 && probe.total != exp {
                return Err(DownloadError::SizeMismatch { expected: exp, actual: probe.total });
            }
        }
        let size = t.expected_size.unwrap_or(probe.total);
        progress.total.store(size, Ordering::Relaxed);
        let part = part_path(&t.dest);
        let metap = meta_path(&t.dest);
        let identity = t.publisher_sha256.clone().unwrap_or_else(|| format!("{}#{size}", t.url));

        let mut meta = read_meta(&metap).filter(|m| m.identity == identity && m.size == size && part.exists());
        if meta.is_none() {
            let _ = std::fs::remove_file(&part);
            meta = Some(SegmentMeta::new(identity, size));
            let f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&part)?;
            if probe.ranges { f.set_len(size)?; }
            write_meta_atomic(&metap, meta.as_ref().unwrap())?;
        }
        let meta = meta.unwrap();
        let resumed_from = meta.committed();
        progress.downloaded.store(resumed_from, Ordering::Relaxed);

        if probe.ranges && size > 0 {
            let workers = if size >= SEGMENT_LARGE_THRESHOLD { SEGMENT_WORKERS_MAX } else if size >= SEGMENT_THRESHOLD { SEGMENT_WORKERS_INITIAL } else { 1 };
            self.segmented(t, &part, &metap, meta, workers, progress, cancel).await?;
        } else {
            // No range support: single stream from zero.
            self.single_stream(t, &part, progress, cancel).await?;
        }

        // Verify.
        let part2 = part.clone();
        let (actual_size, sha) = tokio::task::spawn_blocking(move || hash_file(&part2)).await.map_err(|e| DownloadError::Network(e.to_string()))??;
        if actual_size != size {
            return Err(DownloadError::SizeMismatch { expected: size, actual: actual_size });
        }
        let integrity = match &t.publisher_sha256 {
            Some(exp) if exp.eq_ignore_ascii_case(&sha) => IntegrityStatus::PublisherVerified,
            Some(exp) => {
                let _ = std::fs::remove_file(&part);
                let _ = std::fs::remove_file(&metap);
                return Err(DownloadError::Integrity { expected: exp.clone(), actual: sha });
            }
            None => IntegrityStatus::LocallyHashed,
        };
        // Atomic placement.
        std::fs::rename(&part, &t.dest)?;
        let _ = std::fs::remove_file(&metap);
        std::fs::write(marker_path(&t.dest), &sha)?;
        progress.downloaded.store(size, Ordering::Relaxed);
        Ok(FileOutcome { dest: t.dest.clone(), size, sha256: sha, integrity, resumed_from })
    }

    async fn single_stream(&self, t: &FileTarget, part: &Path, progress: &Arc<Progress>, cancel: &CancellationToken) -> Result<(), DownloadError> {
        self.with_retries(cancel, || async move {
            let resp = self.get(&t.url, None).await.map_err(|e| (e, None))?;
            let st = resp.status().as_u16();
            if st != 200 { return Err((if st == 401 || st == 403 { DownloadError::Auth(st) } else { DownloadError::Http(st) }, None)); }
            let mut f = tokio::fs::File::create(part).await.map_err(|e| (e.into(), None))?;
            progress.downloaded.store(0, Ordering::Relaxed);
            let mut stream = resp.bytes_stream();
            loop {
                let next = tokio::select! { _ = cancel.cancelled() => return Err((DownloadError::Cancelled, None)), n = stream.next() => n };
                match next {
                    Some(Ok(chunk)) => {
                        f.write_all(&chunk).await.map_err(|e| (e.into(), None))?;
                        progress.downloaded.fetch_add(chunk.len() as u64, Ordering::Relaxed);
                    }
                    Some(Err(e)) => return Err((DownloadError::Network(e.without_url().to_string()), None)),
                    None => break,
                }
            }
            f.sync_all().await.map_err(|e| (e.into(), None))?;
            Ok(())
        }).await
    }

    #[allow(clippy::too_many_arguments)]
    async fn segmented(&self, t: &FileTarget, part: &Path, metap: &Path, meta: SegmentMeta, workers: usize, progress: &Arc<Progress>, cancel: &CancellationToken) -> Result<(), DownloadError> {
        let queue: Arc<Mutex<VecDeque<usize>>> = Arc::new(Mutex::new(meta.pending_units().into()));
        let shared = Arc::new(Mutex::new(meta));
        let failure: Arc<Mutex<Option<DownloadError>>> = Arc::new(Mutex::new(None));
        let stop = cancel.child_token();

        // Periodic meta flusher.
        let flusher = {
            let (shared, metap, stop) = (shared.clone(), metap.to_path_buf(), stop.clone());
            tokio::spawn(async move {
                loop {
                    tokio::select! { _ = stop.cancelled() => break, _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {} }
                    let snap = shared.lock().unwrap().clone();
                    let _ = write_meta_atomic(&metap, &snap);
                }
            })
        };

        let mut handles = vec![];
        for _ in 0..workers {
            let (this, queue, shared, failure, stop, progress) = (self.clone(), queue.clone(), shared.clone(), failure.clone(), stop.clone(), progress.clone());
            let (url, part) = (t.url.clone(), part.to_path_buf());
            handles.push(tokio::spawn(async move {
                loop {
                    let Some(unit) = queue.lock().unwrap().pop_front() else { break };
                    let r = this.with_retries(&stop, || this.fetch_unit(&url, &part, unit, &shared, &progress, &stop)).await;
                    if let Err(e) = r {
                        let mut f = failure.lock().unwrap();
                        if f.is_none() { *f = Some(e); }
                        stop.cancel();
                        break;
                    }
                }
            }));
        }
        for h in handles { let _ = h.await; }
        stop.cancel();
        let _ = flusher.await;
        let snap = shared.lock().unwrap().clone();
        write_meta_atomic(metap, &snap)?;
        if let Some(e) = failure.lock().unwrap().take() { return Err(e); }
        if cancel.is_cancelled() { return Err(DownloadError::Cancelled); }
        if snap.committed() != snap.size { return Err(DownloadError::SizeMismatch { expected: snap.size, actual: snap.committed() }); }
        Ok(())
    }

    async fn fetch_unit(&self, url: &str, part: &Path, unit: usize, shared: &Arc<Mutex<SegmentMeta>>, progress: &Arc<Progress>, cancel: &CancellationToken) -> Result<(), (DownloadError, Option<std::time::Duration>)> {
        let (start, end, filled) = {
            let m = shared.lock().unwrap();
            let (s, e) = m.unit_range(unit);
            (s, e, m.filled[unit])
        };
        if start + filled >= end { return Ok(()); }
        let from = start + filled;
        let resp = self.get(url, Some((from, Some(end - 1)))).await.map_err(|e| (e, None))?;
        let st = resp.status().as_u16();
        let ra = RetryPolicy::parse_retry_after(resp.headers().get("retry-after").and_then(|v| v.to_str().ok()));
        if st != 206 { return Err((if st == 401 || st == 403 { DownloadError::Auth(st) } else { DownloadError::Http(st) }, ra)); }
        let mut f = tokio::fs::OpenOptions::new().write(true).open(part).await.map_err(|e| (e.into(), None))?;
        f.seek(std::io::SeekFrom::Start(from)).await.map_err(|e| (e.into(), None))?;
        let mut written = 0u64;
        let mut durable = 0u64;
        let mut stream = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::with_capacity(512 * 1024);
        loop {
            let next = tokio::select! { _ = cancel.cancelled() => None, n = stream.next() => Some(n) };
            let Some(next) = next else {
                // Cancelled: make what we wrote durable before returning.
                if !buf.is_empty() { let _ = f.write_all(&buf).await; written += buf.len() as u64; }
                if f.sync_data().await.is_ok() { shared.lock().unwrap().filled[unit] = filled + written; }
                return Err((DownloadError::Cancelled, None));
            };
            match next {
                Some(Ok(chunk)) => {
                    let room = (end - from) - written - buf.len() as u64;
                    let take = (chunk.len() as u64).min(room) as usize;
                    buf.extend_from_slice(&chunk[..take]);
                    progress.downloaded.fetch_add(take as u64, Ordering::Relaxed);
                    if buf.len() >= 512 * 1024 {
                        f.write_all(&buf).await.map_err(|e| (e.into(), None))?;
                        written += buf.len() as u64;
                        buf.clear();
                    }
                    if written - durable >= DURABLE_STRIDE {
                        f.sync_data().await.map_err(|e| (e.into(), None))?;
                        durable = written;
                        shared.lock().unwrap().filled[unit] = filled + durable;
                    }
                }
                Some(Err(e)) => {
                    // Keep durable progress; roll the progress counter back for the rest.
                    progress.downloaded.fetch_sub((written - durable) + buf.len() as u64, Ordering::Relaxed);
                    return Err((DownloadError::Network(e.without_url().to_string()), None));
                }
                None => break,
            }
        }
        if !buf.is_empty() { f.write_all(&buf).await.map_err(|e| (e.into(), None))?; written += buf.len() as u64; }
        f.sync_data().await.map_err(|e| (e.into(), None))?;
        shared.lock().unwrap().filled[unit] = filled + written;
        if filled + written != end - start {
            return Err((DownloadError::Network("connection closed before the range was complete".into()), None));
        }
        Ok(())
    }
}

pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(concat!("PocketAIServer-Windows/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(60))
        .build()
        .expect("http client")
}

pub async fn send_validated(http: &reqwest::Client, token: Option<&str>, url: &str, range: Option<(u64, Option<u64>)>) -> Result<reqwest::Response, DownloadError> {
    let start = Url::parse(url).map_err(|_| policy::PolicyError::Untrusted)?;
    let mut chain = RedirectChain::new(start)?;
    loop {
        let u = chain.current().clone();
        let mut rb = http.get(u.clone());
        if let Some((a, b)) = range {
            rb = rb.header(reqwest::header::RANGE, match b { Some(b) => format!("bytes={a}-{b}"), None => format!("bytes={a}-") });
        }
        if let (Some(t), true) = (token, policy::should_send_credentials(&u)) { rb = rb.bearer_auth(t); }
        let resp = rb.send().await.map_err(|e| DownloadError::Network(e.without_url().to_string()))?;
        if resp.status().is_redirection() {
            let loc = resp.headers().get(reqwest::header::LOCATION).and_then(|v| v.to_str().ok()).map(str::to_string);
            chain.follow(loc.as_deref())?;
            continue;
        }
        return Ok(resp);
    }
}

/// Range-fetches the start of a GGUF and parses its metadata header.
pub async fn fetch_prefix_gguf(http: &reqwest::Client, token: Option<&str>, repo: &str, sha: &str, path: &str, max: u64) -> Result<GgufMetadata, DownloadError> {
    let url = crate::hf::resolve_url(repo, sha, path);
    let resp = send_validated(http, token, &url, Some((0, Some(max - 1)))).await?;
    let st = resp.status().as_u16();
    if st != 206 && st != 200 { return Err(DownloadError::Http(st)); }
    let mut buf = Vec::new();
    let mut s = resp.bytes_stream();
    while let Some(c) = s.next().await {
        let c = c.map_err(|e| DownloadError::Network(e.without_url().to_string()))?;
        buf.extend_from_slice(&c);
        if buf.len() as u64 >= max { break; }
    }
    gguf::read_metadata(&mut std::io::Cursor::new(buf)).map_err(DownloadError::Io)
}

pub fn hash_file(p: &Path) -> std::io::Result<(u64, String)> {
    use std::io::Read;
    let mut f = std::fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut n_total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 { break; }
        h.update(&buf[..n]);
        n_total += n as u64;
    }
    Ok((n_total, hex::encode(h.finalize())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_meta_math() {
        let m = SegmentMeta::new("x".into(), SEGMENT_UNIT * 2 + 5);
        assert_eq!(m.filled.len(), 3);
        assert_eq!(m.unit_range(2), (SEGMENT_UNIT * 2, SEGMENT_UNIT * 2 + 5));
        let mut m2 = m.clone();
        m2.filled[0] = SEGMENT_UNIT;
        m2.filled[2] = 5;
        assert_eq!(m2.pending_units(), vec![1]);
        assert_eq!(m2.committed(), SEGMENT_UNIT + 5);
        m2.filled[2] = 6;
        assert!(!m2.valid());
    }

    #[test]
    fn meta_roundtrip_and_markers() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("a.gguf.part.meta");
        let m = SegmentMeta::new("id".into(), 100);
        write_meta_atomic(&p, &m).unwrap();
        assert_eq!(read_meta(&p), Some(m));
        assert_eq!(part_path(Path::new("x/a.gguf")), PathBuf::from("x/a.gguf.part"));
        assert_eq!(marker_path(Path::new("a")), PathBuf::from("a.verified"));
    }

    #[test]
    fn locks_prevent_duplicates() {
        let l = TargetLocks::default();
        let g = l.acquire(Path::new("C:/M/A.gguf")).unwrap();
        assert!(matches!(l.acquire(Path::new("c:/m/a.gguf")), Err(DownloadError::Duplicate)));
        drop(g);
        assert!(l.acquire(Path::new("c:/m/a.gguf")).is_ok());
    }

    #[test]
    fn preflight_margin() {
        assert!(preflight(100, 100 + STORAGE_MARGIN).is_ok());
        assert!(preflight(100, 99 + STORAGE_MARGIN).is_err());
    }

    #[test]
    fn hashing() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("f");
        std::fs::write(&p, b"abc").unwrap();
        let (n, h) = hash_file(&p).unwrap();
        assert_eq!(n, 3);
        assert_eq!(h, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
