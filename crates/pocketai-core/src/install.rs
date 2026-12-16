//! Snapshot installer: downloads every file of a selected
//! [`InstallVariant`], commits it into the content-addressed store and
//! registers a [`ModelDescriptor`]. Jobs persist in SQLite and resume after
//! restart.

use crate::analysis::{InstallVariant, RepoAnalysis};
use crate::db::Db;
use crate::download::{self, Downloader, FileTarget, Progress};
use crate::gguf;
use crate::hf;
use crate::model::*;
use crate::store::{sanitize_id, ModelStore};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallPlan {
    pub job_id: String,
    pub model_id: String,
    pub display_name: String,
    pub repo_id: String,
    pub publisher: Option<String>,
    pub commit_sha: String,
    pub variant: InstallVariant,
    pub preferred_runtime: Option<RuntimeId>,
}

impl InstallPlan {
    pub fn new(a: &RepoAnalysis, variant: &InstallVariant, preferred_runtime: Option<RuntimeId>) -> Option<Self> {
        let sha = a.commit_sha.clone()?;
        let short = &sha[..sha.len().min(8)];
        let model_id = sanitize_id(&format!("{}-{}-{}", a.repo_id, variant.quantization.clone().unwrap_or_else(|| variant.format.to_string()), short));
        Some(Self {
            job_id: uuid::Uuid::new_v4().to_string(),
            display_name: format!("{} · {}", a.repo_id.rsplit('/').next().unwrap_or(&a.repo_id), variant.label),
            model_id,
            repo_id: a.repo_id.clone(),
            publisher: a.publisher.clone(),
            commit_sha: sha,
            variant: variant.clone(),
            preferred_runtime,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobState { Queued, Running, Paused, Verifying, Completed, Failed, Cancelled }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSnapshot {
    pub job_id: String,
    pub model_id: String,
    pub display_name: String,
    pub state: JobState,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub current_file: Option<String>,
    pub files_done: usize,
    pub files_total: usize,
    pub bytes_per_second: f64,
    pub eta_seconds: Option<u64>,
    pub error: Option<String>,
}

struct Job {
    plan: InstallPlan,
    cancel: CancellationToken,
    pause: CancellationToken,
    snap: JobSnapshot,
}

#[derive(Clone)]
pub struct InstallManager {
    store: ModelStore,
    db: Arc<Mutex<Db>>,
    token: Arc<Mutex<Option<String>>>,
    jobs: Arc<Mutex<HashMap<String, Job>>>,
    /// Serialises snapshot installs; each file is still segmented in parallel.
    slots: Arc<tokio::sync::Semaphore>,
}

impl InstallManager {
    pub fn new(store: ModelStore, db: Arc<Mutex<Db>>, concurrent_jobs: usize) -> Self {
        Self { store, db, token: Arc::new(Mutex::new(None)), jobs: Default::default(), slots: Arc::new(tokio::sync::Semaphore::new(concurrent_jobs.max(1))) }
    }
    pub fn set_hf_token(&self, t: Option<String>) { *self.token.lock().unwrap() = t; }

    pub fn snapshots(&self) -> Vec<JobSnapshot> { self.jobs.lock().unwrap().values().map(|j| j.snap.clone()).collect() }

    fn persist(&self, plan: &InstallPlan, state: &str, err: Option<&str>) {
        let _ = self.db.lock().unwrap().save_download(&plan.job_id, &plan.repo_id, &plan.commit_sha, &plan.variant.key, state, &serde_json::to_value(plan).unwrap(), err);
    }

    /// Queue a job. Rejects duplicates (same model id already installed or
    /// being installed).
    pub fn enqueue(&self, plan: InstallPlan, free_bytes: u64) -> Result<String, String> {
        if self.db.lock().unwrap().model(&plan.model_id).ok().flatten().is_some() {
            return Err("This model is already installed.".into());
        }
        {
            let jobs = self.jobs.lock().unwrap();
            if jobs.values().any(|j| j.plan.model_id == plan.model_id && matches!(j.snap.state, JobState::Queued | JobState::Running | JobState::Paused | JobState::Verifying)) {
                return Err("This model is already downloading.".into());
            }
        }
        if !plan.variant.blockers.is_empty() {
            return Err(plan.variant.blockers.join(" "));
        }
        download::preflight(plan.variant.download_bytes, free_bytes).map_err(|e| e.to_string())?;
        let id = plan.job_id.clone();
        self.persist(&plan, "queued", None);
        self.start(plan);
        Ok(id)
    }

    /// Resume jobs persisted as queued/running/paused (called on startup).
    pub fn restore(&self) {
        let rows = self.db.lock().unwrap().unfinished_downloads().unwrap_or_default();
        for (_, plan, state) in rows {
            if let Ok(plan) = serde_json::from_value::<InstallPlan>(plan) {
                if state == "paused" {
                    let snap = initial_snap(&plan, JobState::Paused);
                    self.jobs.lock().unwrap().insert(plan.job_id.clone(), Job { plan, cancel: CancellationToken::new(), pause: CancellationToken::new(), snap });
                } else {
                    self.start(plan);
                }
            }
        }
    }

    fn start(&self, plan: InstallPlan) {
        let job_id = plan.job_id.clone();
        let cancel = CancellationToken::new();
        let pause = CancellationToken::new();
        self.jobs.lock().unwrap().insert(job_id.clone(), Job { plan: plan.clone(), cancel: cancel.clone(), pause: pause.clone(), snap: initial_snap(&plan, JobState::Queued) });
        let this = self.clone();
        tokio::spawn(async move {
            let _permit = this.slots.clone().acquire_owned().await;
            let res = this.run(&plan, cancel, pause).await;
            let (state, err) = match &res {
                Ok(()) => (JobState::Completed, None),
                Err(download::DownloadError::Paused) => (JobState::Paused, None),
                Err(download::DownloadError::Cancelled) => (JobState::Cancelled, None),
                Err(e) => (JobState::Failed, Some(e.to_string())),
            };
            this.update(&job_id, |s| { s.state = state; s.error = err.clone(); s.bytes_per_second = 0.0; s.eta_seconds = None; });
            let label = match state { JobState::Completed => "completed", JobState::Paused => "paused", JobState::Cancelled => "cancelled", _ => "failed" };
            this.persist(&plan, label, err.as_deref());
            if state == JobState::Cancelled { let _ = std::fs::remove_dir_all(this.store.staging_dir(&plan.job_id)); }
        });
    }

    pub fn pause(&self, job: &str) { if let Some(j) = self.jobs.lock().unwrap().get(job) { j.pause.cancel(); } }
    pub fn cancel(&self, job: &str) {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(j) = jobs.get_mut(job) {
            j.cancel.cancel();
            if j.snap.state == JobState::Paused {
                j.snap.state = JobState::Cancelled;
                let _ = std::fs::remove_dir_all(self.store.staging_dir(job));
                let plan = j.plan.clone();
                drop(jobs);
                self.persist(&plan, "cancelled", None);
            }
        }
    }
    pub fn resume(&self, job: &str) {
        let plan = { self.jobs.lock().unwrap().get(job).filter(|j| j.snap.state == JobState::Paused || j.snap.state == JobState::Failed).map(|j| j.plan.clone()) };
        if let Some(p) = plan { self.persist(&p, "queued", None); self.start(p); }
    }

    fn update(&self, job: &str, f: impl FnOnce(&mut JobSnapshot)) {
        if let Some(j) = self.jobs.lock().unwrap().get_mut(job) { f(&mut j.snap); }
    }

    async fn run(&self, plan: &InstallPlan, cancel: CancellationToken, pause: CancellationToken) -> Result<(), download::DownloadError> {
        self.persist(plan, "running", None);
        self.update(&plan.job_id, |s| s.state = JobState::Running);
        let token = self.token.lock().unwrap().clone();
        let dl = Downloader::new(token);
        let staging = self.store.staging_dir(&plan.job_id);
        let total: u64 = plan.variant.download_bytes;
        let mut done_bytes = 0u64;
        let started = Instant::now();
        let mut ewma = 0.0f64;
        let mut committed: Vec<(ModelFile, std::path::PathBuf, Option<String>)> = vec![];

        for (i, f) in plan.variant.files.iter().enumerate() {
            let staged = ModelStore::safe_join(&staging, &f.path).map_err(|e| download::DownloadError::Network(e.to_string()))?;
            let target = FileTarget { url: hf::resolve_url(&plan.repo_id, &plan.commit_sha, &f.path), dest: staged.clone(), expected_size: f.size, publisher_sha256: f.publisher_sha256.clone() };
            let progress = Arc::new(Progress::default());
            self.update(&plan.job_id, |s| s.current_file = Some(f.path.clone()));
            // Progress pump.
            let (this, pid, p2, base) = (self.clone(), plan.job_id.clone(), progress.clone(), done_bytes);
            let stop = CancellationToken::new();
            let stop2 = stop.clone();
            let pump = tokio::spawn(async move {
                let mut last = (Instant::now(), p2.downloaded.load(Ordering::Relaxed));
                loop {
                    tokio::select! { _ = stop2.cancelled() => break, _ = tokio::time::sleep(std::time::Duration::from_millis(250)) => {} }
                    let now = p2.downloaded.load(Ordering::Relaxed);
                    let dt = last.0.elapsed().as_secs_f64().max(1e-3);
                    let rate = (now.saturating_sub(last.1)) as f64 / dt;
                    ewma = if ewma == 0.0 { rate } else { ewma * 0.8 + rate * 0.2 };
                    last = (Instant::now(), now);
                    let dl = base + now;
                    this.update(&pid, |s| {
                        s.downloaded_bytes = dl;
                        s.bytes_per_second = ewma;
                        s.eta_seconds = (ewma > 1.0).then(|| (total.saturating_sub(dl) as f64 / ewma) as u64);
                    });
                }
                ewma
            });
            let out = dl.download(&target, progress.clone(), cancel.clone(), pause.clone()).await;
            stop.cancel();
            ewma = pump.await.unwrap_or(ewma);
            let out = out?;
            done_bytes += out.size;
            let blob = if f.publisher_sha256.is_some() { Some(out.sha256.clone()) } else { None };
            committed.push((f.clone(), staged, blob));
            self.update(&plan.job_id, |s| { s.files_done = i + 1; s.downloaded_bytes = done_bytes; });
        }
        let _ = started;

        // Commit into the store.
        self.update(&plan.job_id, |s| s.state = JobState::Verifying);
        let mut rows = vec![];
        let mut files = vec![];
        for (f, staged, blob) in committed {
            let _ = std::fs::remove_file(download::marker_path(&staged));
            let dest = match &blob {
                Some(sha) => self.store.commit_blob(&staged, sha, &plan.model_id, &f.path),
                None => self.store.commit_plain(&staged, &plan.model_id, &f.path),
            }.map_err(|e| download::DownloadError::Network(e.to_string()))?;
            rows.push((f.path.clone(), blob.clone(), dest.to_string_lossy().into_owned(), f.size));
            files.push(f);
        }
        let _ = std::fs::remove_dir_all(&staging);
        let snapshot = self.store.snapshot_dir(&plan.model_id);

        // Confirm GGUF metadata from the real file (pre-download analysis may
        // have been partial).
        let mut arch = plan.variant.architecture.clone();
        let mut tasks = plan.variant.tasks.clone();
        if plan.variant.format == ModelFormat::Gguf {
            if let Some(first) = files.iter().find(|f| matches!(f.role, FileRole::Weights | FileRole::WeightsShard)) {
                if let Ok(h) = gguf::read_metadata_file(&snapshot.join(&first.path)) {
                    tasks = crate::analysis::tasks_from_gguf(&h, files.iter().any(|f| f.role == FileRole::Projector));
                    arch.model_type = h.architecture().map(str::to_string);
                    arch.context_length = h.context_length();
                    arch.block_count = h.block_count().map(|v| v as u32);
                    arch.attention_heads = h.head_count().map(|v| v as u32);
                    arch.kv_heads = h.head_count_kv().map(|v| v as u32);
                    arch.head_dim = h.key_length().map(|v| v as u32);
                }
            }
        }
        let integrity = if files.iter().filter(|f| matches!(f.role, FileRole::Weights | FileRole::WeightsShard | FileRole::Projector)).all(|f| f.publisher_sha256.is_some()) { IntegrityStatus::PublisherVerified } else { IntegrityStatus::LocallyHashed };
        let desc = ModelDescriptor {
            id: plan.model_id.clone(),
            display_name: plan.display_name.clone(),
            publisher: plan.publisher.clone(),
            repository: Some(plan.repo_id.clone()),
            revision: Some(plan.commit_sha.clone()),
            tasks,
            format: plan.variant.format.clone(),
            architecture: arch,
            total_size: files.iter().filter_map(|f| f.size).sum(),
            files,
            install_dir: snapshot.to_string_lossy().into_owned(),
            external: false,
            preferred_runtime: plan.preferred_runtime,
            integrity,
            compatibility: CompatibilityStatus::Experimental, // re-routed by the app after install
            input_modalities: plan.variant.input_modalities.clone(),
            trusted_custom_code_hash: None,
            installed_at: chrono::Utc::now(),
        };
        self.db.lock().unwrap().upsert_model(&desc, &rows).map_err(|e| download::DownloadError::Network(e.to_string()))?;
        Ok(())
    }

    /// Deletes a model and any blobs no other model references.
    pub fn delete_model(&self, model_id: &str) -> anyhow::Result<()> {
        let desc = self.db.lock().unwrap().model(model_id)?;
        let orphans = self.db.lock().unwrap().delete_model(model_id)?;
        if let Some(d) = desc {
            if !d.external { self.store.remove_snapshot(model_id)?; }
        }
        for b in orphans { self.store.remove_blob(&b)?; }
        Ok(())
    }
}

fn initial_snap(plan: &InstallPlan, state: JobState) -> JobSnapshot {
    JobSnapshot {
        job_id: plan.job_id.clone(), model_id: plan.model_id.clone(), display_name: plan.display_name.clone(), state,
        downloaded_bytes: 0, total_bytes: plan.variant.download_bytes, current_file: None, files_done: 0,
        files_total: plan.variant.files.len(), bytes_per_second: 0.0, eta_seconds: None, error: None,
    }
}
