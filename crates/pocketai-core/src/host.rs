//! Loaded-model host shared by Chat, Playground, the local API and the
//! controller worker. Port of the Flutter inference gate: one generation per
//! model at a time (queued, not rejected), with metrics.

use crate::model::{ModelTask, RuntimeId};
use crate::runtime::{LoadReport, LoadedModel};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{RwLock, Semaphore};

pub struct HostedModel {
    pub model: Box<dyn LoadedModel>,
    pub gate: Semaphore,
    pub requests: AtomicU64,
    pub tokens_out: AtomicU64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostedInfo {
    pub id: String,
    pub runtime: RuntimeId,
    pub tasks: Vec<ModelTask>,
    pub report: LoadReport,
    pub requests: u64,
    pub tokens_out: u64,
    pub context_length: Option<u32>,
}

#[derive(Default, Clone)]
pub struct ModelHost {
    inner: Arc<RwLock<HashMap<String, Arc<HostedModel>>>>,
    /// Model chosen as default for `/v1/chat/completions` when the request's
    /// `model` is empty and for the controller worker.
    active: Arc<RwLock<Option<String>>>,
}

impl ModelHost {
    pub async fn insert(&self, m: Box<dyn LoadedModel>) {
        let id = m.model_id().to_string();
        let old = self.inner.write().await.insert(id.clone(), Arc::new(HostedModel { model: m, gate: Semaphore::new(1), requests: AtomicU64::new(0), tokens_out: AtomicU64::new(0) }));
        if let Some(o) = old { let _ = o.model.unload().await; }
        let mut a = self.active.write().await;
        if a.is_none() { *a = Some(id); }
    }

    /// Waits for in-flight work on the model to finish, then unloads it.
    pub async fn remove(&self, id: &str) -> bool {
        let m = self.inner.write().await.remove(id);
        let mut a = self.active.write().await;
        if a.as_deref() == Some(id) { *a = None; }
        drop(a);
        match m {
            Some(m) => { let _permit = m.gate.acquire().await; let _ = m.model.unload().await; true }
            None => false,
        }
    }

    pub async fn unload_all(&self) {
        let ids: Vec<String> = self.inner.read().await.keys().cloned().collect();
        for id in ids { self.remove(&id).await; }
    }

    pub async fn get(&self, id: &str) -> Option<Arc<HostedModel>> { self.inner.read().await.get(id).cloned() }

    pub async fn set_active(&self, id: Option<String>) { *self.active.write().await = id; }
    pub async fn active_id(&self) -> Option<String> { self.active.read().await.clone() }

    /// Resolve the model for a request: explicit id, else the active model,
    /// else the only loaded model that supports `task`.
    pub async fn resolve(&self, requested: Option<&str>, task: ModelTask) -> Result<Arc<HostedModel>, String> {
        let map = self.inner.read().await;
        if let Some(id) = requested.filter(|s| !s.is_empty()) {
            let m = map.get(id).cloned().ok_or_else(|| format!("Model '{id}' is not loaded."))?;
            if !m.model.tasks().contains(&task) {
                return Err(format!("Model '{id}' does not support {}.", task.label()));
            }
            return Ok(m);
        }
        if let Some(a) = self.active.read().await.as_ref() {
            if let Some(m) = map.get(a).filter(|m| m.model.tasks().contains(&task)) { return Ok(m.clone()); }
        }
        let mut c = map.values().filter(|m| m.model.tasks().contains(&task));
        match (c.next(), c.next()) {
            (Some(m), None) => Ok(m.clone()),
            (Some(_), Some(_)) => Err(format!("Several loaded models support {}; specify \"model\".", task.label())),
            _ => Err(format!("No loaded model supports {}.", task.label())),
        }
    }

    pub async fn infos(&self) -> Vec<HostedInfo> {
        self.inner.read().await.values().map(|m| HostedInfo {
            id: m.model.model_id().into(),
            runtime: m.model.report().runtime,
            tasks: m.model.tasks(),
            report: m.model.report().clone(),
            requests: m.requests.load(Ordering::Relaxed),
            tokens_out: m.tokens_out.load(Ordering::Relaxed),
            context_length: m.model.as_text_generation().map(|t| t.context_length()),
        }).collect()
    }
}
