//! Runtime registry and capability router.
//!
//! The router never picks a runtime because a file extension matches. A
//! runtime qualifies only if it is *available* and its declared
//! capabilities cover the descriptor's format, architecture and at least one
//! of its tasks, and the adapter's own [`RuntimeAdapter::assess`] agrees.

use crate::hardware::HardwareProfile;
use crate::model::*;
use crate::runtime::{Assessment, RuntimeAdapter};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Default, Clone)]
pub struct RuntimeRegistry {
    adapters: Vec<Arc<dyn RuntimeAdapter>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub recommended: Option<RuntimeId>,
    /// Every runtime considered, best first, with its reasons.
    pub candidates: Vec<Assessment>,
    pub explanation: String,
}

/// Preference order when several runtimes are equally able.
fn preference(format: &ModelFormat, r: RuntimeId) -> u8 {
    use RuntimeId::*;
    match (format, r) {
        (ModelFormat::Gguf, LlamaCpp) => 0,
        (ModelFormat::Gguf, MistralRs) => 1,
        (ModelFormat::Onnx, OnnxRuntime) => 0,
        (ModelFormat::SafeTensors, Candle) => 0,
        (ModelFormat::SafeTensors, MistralRs) => 1,
        (_, PythonTransformers) => 5,
        _ => 3,
    }
}

fn status_rank(s: CompatibilityStatus) -> u8 {
    match s {
        CompatibilityStatus::Ready => 0,
        CompatibilityStatus::Experimental => 1,
        CompatibilityStatus::NeedsTrust => 2,
        CompatibilityStatus::NeedsRuntime => 3,
        CompatibilityStatus::Unsupported => 9,
    }
}

impl RuntimeRegistry {
    pub fn new() -> Self { Self::default() }
    pub fn register(&mut self, a: Arc<dyn RuntimeAdapter>) { self.adapters.push(a); }
    pub fn adapters(&self) -> &[Arc<dyn RuntimeAdapter>] { &self.adapters }
    pub fn get(&self, id: RuntimeId) -> Option<Arc<dyn RuntimeAdapter>> { self.adapters.iter().find(|a| a.id() == id).cloned() }
    pub fn capabilities(&self) -> Vec<RuntimeCapabilities> { self.adapters.iter().map(|a| a.capabilities()).collect() }

    pub fn route(&self, desc: &ModelDescriptor, hw: &HardwareProfile) -> RoutingDecision {
        let mut cands: Vec<Assessment> = self.adapters.iter().map(|a| precheck(a.as_ref(), desc, hw)).collect();
        cands.sort_by_key(|c| (status_rank(c.status), preference(&desc.format, c.runtime)));
        let best = cands.first().filter(|c| c.status != CompatibilityStatus::Unsupported);
        let recommended = best.filter(|c| matches!(c.status, CompatibilityStatus::Ready | CompatibilityStatus::Experimental)).map(|c| c.runtime);
        let explanation = match best {
            Some(c) if recommended.is_some() => format!(
                "{} selected: it supports {} {} models{}.",
                c.runtime.label(), desc.format, desc.architecture.model_type.as_deref().unwrap_or("this architecture"),
                if c.backends.is_empty() { String::new() } else { format!(" on {}", c.backends.iter().map(|b| b.label()).collect::<Vec<_>>().join(", ")) }
            ),
            Some(c) => format!("{}: {}", c.runtime.label(), c.reasons.join(" ")),
            None => {
                let mut why: Vec<String> = cands.iter().flat_map(|c| c.reasons.iter().map(move |r| format!("{} — {r}", c.runtime.label()))).collect();
                why.dedup();
                format!("No installed runtime can run this model. {}", why.join(" "))
            }
        };
        RoutingDecision { recommended, candidates: cands, explanation }
    }
}

/// Capability gate in front of the adapter's own assessment.
fn precheck(a: &dyn RuntimeAdapter, desc: &ModelDescriptor, hw: &HardwareProfile) -> Assessment {
    let caps = a.capabilities();
    let deny = |status, reason: String| Assessment { runtime: caps.runtime, status, tasks: vec![], reasons: vec![reason], backends: vec![] };
    if !caps.supported_formats.contains(&desc.format) {
        return deny(CompatibilityStatus::Unsupported, format!("does not load {} files.", desc.format));
    }
    let tasks: Vec<ModelTask> = desc.tasks.iter().copied().filter(|t| caps.supported_tasks.contains(t)).collect();
    if tasks.is_empty() {
        return deny(CompatibilityStatus::Unsupported, format!("does not implement {}.", desc.tasks.iter().map(|t| t.label()).collect::<Vec<_>>().join(" / ")));
    }
    let arch = desc.architecture.model_type.clone().unwrap_or_default();
    if !caps.handles_architecture(&arch) {
        return deny(CompatibilityStatus::Unsupported, format!("has no implementation of the '{}' architecture.", if arch.is_empty() { "unknown" } else { &arch }));
    }
    if !caps.available {
        return deny(CompatibilityStatus::NeedsRuntime, caps.unavailable_reason.clone().unwrap_or_else(|| "runtime is not installed.".into()));
    }
    let mut a2 = a.assess(desc, hw);
    a2.tasks.retain(|t| tasks.contains(t));
    a2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::*;
    use async_trait::async_trait;

    struct Fake { caps: RuntimeCapabilities, verified: bool }
    #[async_trait]
    impl RuntimeAdapter for Fake {
        fn id(&self) -> RuntimeId { self.caps.runtime }
        fn capabilities(&self) -> RuntimeCapabilities { self.caps.clone() }
        fn assess(&self, d: &ModelDescriptor, _: &HardwareProfile) -> Assessment {
            Assessment { runtime: self.caps.runtime, status: if self.verified { CompatibilityStatus::Ready } else { CompatibilityStatus::Experimental }, tasks: d.tasks.clone(), reasons: vec![], backends: vec![ExecutionBackend::Cpu] }
        }
        async fn load(&self, _: &ModelDescriptor, _: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> { Err(RuntimeError::Unavailable("test".into())) }
    }
    fn caps(r: RuntimeId, f: Vec<ModelFormat>, t: Vec<ModelTask>, archs: &[&str], available: bool) -> RuntimeCapabilities {
        let mut c = RuntimeCapabilities::unavailable(r, "not installed");
        c.available = available;
        if available { c.unavailable_reason = None; }
        c.supported_formats = f; c.supported_tasks = t; c.supported_architectures = archs.iter().map(|s| s.to_string()).collect();
        c
    }
    fn desc(format: ModelFormat, tasks: Vec<ModelTask>, arch: &str) -> ModelDescriptor {
        ModelDescriptor {
            id: "m".into(), display_name: "m".into(), publisher: None, repository: None, revision: None, tasks, format,
            architecture: ArchitectureInfo { model_type: Some(arch.into()), ..Default::default() }, files: vec![], total_size: 0,
            install_dir: String::new(), external: false, preferred_runtime: None, integrity: IntegrityStatus::Unverified,
            compatibility: CompatibilityStatus::Unsupported, input_modalities: vec![], trusted_custom_code_hash: None, installed_at: chrono::Utc::now(),
        }
    }
    fn registry() -> RuntimeRegistry {
        let mut r = RuntimeRegistry::new();
        r.register(Arc::new(Fake { caps: caps(RuntimeId::LlamaCpp, vec![ModelFormat::Gguf], vec![ModelTask::TextGeneration, ModelTask::Embedding], &["*"], true), verified: true }));
        r.register(Arc::new(Fake { caps: caps(RuntimeId::OnnxRuntime, vec![ModelFormat::Onnx], vec![ModelTask::Embedding, ModelTask::Reranking], &["bert", "xlm-roberta"], true), verified: false }));
        r.register(Arc::new(Fake { caps: caps(RuntimeId::PythonTransformers, vec![ModelFormat::SafeTensors, ModelFormat::Diffusers, ModelFormat::PyTorch], vec![ModelTask::TextGeneration, ModelTask::ImageGeneration], &["*"], false), verified: false }));
        r
    }

    #[test]
    fn gguf_goes_to_llama() {
        let d = registry().route(&desc(ModelFormat::Gguf, vec![ModelTask::TextGeneration], "qwen2"), &HardwareProfile::default());
        assert_eq!(d.recommended, Some(RuntimeId::LlamaCpp));
    }

    #[test]
    fn onnx_embedding_wrong_arch_is_rejected() {
        let d = registry().route(&desc(ModelFormat::Onnx, vec![ModelTask::Embedding], "clip"), &HardwareProfile::default());
        assert_eq!(d.recommended, None);
        assert!(d.explanation.contains("clip"));
    }

    #[test]
    fn diffusers_needs_optional_runtime_never_llm() {
        let d = registry().route(&desc(ModelFormat::Diffusers, vec![ModelTask::ImageGeneration], "StableDiffusionPipeline"), &HardwareProfile::default());
        assert_eq!(d.recommended, None);
        assert_eq!(d.candidates[0].runtime, RuntimeId::PythonTransformers);
        assert_eq!(d.candidates[0].status, CompatibilityStatus::NeedsRuntime);
    }

    #[test]
    fn task_mismatch_even_with_format_match() {
        let d = registry().route(&desc(ModelFormat::Onnx, vec![ModelTask::ObjectDetection], "detr"), &HardwareProfile::default());
        assert_eq!(d.recommended, None);
    }
}
