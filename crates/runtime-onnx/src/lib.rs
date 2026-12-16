//! ONNX Runtime adapter (via `ort`).
//!
//! Implemented task pipelines (single-graph models only):
//! * **Embedding** — encoder + tokenizer.json; pooling from
//!   `1_Pooling/config.json` (mean / cls), L2-normalised when the
//!   sentence-transformers `Normalize` module is present or for
//!   known-normalised families; dimensions taken from the output tensor.
//! * **Reranking** — cross-encoder (`*ForSequenceClassification`,
//!   `num_labels == 1`), score = raw logit (sigmoid exposed separately).
//! * **ImageClassification** — `preprocessor_config.json` resize / rescale
//!   / normalise; softmax over `id2label`.
//!
//! Execution providers: CPU always; DirectML when compiled in and a D3D12
//! device exists. Registration uses `error_on_failure`, so a DirectML request
//! never silently runs on the CPU.

use async_trait::async_trait;
use pocketai_core::hardware::HardwareProfile;
use pocketai_core::model::*;
use pocketai_core::runtime::*;

#[cfg(feature = "native")]
mod pipelines;
#[cfg(feature = "native")]
mod session;

/// Initialize the CPU edition's explicitly packaged ONNX Runtime DLL.
#[cfg(feature = "cpu-dynamic")]
pub fn initialize_dynamic_runtime(path: &std::path::Path) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!(
            "packaged ONNX Runtime DLL is missing: {}",
            path.display()
        ));
    }
    ort::init_from(path.to_string_lossy())
        .commit()
        .map(|_| ())
        .map_err(|e| e.to_string())
}

pub const EMBEDDING_ARCHS: &[&str] = &["bert", "xlm-roberta", "roberta", "mpnet", "distilbert", "nomic_bert", "modernbert"];
pub const CLASSIFIER_ARCHS: &[&str] = &["vit", "deit", "convnext", "convnextv2", "resnet", "mobilenet_v2", "efficientnet", "swin", "beit", "regnet"];
/// (format, task, arch) combinations verified with a real model. Empty until
/// the Windows validation suite records a pass.
pub const VERIFIED: &[(&str, &str)] = &[];

pub struct OnnxAdapter {
    caps: RuntimeCapabilities,
}

impl OnnxAdapter {
    pub fn new(hw: &HardwareProfile) -> Self { Self { caps: probe(hw) } }
}

#[cfg(not(feature = "native"))]
fn probe(_: &HardwareProfile) -> RuntimeCapabilities {
    RuntimeCapabilities::unavailable(RuntimeId::OnnxRuntime, "This build was compiled without ONNX Runtime.")
}

/// Verification ladder for one ONNX execution provider. The provider only
/// counts as usable after `session::prove_execution` ran a graph on it and the
/// profile confirmed the node executed there — registration alone is not
/// enough, and neither is the presence of a DLL.
#[cfg(feature = "native")]
fn provider_status(b: ExecutionBackend, hw: &HardwareProfile) -> BackendStatus {
    use pocketai_core::hardware::dll_requirements::ORT_CUDA;
    let compiled = match b { ExecutionBackend::DirectMl => session::directml_compiled(), ExecutionBackend::Cuda => session::cuda_compiled(), _ => false };
    let mut s = BackendStatus::new(b);
    s.implemented = true;
    s.compiled = compiled;
    if !compiled {
        s.detail = Some(format!("this build was compiled without the ONNX {} provider{}", b.label(), if b == ExecutionBackend::Cuda { " (use the CUDA build, see docs/CUDA_BUILD.md)" } else { "" }));
        return s;
    }
    // Device / native dependency checks.
    let problem = match b {
        ExecutionBackend::DirectMl => (!hw.directml_hardware_present()).then(|| "no DirectX 12 GPU adapter was found".to_string()),
        ExecutionBackend::Cuda => {
            s.missing = hw.cuda.unmet(ORT_CUDA);
            hw.cuda.driver_problem(12).or_else(|| (!s.missing.is_empty()).then(|| format!("ONNX Runtime CUDA needs: {}. Copy them next to the app (docs/CUDA_BUILD.md).", s.missing.join("; "))))
        }
        _ => None,
    };
    if let Some(p) = problem { s.detail = Some(p); return s; }
    match session::provider_built(b) {
        Ok(true) => {}
        Ok(false) => { s.detail = Some(format!("the bundled onnxruntime was not built with the {} provider", b.label())); return s; }
        Err(e) => { s.detail = Some(format!("could not query ONNX Runtime providers: {e}")); return s; }
    }
    s.deps_detected = true;
    match session::prove_execution(b) {
        Ok(evidence) => { s.initialized = true; s.detail = Some(evidence); }
        Err(e) => s.detail = Some(session::ep_error(b, &e)),
    }
    s
}

#[cfg(feature = "native")]
fn probe(hw: &HardwareProfile) -> RuntimeCapabilities {
    let mut backends = vec![ExecutionBackend::Cpu];
    let mut unavailable_backends = vec![];
    let mut cpu = BackendStatus::new(ExecutionBackend::Cpu);
    (cpu.implemented, cpu.compiled, cpu.deps_detected, cpu.initialized) = (true, true, true, true);
    let mut backend_status = vec![cpu];
    for b in [ExecutionBackend::DirectMl, ExecutionBackend::Cuda] {
        let st = provider_status(b, hw);
        if st.usable() { backends.push(b); }
        else { unavailable_backends.push(BackendIssue { backend: b, reason: st.detail.clone().unwrap_or_else(|| "unavailable".into()) }); }
        backend_status.push(st);
    }
    backend_status.push(BackendStatus::not_implemented(ExecutionBackend::Vulkan, "ONNX Runtime has no Vulkan provider in this build"));
    unavailable_backends.push(BackendIssue { backend: ExecutionBackend::Vulkan, reason: "ONNX Runtime has no Vulkan provider in this build".into() });
    let mut archs: Vec<String> = EMBEDDING_ARCHS.iter().chain(CLASSIFIER_ARCHS).map(|s| s.to_string()).collect();
    archs.sort();
    RuntimeCapabilities {
        runtime: RuntimeId::OnnxRuntime,
        runtime_version: session::version(),
        available: true,
        unavailable_reason: None,
        supported_tasks: vec![ModelTask::Embedding, ModelTask::Reranking, ModelTask::ImageClassification],
        supported_formats: vec![ModelFormat::Onnx],
        supported_architectures: archs,
        supported_backends: backends,
        unavailable_backends,
        backend_status,
        supported_quantizations: vec!["fp32".into(), "fp16".into(), "int8".into(), "uint8".into(), "quantized".into()],
        required_native_dependencies: {
            let mut v = vec!["onnxruntime.dll (bundled)".to_string()];
            if session::directml_compiled() { v.push("DirectML.dll + DirectX 12 GPU for DirectML".into()); }
            if session::cuda_compiled() { v.push("onnxruntime_providers_cuda.dll, onnxruntime_providers_shared.dll, cudart64_12, cublas64_12, cublasLt64_12, cufft64_11, cudnn64_9 (+ cuDNN 9 sub-libraries) and an NVIDIA driver for CUDA".into()); }
            v
        },
        supports_streaming: false,
        supports_cancellation: false,
        supports_quantization: true,
        known_limitations: vec![
            "Single-graph models only; encoder/decoder splits (e.g. Whisper, LLM exports) are not supported by this adapter.".into(),
            "Object detection, segmentation, OCR and audio pipelines are defined in the task model but not yet implemented for ONNX.".into(),
        ],
    }
}

#[async_trait]
impl RuntimeAdapter for OnnxAdapter {
    fn id(&self) -> RuntimeId { RuntimeId::OnnxRuntime }
    fn capabilities(&self) -> RuntimeCapabilities { self.caps.clone() }

    fn assess(&self, d: &ModelDescriptor, _hw: &HardwareProfile) -> Assessment {
        let arch = d.architecture.model_type.clone().unwrap_or_default();
        let mut reasons = vec![];
        let tasks: Vec<ModelTask> = d.tasks.iter().copied().filter(|t| match t {
            ModelTask::Embedding | ModelTask::Reranking => EMBEDDING_ARCHS.contains(&arch.as_str()),
            ModelTask::ImageClassification => CLASSIFIER_ARCHS.contains(&arch.as_str()),
            _ => false,
        }).collect();
        if tasks.is_empty() {
            return Assessment { runtime: RuntimeId::OnnxRuntime, status: CompatibilityStatus::Unsupported, tasks, reasons: vec![format!("no ONNX pipeline for {arch} / {:?}", d.tasks)], backends: vec![] };
        }
        let needs_tok = tasks.iter().any(|t| matches!(t, ModelTask::Embedding | ModelTask::Reranking));
        if needs_tok && !d.files.iter().any(|f| f.path.ends_with("tokenizer.json")) {
            return Assessment { runtime: RuntimeId::OnnxRuntime, status: CompatibilityStatus::Unsupported, tasks: vec![], reasons: vec!["tokenizer.json is required for ONNX text models.".into()], backends: vec![] };
        }
        let verified = tasks.iter().all(|t| VERIFIED.contains(&(arch.as_str(), task_key(*t))));
        if !verified { reasons.push(format!("ONNX {arch} has not been verified on this build yet.")); }
        Assessment { runtime: RuntimeId::OnnxRuntime, status: if verified { CompatibilityStatus::Ready } else { CompatibilityStatus::Experimental }, tasks, reasons, backends: self.caps.supported_backends.clone() }
    }

    #[cfg(feature = "native")]
    async fn load(&self, d: &ModelDescriptor, cfg: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> {
        if let Err(reason) = pocketai_core::backend::check_explicit(&self.caps, cfg.backend) {
            if !cfg.allow_cpu_fallback { return Err(RuntimeError::BackendUnavailable { requested: cfg.backend, reason }); }
        }
        let (d, cfg, avail) = (d.clone(), cfg.clone(), self.caps.supported_backends.clone());
        let m = tokio::task::spawn_blocking(move || pipelines::OnnxModel::load(&d, &cfg, &avail)).await.map_err(|e| RuntimeError::Failure(e.to_string()))??;
        Ok(Box::new(m))
    }

    #[cfg(not(feature = "native"))]
    async fn load(&self, _: &ModelDescriptor, _: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> {
        Err(RuntimeError::Unavailable("ONNX Runtime not compiled in".into()))
    }
}

pub fn task_key(t: ModelTask) -> &'static str {
    match t { ModelTask::Embedding => "embedding", ModelTask::Reranking => "reranking", ModelTask::ImageClassification => "image_classification", _ => "other" }
}
