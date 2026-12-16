//! llama.cpp runtime adapter (via `llama-cpp-2`).
//!
//! Replaces the Flutter `llamadart` engine. Each loaded model lives on a
//! dedicated OS thread that owns the backend, model and context (llama.cpp
//! contexts are not `Send`); async callers talk to it over channels.
//!
//! Behavioural parity with `llamadart_inference_engine.dart`:
//! * backend chosen explicitly; **no silent CPU fallback** — the Flutter
//!   `CUDA → Vulkan → CPU` chain is replaced by: fail unless
//!   `allow_cpu_fallback`, in which case the fallback is recorded in the
//!   `LoadReport` and shown in the UI;
//! * GPU layer count, context size, threads, mmap, KV-cache type, flash
//!   attention (quantized KV forces flash attention on, f16 KV when FA off);
//! * streaming generation with cancellation, embeddings (`embedBatch`).
//!
//! Version-sensitive `llama-cpp-2` calls are confined to `engine.rs`.

use async_trait::async_trait;
use pocketai_core::hardware::HardwareProfile;
use pocketai_core::model::*;
use pocketai_core::runtime::*;

#[cfg(feature = "native")]
mod engine;

pub struct LlamaCppAdapter {
    caps: RuntimeCapabilities,
}

/// Architectures with at least one model verified end-to-end on this
/// adapter (see docs/MODEL_COMPATIBILITY.md). Everything else llama.cpp can
/// load is reported `Experimental`, not `Ready`.
pub const VERIFIED_ARCHITECTURES: &[&str] = &[];

impl LlamaCppAdapter {
    pub fn new(hw: &HardwareProfile) -> Self {
        Self { caps: probe(hw) }
    }
}

#[cfg(not(feature = "native"))]
fn probe(_: &HardwareProfile) -> RuntimeCapabilities {
    RuntimeCapabilities::unavailable(RuntimeId::LlamaCpp, "This build was compiled without the llama.cpp runtime.")
}

/// Why a GPU backend is not usable, from what is known about this machine.
#[cfg(feature = "native")]
fn why_missing(b: ExecutionBackend, hw: &HardwareProfile) -> String {
    match b {
        ExecutionBackend::Cuda if !cfg!(feature = "cuda") => "this build was compiled without CUDA (use the CUDA build, see docs/CUDA_BUILD.md)".into(),
        ExecutionBackend::Vulkan if !cfg!(feature = "vulkan") => "this build was compiled without Vulkan".into(),
        ExecutionBackend::Cuda => hw.cuda.driver_problem(12).unwrap_or_else(|| {
            let missing = hw.cuda.unmet(pocketai_core::hardware::dll_requirements::LLAMACPP_CUDA);
            if missing.is_empty() { "the NVIDIA driver is fine but llama.cpp's CUDA backend (ggml-cuda) did not register a device; see the log for the CUDA error".into() }
            else { format!("CUDA runtime libraries missing: {}. Install the CUDA 12 runtime or copy them next to the app (docs/CUDA_BUILD.md)", missing.join("; ")) }
        }),
        ExecutionBackend::Vulkan => hw.diagnostics.iter().find_map(|d| d.strip_prefix("Vulkan: ").map(String::from)).unwrap_or_else(|| "llama.cpp's Vulkan backend did not register a device".into()),
        _ => "not supported".into(),
    }
}

#[cfg(feature = "native")]
fn probe(hw: &HardwareProfile) -> RuntimeCapabilities {
    // Only report backends that are compiled in AND enumerate a device
    // *through ggml itself* — the same code path inference uses.
    let devices = engine::devices();
    let mut backends = vec![ExecutionBackend::Cpu];
    let mut unavailable_backends = vec![];
    let mut cpu = BackendStatus::new(ExecutionBackend::Cpu);
    (cpu.implemented, cpu.compiled, cpu.deps_detected, cpu.initialized) = (true, true, true, true);
    let mut backend_status = vec![cpu];
    for b in [ExecutionBackend::Cuda, ExecutionBackend::Vulkan] {
        let mut st = BackendStatus::new(b);
        st.implemented = true;
        st.compiled = match b { ExecutionBackend::Cuda => cfg!(feature = "cuda"), _ => cfg!(feature = "vulkan") };
        if devices.iter().any(|d| d.backend == b) {
            // ggml enumerates a device only after its backend library loaded and
            // initialised, so this is genuine initialisation — but no model has
            // generated a token yet, hence `inference_tested` stays false.
            st.deps_detected = true;
            st.initialized = true;
            st.detail = devices.iter().find(|d| d.backend == b).map(|d| format!("ggml registered device: {}", d.name));
            backends.push(b);
        } else {
            let why = why_missing(b, hw);
            if b == ExecutionBackend::Cuda && st.compiled { st.missing = hw.cuda.unmet(pocketai_core::hardware::dll_requirements::LLAMACPP_CUDA); }
            st.detail = Some(why.clone());
            unavailable_backends.push(BackendIssue { backend: b, reason: why });
        }
        backend_status.push(st);
    }
    backends.sort();
    RuntimeCapabilities {
        runtime: RuntimeId::LlamaCpp,
        runtime_version: engine::version(),
        available: true,
        unavailable_reason: None,
        supported_tasks: vec![ModelTask::TextGeneration, ModelTask::Embedding, ModelTask::Reranking],
        supported_formats: vec![ModelFormat::Gguf],
        // llama.cpp validates architecture at load; GGUF arch strings are
        // matched there. "*" here means "any GGUF architecture llama.cpp
        // recognises"; unknown ones fail with a clear load error.
        supported_architectures: vec!["*".into()],
        supported_backends: backends,
        unavailable_backends,
        supported_quantizations: ["F32", "F16", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0", "Q3_K_M", "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_M", "IQ2_M", "MXFP4"].map(String::from).to_vec(),
        required_native_dependencies: {
            let mut v = vec![];
            if cfg!(feature = "vulkan") { v.push("Vulkan 1.2 driver (vulkan-1.dll) for Vulkan".to_string()); }
            if cfg!(feature = "cuda") { v.push("NVIDIA driver + CUDA 12 runtime DLLs (cudart64_12, cublas64_12, cublasLt64_12), linked at load time, for CUDA".to_string()); }
            v
        },
        backend_status,
        supports_streaming: true,
        supports_cancellation: true,
        supports_quantization: true,
        known_limitations: vec![
            "Image input (mmproj / mtmd) is not wired in this build; vision GGUFs load as text-only and are labelled so.".into(),
            "Chat templates use llama.cpp's built-in template matcher; uncommon Jinja templates fall back to ChatML with a warning.".into(),
            if cfg!(feature = "cuda") { "CUDA build: GPU offload is checked by measuring device memory after load; CUDA inference is not yet verified on real hardware.".into() } else { "CUDA is not compiled into this build.".into() },
        ],
    }
}

#[async_trait]
impl RuntimeAdapter for LlamaCppAdapter {
    fn id(&self) -> RuntimeId { RuntimeId::LlamaCpp }
    fn capabilities(&self) -> RuntimeCapabilities { self.caps.clone() }

    fn assess(&self, d: &ModelDescriptor, _hw: &HardwareProfile) -> Assessment {
        let mut reasons = vec![];
        let mut tasks: Vec<ModelTask> = d.tasks.iter().copied().filter(|t| matches!(t, ModelTask::TextGeneration | ModelTask::Embedding | ModelTask::Reranking)).collect();
        if d.tasks.contains(&ModelTask::VisionLanguage) {
            reasons.push("Image input is not available with llama.cpp in this build; the model will run text-only.".into());
        }
        if d.primary_weight_files().next().is_none() {
            return Assessment { runtime: RuntimeId::LlamaCpp, status: CompatibilityStatus::Unsupported, tasks: vec![], reasons: vec!["No GGUF weights in this model.".into()], backends: vec![] };
        }
        tasks.dedup();
        let arch = d.architecture.model_type.clone().unwrap_or_default();
        let status = if VERIFIED_ARCHITECTURES.contains(&arch.as_str()) { CompatibilityStatus::Ready } else {
            reasons.push(format!("'{arch}' has not been verified on this build yet."));
            CompatibilityStatus::Experimental
        };
        Assessment { runtime: RuntimeId::LlamaCpp, status, tasks, reasons, backends: self.caps.supported_backends.clone() }
    }

    #[cfg(feature = "native")]
    async fn load(&self, d: &ModelDescriptor, cfg: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> {
        if let Err(reason) = pocketai_core::backend::check_explicit(&self.caps, cfg.backend) {
            if !cfg.allow_cpu_fallback { return Err(RuntimeError::BackendUnavailable { requested: cfg.backend, reason }); }
        }
        let model = engine::LlamaModelHandle::spawn(d.clone(), cfg.clone(), self.caps.supported_backends.clone()).await?;
        Ok(Box::new(model))
    }

    #[cfg(not(feature = "native"))]
    async fn load(&self, _d: &ModelDescriptor, _cfg: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> {
        Err(RuntimeError::Unavailable(self.caps.unavailable_reason.clone().unwrap_or_default()))
    }
}
