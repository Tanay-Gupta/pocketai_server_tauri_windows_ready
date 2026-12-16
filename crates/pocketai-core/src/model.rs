//! Task-, format- and runtime-neutral model vocabulary.
//!
//! Nothing in this module claims a model *runs*; it only describes what a
//! model *is*. Whether it runs is decided by [`crate::router`] against the
//! capabilities each runtime adapter actually reports.

use serde::{Deserialize, Serialize};
use std::fmt;

/// What a model does. A model can expose several (e.g. a VLM is also a
/// text generator).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ModelTask {
    TextGeneration,
    VisionLanguage,
    Embedding,
    Reranking,
    SpeechToText,
    TextToSpeech,
    AudioUnderstanding,
    ImageGeneration,
    ImageClassification,
    ObjectDetection,
    Segmentation,
    Ocr,
    PoseEstimation,
}

impl ModelTask {
    pub const ALL: [ModelTask; 13] = [
        Self::TextGeneration,
        Self::VisionLanguage,
        Self::Embedding,
        Self::Reranking,
        Self::SpeechToText,
        Self::TextToSpeech,
        Self::AudioUnderstanding,
        Self::ImageGeneration,
        Self::ImageClassification,
        Self::ObjectDetection,
        Self::Segmentation,
        Self::Ocr,
        Self::PoseEstimation,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::TextGeneration => "Text generation",
            Self::VisionLanguage => "Vision + language",
            Self::Embedding => "Embeddings",
            Self::Reranking => "Reranking",
            Self::SpeechToText => "Speech to text",
            Self::TextToSpeech => "Text to speech",
            Self::AudioUnderstanding => "Audio understanding",
            Self::ImageGeneration => "Image generation",
            Self::ImageClassification => "Image classification",
            Self::ObjectDetection => "Object detection",
            Self::Segmentation => "Segmentation",
            Self::Ocr => "OCR",
            Self::PoseEstimation => "Pose estimation",
        }
    }
}

/// On-disk weight / package format.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case", tag = "kind", content = "name")]
pub enum ModelFormat {
    Gguf,
    SafeTensors,
    Onnx,
    /// Pickle-based `.bin` / `.pt` / `.pth`. Untrusted by default.
    PyTorch,
    /// A Hugging Face Diffusers pipeline (`model_index.json` + components).
    Diffusers,
    OpenVino,
    TensorRt,
    Other(String),
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf => f.write_str("GGUF"),
            Self::SafeTensors => f.write_str("SafeTensors"),
            Self::Onnx => f.write_str("ONNX"),
            Self::PyTorch => f.write_str("PyTorch (pickle)"),
            Self::Diffusers => f.write_str("Diffusers"),
            Self::OpenVino => f.write_str("OpenVINO IR"),
            Self::TensorRt => f.write_str("TensorRT engine"),
            Self::Other(s) => write!(f, "{s}"),
        }
    }
}

/// Stable identifier for a runtime adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeId {
    LlamaCpp,
    Candle,
    MistralRs,
    OnnxRuntime,
    PythonTransformers,
}

impl RuntimeId {
    pub fn label(self) -> &'static str {
        match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Candle => "Candle",
            Self::MistralRs => "mistral.rs",
            Self::OnnxRuntime => "ONNX Runtime",
            Self::PythonTransformers => "Transformers runtime (optional)",
        }
    }
}

/// A concrete compute path. Adapters report which ones are *compiled in and
/// present on this machine*, never which ones merely exist upstream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionBackend {
    Cpu,
    Vulkan,
    Cuda,
    DirectMl,
    WindowsMl,
    OpenVino,
    Npu,
}

impl ExecutionBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Vulkan => "Vulkan",
            Self::Cuda => "CUDA",
            Self::DirectMl => "DirectML",
            Self::WindowsMl => "Windows ML",
            Self::OpenVino => "OpenVINO",
            Self::Npu => "NPU",
        }
    }
}

/// Input modalities a loaded model accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

/// A backend that is *not* usable for a runtime, and exactly why. Shown next
/// to the disabled option in Engine and in load errors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendIssue {
    pub backend: ExecutionBackend,
    pub reason: String,
}

/// How far a (runtime, backend) pair has actually been proven, from weakest to
/// strongest. Each flag implies nothing about the next one; the UI shows them
/// separately so "the DLLs are present" is never mistaken for "it works".
///
/// 1. `implemented`  – the adapter has a code path for this backend.
/// 2. `compiled`     – this build was compiled with it (feature flag on).
/// 3. `deps_detected`– required native libraries / devices were found *and loaded*.
/// 4. `initialized`  – the backend was created and a real compute self-test ran
///    on it at start-up (not just device creation).
/// 5. `inference_tested` – a model has completed generation on it in this
///    installation (set only from a real inference, never from a probe).
/// 6. `architecture_verified` – the (architecture, GPU generation) combination
///    is on the maintainers' verified list. Empty until tested on hardware.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BackendStatus {
    pub backend: Option<ExecutionBackend>,
    pub implemented: bool,
    pub compiled: bool,
    pub deps_detected: bool,
    pub initialized: bool,
    pub inference_tested: bool,
    pub architecture_verified: bool,
    /// Exact missing dependencies / failures (file names, reasons).
    pub missing: Vec<String>,
    /// One-line summary of the weakest unmet step, if any.
    pub detail: Option<String>,
}

impl BackendStatus {
    pub fn new(backend: ExecutionBackend) -> Self {
        Self { backend: Some(backend), ..Default::default() }
    }
    /// True only when the backend may be offered to the user: it is compiled,
    /// its dependencies loaded and the start-up self-test passed.
    pub fn usable(&self) -> bool {
        self.compiled && self.deps_detected && self.initialized
    }
    /// A status for a backend that does not exist in this runtime at all.
    pub fn not_implemented(backend: ExecutionBackend, why: impl Into<String>) -> Self {
        Self { backend: Some(backend), detail: Some(why.into()), ..Default::default() }
    }
}

/// What a runtime declares about itself, combined with what it probed at
/// start-up. Every list is a positive statement: an empty list means "none".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeCapabilities {
    pub runtime: RuntimeId,
    pub runtime_version: String,
    /// False when the adapter is compiled out or its native library / managed
    /// environment is not installed.
    pub available: bool,
    pub unavailable_reason: Option<String>,
    pub supported_tasks: Vec<ModelTask>,
    pub supported_formats: Vec<ModelFormat>,
    /// Architecture identifiers as they appear in GGUF `general.architecture`
    /// or HF `config.json` `model_type`. Lower-case.
    pub supported_architectures: Vec<String>,
    /// Backends compiled into this build *and* usable on this machine.
    pub supported_backends: Vec<ExecutionBackend>,
    /// Backends this build knows about but cannot use right now, with the
    /// concrete reason (missing DLL, no device, not compiled in, ...).
    #[serde(default)]
    pub unavailable_backends: Vec<BackendIssue>,
    /// Per-backend verification ladder (implemented → … → architecture
    /// verified). `supported_backends` is exactly the entries that are `usable()`.
    #[serde(default)]
    pub backend_status: Vec<BackendStatus>,
    /// Quantization schemes the runtime can load.
    pub supported_quantizations: Vec<String>,
    pub required_native_dependencies: Vec<String>,
    pub supports_streaming: bool,
    pub supports_cancellation: bool,
    pub supports_quantization: bool,
    pub known_limitations: Vec<String>,
}

impl RuntimeCapabilities {
    /// Reason `backend` cannot be used, if this runtime recorded one.
    pub fn backend_issue(&self, backend: ExecutionBackend) -> Option<&str> {
        self.unavailable_backends.iter().find(|i| i.backend == backend).map(|i| i.reason.as_str())
    }

    pub fn unavailable(runtime: RuntimeId, reason: impl Into<String>) -> Self {
        Self {
            runtime,
            runtime_version: String::new(),
            available: false,
            unavailable_reason: Some(reason.into()),
            supported_tasks: vec![],
            supported_formats: vec![],
            supported_architectures: vec![],
            supported_backends: vec![],
            unavailable_backends: vec![],
            backend_status: vec![],
            supported_quantizations: vec![],
            required_native_dependencies: vec![],
            supports_streaming: false,
            supports_cancellation: false,
            supports_quantization: false,
            known_limitations: vec![],
        }
    }

    pub fn handles_architecture(&self, arch: &str) -> bool {
        let a = arch.to_ascii_lowercase();
        self.supported_architectures.iter().any(|s| s == "*" || *s == a)
    }
}

/// Role of a file inside a model snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileRole {
    Weights,
    WeightsShard,
    WeightsIndex,
    Config,
    GenerationConfig,
    Tokenizer,
    TokenizerConfig,
    Processor,
    ChatTemplate,
    /// Multimodal projector (GGUF `mmproj-*`).
    Projector,
    PipelineIndex,
    SchedulerConfig,
    ExternalTensorData,
    CustomCode,
    Readme,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelFile {
    /// Path relative to the snapshot root, always with `/` separators.
    pub path: String,
    pub size: Option<u64>,
    pub role: FileRole,
    /// Publisher-side SHA-256 (from the Hub LFS pointer), if known.
    /// Never filled from a local computation.
    pub publisher_sha256: Option<String>,
    /// Diffusers component directory, if any (`unet`, `vae`, ...).
    pub component: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntegrityStatus {
    /// Size and SHA-256 match a publisher-provided checksum.
    PublisherVerified,
    /// Size matches; SHA-256 was computed locally but no publisher hash
    /// existed to compare against. NOT a verification.
    LocallyHashed,
    Unverified,
    Corrupt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatibilityStatus {
    /// A runtime that is installed and verified for this format+task+arch
    /// can load it.
    Ready,
    /// A runtime claims support but no reference model for this combination
    /// has been verified yet.
    Experimental,
    /// Supported by an optional runtime that is not installed.
    NeedsRuntime,
    /// Needs a user decision (custom code, pickle weights).
    NeedsTrust,
    Unsupported,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ArchitectureInfo {
    /// `general.architecture` (GGUF) or `model_type` (config.json).
    pub model_type: Option<String>,
    /// `architectures[0]` from config.json (e.g. `Qwen2ForCausalLM`).
    pub class_name: Option<String>,
    pub parameter_count: Option<u64>,
    pub context_length: Option<u64>,
    pub block_count: Option<u32>,
    pub attention_heads: Option<u32>,
    pub kv_heads: Option<u32>,
    pub head_dim: Option<u32>,
    pub hidden_size: Option<u32>,
    pub embedding_dim: Option<u32>,
    pub vocab_size: Option<u32>,
    pub torch_dtype: Option<String>,
    pub quantization: Option<String>,
    pub requires_custom_code: bool,
}

/// The persistent, runtime-agnostic description of one installed model
/// configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub id: String,
    pub display_name: String,
    pub publisher: Option<String>,
    pub repository: Option<String>,
    /// Immutable commit SHA when known.
    pub revision: Option<String>,
    pub tasks: Vec<ModelTask>,
    pub format: ModelFormat,
    pub architecture: ArchitectureInfo,
    pub files: Vec<ModelFile>,
    pub total_size: u64,
    pub install_dir: String,
    /// True when the files live outside our managed store (e.g. reused
    /// Flutter-era downloads). External files are never deleted by us.
    pub external: bool,
    pub preferred_runtime: Option<RuntimeId>,
    pub integrity: IntegrityStatus,
    pub compatibility: CompatibilityStatus,
    pub input_modalities: Vec<Modality>,
    pub trusted_custom_code_hash: Option<String>,
    pub installed_at: chrono::DateTime<chrono::Utc>,
}

impl ModelDescriptor {
    pub fn primary_weight_files(&self) -> impl Iterator<Item = &ModelFile> {
        self.files
            .iter()
            .filter(|f| matches!(f.role, FileRole::Weights | FileRole::WeightsShard))
    }
    pub fn projector(&self) -> Option<&ModelFile> {
        self.files.iter().find(|f| f.role == FileRole::Projector)
    }
}
