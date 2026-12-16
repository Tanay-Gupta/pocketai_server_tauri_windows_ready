//! The runtime adapter contract.
//!
//! A runtime adapter is a factory for [`LoadedModel`]s. A loaded model exposes
//! *task-specific* interfaces; the API layer asks for the interface it needs
//! (`as_text_generation()`, `as_embedding()`, ...) and gets `None` when the
//! model cannot do it. Nothing is ever forced through a text-generation
//! interface.

use crate::hardware::HardwareProfile;
use crate::model::*;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    #[error("runtime unavailable: {0}")]
    Unavailable(String),
    #[error("model is not compatible with this runtime: {0}")]
    Incompatible(String),
    #[error("{reason}")]
    BackendUnavailable { requested: ExecutionBackend, reason: String },
    #[error("out of memory: {0}")]
    OutOfMemory(String),
    #[error("cancelled")]
    Cancelled,
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("runtime failure: {0}")]
    Failure(String),
}

pub type RtResult<T> = Result<T, RuntimeError>;

/// Load-time settings. Fields a runtime does not understand are ignored by it
/// and reported back in [`LoadReport::ignored_settings`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadConfig {
    pub backend: ExecutionBackend,
    /// When false (default), a failure on `backend` is an error. When true,
    /// the adapter may fall back to CPU **and must say so** in the report.
    pub allow_cpu_fallback: bool,
    pub context_length: Option<u32>,
    /// `None` = auto from the planner.
    pub gpu_layers: Option<u32>,
    pub threads: Option<u32>,
    pub flash_attention: bool,
    pub kv_cache_type: KvCacheType,
    pub use_mmap: bool,
    /// Diffusers / transformers precision request.
    pub precision: Option<String>,
    /// Diffusers CPU offload.
    pub cpu_offload: bool,
    /// Set when `backend` was chosen by Automatic selection: why. Adapters
    /// copy it into [`LoadReport::notes`] so the UI can show it.
    #[serde(default)]
    pub auto_reason: Option<String>,
}

impl Default for LoadConfig {
    fn default() -> Self {
        Self {
            backend: ExecutionBackend::Cpu,
            allow_cpu_fallback: false,
            context_length: None,
            gpu_layers: None,
            threads: None,
            flash_attention: true,
            kv_cache_type: KvCacheType::F16,
            use_mmap: true,
            precision: None,
            cpu_offload: false,
            auto_reason: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheType {
    F16,
    Q8_0,
    Q4_0,
}

impl KvCacheType {
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4_0 => 18.0 / 32.0,
        }
    }
}

/// What actually happened at load time. Shown verbatim in the Engine page.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadReport {
    pub runtime: RuntimeId,
    pub runtime_version: String,
    pub requested_backend: ExecutionBackend,
    pub selected_backend: ExecutionBackend,
    /// Native device / provider name as reported by the runtime.
    pub device_name: String,
    pub fell_back_to_cpu: bool,
    /// Why the requested backend was not used. `Some` exactly when `fell_back_to_cpu`.
    #[serde(default)]
    pub fallback_reason: Option<String>,
    /// Layers the runtime was *asked* to place on the GPU (after clamping to
    /// the model's layer count). `None` = the runtime has no layer concept.
    #[serde(default)]
    pub layers_requested: Option<u32>,
    /// Layers *measured* to be on the GPU. `None` = could not be verified
    /// (no runtime currently exposes a per-layer placement count).
    #[serde(default)]
    pub layers_offloaded: Option<u32>,
    /// `Some(true)`: a measurement (e.g. device-memory growth) showed GPU use.
    /// `Some(false)`: GPU use was requested but the measurement shows none.
    /// `None`: not applicable (CPU) or **could not be verified** by this runtime.
    #[serde(default)]
    pub gpu_offload_verified: Option<bool>,
    pub gpu_layers: Option<u32>,
    pub context_length: Option<u32>,
    pub load_millis: u64,
    pub ignored_settings: Vec<String>,
    pub notes: Vec<String>,
}

// ---------------------------------------------------------------- requests

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    /// Raw encoded image bytes (PNG/JPEG/WebP). Data URLs are decoded by the
    /// API layer; remote URLs are never fetched.
    Image { bytes: Vec<u8> },
    Audio { bytes: Vec<u8>, format: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: Vec<ContentPart>,
}

impl ChatMessage {
    pub fn text(role: ChatRole, t: impl Into<String>) -> Self {
        Self { role, content: vec![ContentPart::Text { text: t.into() }] }
    }
    pub fn plain_text(&self) -> String {
        self.content
            .iter()
            .filter_map(|p| match p {
                ContentPart::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }
    pub fn has_images(&self) -> bool {
        self.content.iter().any(|p| matches!(p, ContentPart::Image { .. }))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    /// JSON schema for structured output, when the runtime supports grammars.
    pub json_schema: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum GenerationEvent {
    Token { text: String },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: u32,
        completion_tokens: u32,
        millis: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingOutput {
    pub vectors: Vec<Vec<f32>>,
    pub dimensions: usize,
    pub normalized: bool,
    pub prompt_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankScore {
    pub index: usize,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionRequest {
    pub audio: Vec<u8>,
    pub format: String,
    pub language: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transcription {
    pub text: String,
    pub language: Option<String>,
    pub duration_seconds: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechRequest {
    pub input: String,
    pub voice: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechAudio {
    pub wav_bytes: Vec<u8>,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance_scale: f32,
    pub seed: Option<u64>,
    pub scheduler: Option<String>,
    pub count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedImage {
    pub png_bytes: Vec<u8>,
    pub seed: u64,
}

// ---------------------------------------------------------------- traits

#[async_trait]
pub trait TextGeneration: Send + Sync {
    fn context_length(&self) -> u32;
    fn input_modalities(&self) -> Vec<Modality>;
    async fn count_prompt_tokens(&self, messages: &[ChatMessage]) -> RtResult<u32>;
    /// Streams [`GenerationEvent`]s into `sink`. Must end with exactly one
    /// `Done` unless an error is returned.
    async fn generate(
        &self,
        req: GenerationRequest,
        sink: mpsc::Sender<GenerationEvent>,
        cancel: CancellationToken,
    ) -> RtResult<()>;
}

#[async_trait]
pub trait Embedding: Send + Sync {
    fn dimensions(&self) -> usize;
    async fn embed(&self, inputs: Vec<String>) -> RtResult<EmbeddingOutput>;
}

#[async_trait]
pub trait Reranker: Send + Sync {
    async fn rerank(&self, query: String, documents: Vec<String>) -> RtResult<Vec<RerankScore>>;
}

#[async_trait]
pub trait SpeechToText: Send + Sync {
    async fn transcribe(&self, req: TranscriptionRequest, cancel: CancellationToken) -> RtResult<Transcription>;
}

#[async_trait]
pub trait TextToSpeech: Send + Sync {
    async fn synthesize(&self, req: SpeechRequest, cancel: CancellationToken) -> RtResult<SpeechAudio>;
}

#[async_trait]
pub trait ImageGeneration: Send + Sync {
    async fn generate_images(
        &self,
        req: ImageGenerationRequest,
        progress: mpsc::Sender<(u32, u32)>,
        cancel: CancellationToken,
    ) -> RtResult<Vec<GeneratedImage>>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassScore {
    pub label: String,
    pub score: f32,
}

#[async_trait]
pub trait ImageClassifier: Send + Sync {
    async fn classify(&self, image: Vec<u8>, top_k: usize) -> RtResult<Vec<ClassScore>>;
}

/// A model resident in some runtime.
#[async_trait]
pub trait LoadedModel: Send + Sync {
    fn model_id(&self) -> &str;
    fn report(&self) -> &LoadReport;
    fn tasks(&self) -> Vec<ModelTask>;
    fn as_text_generation(&self) -> Option<&dyn TextGeneration> { None }
    fn as_embedding(&self) -> Option<&dyn Embedding> { None }
    fn as_reranker(&self) -> Option<&dyn Reranker> { None }
    fn as_speech_to_text(&self) -> Option<&dyn SpeechToText> { None }
    fn as_text_to_speech(&self) -> Option<&dyn TextToSpeech> { None }
    fn as_image_generation(&self) -> Option<&dyn ImageGeneration> { None }
    fn as_image_classifier(&self) -> Option<&dyn ImageClassifier> { None }
    /// Releases native handles / subprocess state. Called exactly once.
    async fn unload(&self) -> RtResult<()>;
}

/// Result of an adapter judging a specific descriptor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Assessment {
    pub runtime: RuntimeId,
    pub status: CompatibilityStatus,
    pub tasks: Vec<ModelTask>,
    pub reasons: Vec<String>,
    pub backends: Vec<ExecutionBackend>,
}

#[async_trait]
pub trait RuntimeAdapter: Send + Sync {
    fn id(&self) -> RuntimeId;
    /// Cheap; may be cached. Must reflect probed reality.
    fn capabilities(&self) -> RuntimeCapabilities;
    /// Pure check, no I/O beyond reading small metadata already in `desc`.
    fn assess(&self, desc: &ModelDescriptor, hw: &HardwareProfile) -> Assessment;
    async fn load(&self, desc: &ModelDescriptor, cfg: &LoadConfig) -> RtResult<Box<dyn LoadedModel>>;
    /// Stop any background process. Idempotent.
    async fn shutdown(&self) {}
}
