// Mirrors of the Rust serde types (crates/pocketai-core). Keep in sync.

export type ModelTask =
  | "text_generation" | "vision_language" | "embedding" | "reranking" | "speech_to_text" | "text_to_speech"
  | "audio_understanding" | "image_generation" | "image_classification" | "object_detection" | "segmentation" | "ocr" | "pose_estimation";

export type ModelFormat =
  | { kind: "gguf" } | { kind: "safe_tensors" } | { kind: "onnx" } | { kind: "py_torch" } | { kind: "diffusers" }
  | { kind: "open_vino" } | { kind: "tensor_rt" } | { kind: "other"; name: string };

export type RuntimeId = "llama_cpp" | "candle" | "mistral_rs" | "onnx_runtime" | "python_transformers";
export type Backend = "cpu" | "vulkan" | "cuda" | "direct_ml" | "windows_ml" | "open_vino" | "npu";
export type Modality = "text" | "image" | "audio" | "video";
export type CompatibilityStatus = "ready" | "experimental" | "needs_runtime" | "needs_trust" | "unsupported";
export type IntegrityStatus = "publisher_verified" | "locally_hashed" | "unverified" | "corrupt";
export type KvCacheType = "f16" | "q8_0" | "q4_0";
export type FileRole =
  | "weights" | "weights_shard" | "weights_index" | "config" | "generation_config" | "tokenizer" | "tokenizer_config" | "processor"
  | "chat_template" | "projector" | "pipeline_index" | "scheduler_config" | "external_tensor_data" | "custom_code" | "readme" | "other";

export interface BackendIssue { backend: Backend; reason: string }

/**
 * Per-backend verification ladder (mirrors Rust `BackendStatus`).
 * Each flag is strictly independent; none implies the next.
 *   implemented       – the adapter has a code path for this backend.
 *   compiled          – this build was compiled with the backend feature.
 *   deps_detected     – required native libraries / devices were found and loaded.
 *   initialized       – a real compute self-test ran and passed.
 *   inference_tested  – a model completed generation on it (never from a probe).
 *   architecture_verified – on the maintainers' verified list (empty until tested).
 */
export interface BackendStatus {
  backend: Backend | null;
  implemented: boolean;
  compiled: boolean;
  deps_detected: boolean;
  initialized: boolean;
  inference_tested: boolean;
  architecture_verified: boolean;
  /** Exact missing DLL names or failure reasons. */
  missing: string[];
  /** One-line summary of the weakest unmet step, if any. */
  detail: string | null;
}

export interface RuntimeCapabilities {
  runtime: RuntimeId;
  runtime_version: string;
  available: boolean;
  unavailable_reason: string | null;
  supported_tasks: ModelTask[];
  supported_formats: ModelFormat[];
  supported_architectures: string[];
  supported_backends: Backend[];
  unavailable_backends: BackendIssue[];
  /** Per-backend verification ladder. */
  backend_status: BackendStatus[];
  supported_quantizations: string[];
  required_native_dependencies: string[];
  supports_streaming: boolean;
  supports_cancellation: boolean;
  supports_quantization: boolean;
  known_limitations: string[];
}

export interface ArchitectureInfo {
  model_type: string | null; class_name: string | null; parameter_count: number | null; context_length: number | null;
  block_count: number | null; attention_heads: number | null; kv_heads: number | null; head_dim: number | null;
  hidden_size: number | null; embedding_dim: number | null; vocab_size: number | null; torch_dtype: string | null;
  quantization: string | null; requires_custom_code: boolean;
}

export interface ModelFile { path: string; size: number | null; role: FileRole; publisher_sha256: string | null; component: string | null }

export interface ModelDescriptor {
  id: string; display_name: string; publisher: string | null; repository: string | null; revision: string | null;
  tasks: ModelTask[]; format: ModelFormat; architecture: ArchitectureInfo; files: ModelFile[]; total_size: number;
  install_dir: string; external: boolean; preferred_runtime: RuntimeId | null; integrity: IntegrityStatus;
  compatibility: CompatibilityStatus; input_modalities: Modality[]; trusted_custom_code_hash: string | null; installed_at: string;
}

export interface Assessment { runtime: RuntimeId; status: CompatibilityStatus; tasks: ModelTask[]; reasons: string[]; backends: Backend[] }
export interface RoutingDecision { recommended: RuntimeId | null; candidates: Assessment[]; explanation: string }

export type Fit = "full_gpu" | "hybrid" | "cpu_ram" | "exceeds_memory";
export interface ResourcePlan {
  fit: Fit; backend: Backend; block_count: number; block_count_known: boolean; gpu_layers: number; auto_gpu_layers: number;
  context_length: number; max_safe_context_length: number; weights_bytes: number; kv_cache_bytes: number; vram_bytes: number;
  ram_bytes: number; vram_capacity_bytes: number; ram_capacity_bytes: number; storage_bytes: number;
  est_tokens_per_second: number | null; memory_pressure: "low" | "medium" | "high"; warnings: string[];
}

export interface ModelView { descriptor: ModelDescriptor; routing: RoutingDecision; plan: ResourcePlan | null; loaded: boolean }

export interface InstallVariant {
  key: string; label: string; format: ModelFormat; quantization: string | null; tasks: ModelTask[]; files: ModelFile[];
  download_bytes: number; architecture: ArchitectureInfo; input_modalities: Modality[]; warnings: string[]; blockers: string[]; requires_trust: boolean;
}
export interface RepoAnalysis {
  repo_id: string; publisher: string | null; requested_revision: string | null; commit_sha: string | null; gated: boolean; private: boolean;
  formats_present: ModelFormat[]; variants: InstallVariant[]; notes: string[]; custom_code_files: string[];
}
export interface VariantView { variant: InstallVariant; routing: RoutingDecision; plan: ResourcePlan | null }
export interface AnalysisView { key: string; analysis: RepoAnalysis; variants: VariantView[] }

export type JobState = "queued" | "running" | "paused" | "verifying" | "completed" | "failed" | "cancelled";
export interface JobSnapshot {
  job_id: string; model_id: string; display_name: string; state: JobState; downloaded_bytes: number; total_bytes: number;
  current_file: string | null; files_done: number; files_total: number; bytes_per_second: number; eta_seconds: number | null; error: string | null;
}

export interface GpuInfo { name: string; vendor: string; dedicated_vram_bytes: number; shared_memory_bytes: number; available_vram_bytes: number | null; is_integrated: boolean; driver_version: string | null }
export interface CudaDevice { name: string; compute_major: number; compute_minor: number; total_memory_bytes: number }

/**
 * Outcome of one secure `LoadLibraryExW` attempt (mirrors Rust `DllProbe`).
 * A DLL file existing on disk or PATH is NOT a probe result — only an actual load counts.
 */
export interface DllProbe {
  name: string;
  loaded: boolean;
  /** Where the loader resolved it from (only when loaded). */
  resolved_path: string | null;
  /** Win32 GetLastError code when load failed. 126 = not found or missing dep. */
  win32_error: number | null;
  reason: string | null;
}

export interface CudaInfo {
  driver_loaded: boolean;
  init_ok: boolean;
  driver_cuda_version: number | null;
  devices: CudaDevice[];
  runtime_dlls_found: string[];
  /** Every DLL attempted with the loader's result. Only present in CUDA builds. */
  dll_probes: DllProbe[];
  /** cuDNN 9 state explained from the real load result. */
  cudnn?: { usable: boolean; message: string };
  /** Invalid CUDA_PATH/CUDNN_PATH values and AddDllDirectory failures. */
  dll_search_notes?: string[];
  error: string | null;
}
export interface HardwareProfile {
  cpu_name: string; physical_cores: number; logical_processors: number; total_ram_bytes: number; available_ram_bytes: number;
  gpus: GpuInfo[]; npu_name: string | null; models_disk_free_bytes: number; vulkan_available: boolean; vulkan_device_count: number; cuda_driver_present: boolean; cuda: CudaInfo; d3d12_available: boolean; diagnostics: string[];
}

export interface LoadReport {
  runtime: RuntimeId; runtime_version: string; requested_backend: Backend; selected_backend: Backend; device_name: string;
  fell_back_to_cpu: boolean; fallback_reason: string | null;
  /** Layers the runtime was asked to offload (null = runtime has no layer concept). */
  layers_requested: number | null;
  /** Layers measured on the GPU (null = could not be verified). */
  layers_offloaded: number | null;
  /** true = measurement showed GPU use; false = requested but none measured; null = n/a or could not be verified. */
  gpu_offload_verified: boolean | null;
  gpu_layers: number | null; context_length: number | null; load_millis: number; ignored_settings: string[]; notes: string[];
}
export interface HostedInfo { id: string; runtime: RuntimeId; tasks: ModelTask[]; report: LoadReport; requests: number; tokens_out: number; context_length: number | null }

export interface EngineSettings {
  backend: Backend; auto_backend: boolean; allow_cpu_fallback: boolean; context_length: number; gpu_layer_overrides: Record<string, number>; threads: number | null;
  flash_attention: boolean; kv_cache_type: KvCacheType; use_mmap: boolean; precision: string | null; cpu_offload: boolean; runtime_overrides: Record<string, RuntimeId>;
}
export interface ServerSettings { port: number; lanEnabled: boolean; corsEnabled: boolean; requireAccessKey: boolean; startOnLaunch: boolean }
export interface ShellSettings { darkMode: boolean; minimizeToTray: boolean; launchAtStartup: boolean; modelsFolder: string | null; lastActiveArtifactId: string | null; restoreOnLaunch: boolean }

export interface Conversation { id: string; title: string; updatedAt: number; model: string | null; messageCount: number }
export interface ChatMessageRow { id: string; role: "user" | "assistant" | "system"; content: string; status: string; createdAt: number; model: string | null; tokenCount: number | null; images: string[] }
export type ChatEvent =
  | { type: "started"; messageId: string; model: string }
  | { type: "token"; text: string }
  | { type: "done"; finishReason: string; promptTokens: number; completionTokens: number; millis: number; tokensPerSecond: number }
  | { type: "error"; message: string };

export interface RequestLog { at: string; method: string; path: string; status: number; model: string | null; millis: number }
