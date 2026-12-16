// Fixtures shaped exactly like the Rust serde output.
import type { AnalysisView, HardwareProfile, RuntimeCapabilities } from "../lib/types";

export const hardware: HardwareProfile = {
  cpu_name: "AMD Ryzen 7 7840HS", physical_cores: 8, logical_processors: 16, total_ram_bytes: 32 * 1024 ** 3, available_ram_bytes: 20 * 1024 ** 3,
  gpus: [{ name: "NVIDIA GeForce RTX 4060 Laptop GPU", vendor: "nvidia", dedicated_vram_bytes: 8 * 1024 ** 3, shared_memory_bytes: 16 * 1024 ** 3, available_vram_bytes: 7 * 1024 ** 3, is_integrated: false, driver_version: "560.94" }],
  npu_name: null, models_disk_free_bytes: 400 * 1024 ** 3, vulkan_available: true, vulkan_device_count: 1, cuda_driver_present: true, d3d12_available: true,
  cuda: { driver_loaded: true, init_ok: true, driver_cuda_version: 12060, devices: [{ name: "NVIDIA GeForce RTX 4060 Laptop GPU", compute_major: 8, compute_minor: 9, total_memory_bytes: 8 * 1024 ** 3 }], runtime_dlls_found: ["cudart64_12.dll"], dll_probes: [{ name: "cudart64_12.dll", loaded: true, resolved_path: "C:\\Windows\\System32\\cudart64_12.dll", win32_error: null, reason: null }, { name: "nvrtc64_120_0.dll", loaded: false, resolved_path: null, win32_error: 126, reason: "not found, or one of its own dependencies is missing" }], error: null },
  diagnostics: ["example diagnostic"],
};

const cpuStatus = { backend: "cpu" as const, implemented: true, compiled: true, deps_detected: true, initialized: true, inference_tested: false, architecture_verified: false, missing: [], detail: null };
const cudaStatus = { backend: "cuda" as const, implemented: true, compiled: false, deps_detected: false, initialized: false, inference_tested: false, architecture_verified: false, missing: [], detail: "this build was compiled without CUDA" };
const base = { runtime_version: "x", unavailable_reason: null, supported_architectures: ["*"], unavailable_backends: [], backend_status: [cpuStatus, cudaStatus], supported_quantizations: [], required_native_dependencies: [], supports_streaming: true, supports_cancellation: true, supports_quantization: true, known_limitations: [] };
export const runtimes: RuntimeCapabilities[] = [
  { ...base, runtime: "llama_cpp", available: true, supported_tasks: ["text_generation", "embedding"], supported_formats: [{ kind: "gguf" }], supported_backends: ["cpu", "vulkan"], unavailable_backends: [{ backend: "cuda", reason: "this build was compiled without CUDA" }] },
  { ...base, runtime: "onnx_runtime", available: true, supported_tasks: ["embedding"], supported_formats: [{ kind: "onnx" }], supported_backends: ["cpu", "direct_ml"] },
  { ...base, runtime: "python_transformers", available: false, unavailable_reason: "Optional runtime not installed", supported_tasks: ["image_generation"], supported_formats: [{ kind: "diffusers" }], supported_backends: [] },
];

const arch = { model_type: "qwen2", class_name: null, parameter_count: null, context_length: 32768, block_count: 24, attention_heads: 14, kv_heads: 2, head_dim: 64, hidden_size: 896, embedding_dim: 896, vocab_size: null, torch_dtype: null, quantization: "Q4_K_M", requires_custom_code: false };
export const analysis: AnalysisView = {
  key: "k1",
  analysis: { repo_id: "Qwen/Qwen2.5-0.5B-Instruct-GGUF", publisher: "Qwen", requested_revision: null, commit_sha: "9217f5db79a29953eb74d5343926648285ec7e67", gated: false, private: false,
    formats_present: [{ kind: "gguf" }, { kind: "diffusers" }], notes: ["OpenVINO IR files found. No OpenVINO runtime is bundled in this build, so they are not offered."], custom_code_files: [],
    variants: [] },
  variants: [
    { variant: { key: "gguf:q4", label: "GGUF · Q4_K_M", format: { kind: "gguf" }, quantization: "Q4_K_M", tasks: ["text_generation"], files: [{ path: "q4.gguf", size: 400_000_000, role: "weights", publisher_sha256: "ab", component: null }], download_bytes: 400_000_000, architecture: arch, input_modalities: ["text"], warnings: [], blockers: [], requires_trust: false },
      routing: { recommended: "llama_cpp", explanation: "llama.cpp selected: it supports GGUF qwen2 models on CPU, Vulkan.", candidates: [{ runtime: "llama_cpp", status: "experimental", tasks: ["text_generation"], reasons: ["'qwen2' has not been verified on this build yet."], backends: ["cpu", "vulkan"] }] },
      plan: { fit: "full_gpu", backend: "vulkan", block_count: 24, block_count_known: true, gpu_layers: 24, auto_gpu_layers: 24, context_length: 8192, max_safe_context_length: 32768, weights_bytes: 4e8, kv_cache_bytes: 1e8, vram_bytes: 9e8, ram_bytes: 4e8, vram_capacity_bytes: 8e9, ram_capacity_bytes: 3.2e10, storage_bytes: 4e8, est_tokens_per_second: 120, memory_pressure: "low", warnings: [] } },
    { variant: { key: "diffusers:default", label: "Diffusers · StableDiffusionPipeline", format: { kind: "diffusers" }, quantization: null, tasks: ["image_generation"], files: [], download_bytes: 5e9, architecture: { ...arch, model_type: "StableDiffusionPipeline" }, input_modalities: ["text"], warnings: [], blockers: ["No full-precision SafeTensors weights for component(s): vae."], requires_trust: false },
      routing: { recommended: null, explanation: "Transformers runtime (optional): Optional runtime not installed.", candidates: [{ runtime: "python_transformers", status: "needs_runtime", tasks: [], reasons: ["Optional runtime not installed."], backends: [] }] },
      plan: null },
  ],
};
