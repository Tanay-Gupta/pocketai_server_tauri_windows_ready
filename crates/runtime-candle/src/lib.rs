//! Candle adapter: native-Rust inference for Hugging Face SafeTensors
//! checkpoints of a *specific* set of architectures.
//!
//! Implemented: causal LMs `llama`, `qwen2`, `mistral` (unquantized
//! SafeTensors, F32/BF16/F16), with Hugging Face Jinja chat templates
//! rendered by `minijinja`.
//!
//! Not claimed: any other `model_type`, quantized SafeTensors (GPTQ/AWQ/
//! bitsandbytes), vision, or custom-code models. Those route elsewhere or
//! are reported unsupported. Candle has no Vulkan/DirectML backend; GPU is
//! CUDA-only and only in a CUDA build.

use async_trait::async_trait;
use pocketai_core::hardware::HardwareProfile;
use pocketai_core::model::*;
use pocketai_core::runtime::*;

#[cfg(feature = "native")]
mod llm;

pub const ARCHITECTURES: &[&str] = &["llama", "qwen2", "mistral"];
pub const VERIFIED_ARCHITECTURES: &[&str] = &[];

pub struct CandleAdapter { caps: RuntimeCapabilities }

impl CandleAdapter {
    pub fn new(hw: &HardwareProfile) -> Self { Self { caps: probe(hw) } }
}

#[cfg(not(feature = "native"))]
fn probe(_: &HardwareProfile) -> RuntimeCapabilities { RuntimeCapabilities::unavailable(RuntimeId::Candle, "Candle not compiled into this build.") }

/// Real compute check on CUDA device 0, run once at start-up. Creating the
/// device only proves the driver answers; it does not prove cuBLAS, the
/// precompiled Candle kernels (built for `CUDA_COMPUTE_CAP`) or NVRTC work on
/// *this* GPU. So this runs a cuBLAS matmul, an elementwise kernel and a
/// reduction kernel on the GPU, copies the results back and compares them with
/// the CPU. A GPU the compiled kernels do not support fails here
/// (`CUDA_ERROR_NO_BINARY_FOR_GPU`) instead of at the user's first message.
///
/// This is a compute self-test, **not** model inference: the backend is
/// reported as `initialized`, never as `inference_tested`.
#[cfg(all(feature = "native", feature = "cuda"))]
fn cuda_self_test() -> Result<String, String> {
    use candle_core::{DType, Device, Tensor};
    let run = || -> candle_core::Result<String> {
        let dev = Device::new_cuda(0)?;
        let cpu = Device::Cpu;
        let (n, k, m) = (32usize, 48usize, 16usize);
        let a: Vec<f32> = (0..n * k).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
        let b: Vec<f32> = (0..k * m).map(|i| ((i % 11) as f32 - 5.0) / 9.0).collect();
        let (ga, gb) = (Tensor::from_vec(a.clone(), (n, k), &dev)?, Tensor::from_vec(b.clone(), (k, m), &dev)?);
        let (ca, cb) = (Tensor::from_vec(a, (n, k), &cpu)?, Tensor::from_vec(b, (k, m), &cpu)?);
        // cuBLAS GEMM → elementwise kernel (silu) → reduction kernel (softmax).
        let gpu = candle_nn::ops::softmax_last_dim(&ga.matmul(&gb)?.silu()?)?;
        let host = candle_nn::ops::softmax_last_dim(&ca.matmul(&cb)?.silu()?)?;
        let g = gpu.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?; // device→host copy
        let c = host.flatten_all()?.to_vec1::<f32>()?;
        let worst = g.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        if !worst.is_finite() || worst > 1e-3 {
            return Err(candle_core::Error::Msg(format!("GPU result differs from CPU by {worst} (expected < 1e-3)")));
        }
        Ok(format!("cuBLAS matmul + silu + softmax matched the CPU (max |Δ| {worst:.2e})"))
    };
    match std::panic::catch_unwind(run) {
        Ok(Ok(s)) => Ok(s),
        Ok(Err(e)) => Err(format!("Candle CUDA self-test failed: {e}")),
        Err(_) => Err("Candle CUDA self-test panicked".into()),
    }
}

/// The verification ladder for Candle/CUDA on this machine.
///
/// Mandatory libraries are `dll_requirements::CANDLE_CUDA`: NVRTC and its
/// `nvrtc-builtins` companion, cuRAND, cuBLAS, cuBLASLt. (cudarc
/// `dynamic-linking` links these at build time, so a CUDA build does not start
/// without them; they are still re-checked so the message names the file.)
#[cfg(feature = "native")]
fn cuda_status(hw: &HardwareProfile) -> BackendStatus {
    use pocketai_core::hardware::dll_requirements::CANDLE_CUDA;
    let mut s = BackendStatus::new(ExecutionBackend::Cuda);
    s.implemented = true;
    s.compiled = cfg!(feature = "cuda");
    if !s.compiled {
        s.detail = Some("this build was compiled without CUDA (use the CUDA build, see docs/CUDA_BUILD.md)".into());
        return s;
    }
    if let Some(p) = hw.cuda.driver_problem(12) { s.detail = Some(p); return s; }
    s.missing = hw.cuda.unmet(CANDLE_CUDA);
    if !s.missing.is_empty() {
        s.detail = Some(format!("Candle CUDA needs: {}. Copy them next to the app or install the CUDA 12 toolkit (docs/CUDA_BUILD.md).", s.missing.join("; ")));
        return s;
    }
    s.deps_detected = true;
    #[cfg(feature = "cuda")]
    match cuda_self_test() {
        Ok(note) => { s.initialized = true; s.detail = Some(note); }
        Err(e) => s.detail = Some(e),
    }
    s
}

#[cfg(feature = "native")]
fn probe(hw: &HardwareProfile) -> RuntimeCapabilities {
    let mut backends = vec![ExecutionBackend::Cpu];
    let mut unavailable_backends = vec![];
    let cuda = cuda_status(hw);
    if cuda.usable() { backends.push(ExecutionBackend::Cuda); }
    else { unavailable_backends.push(BackendIssue { backend: ExecutionBackend::Cuda, reason: cuda.detail.clone().unwrap_or_else(|| "CUDA unavailable".into()) }); }
    let mut cpu = BackendStatus::new(ExecutionBackend::Cpu);
    (cpu.implemented, cpu.compiled, cpu.deps_detected, cpu.initialized) = (true, true, true, true);
    let backend_status = vec![
        cpu,
        cuda,
        BackendStatus::not_implemented(ExecutionBackend::Vulkan, "Candle has no Vulkan backend"),
        BackendStatus::not_implemented(ExecutionBackend::DirectMl, "Candle has no DirectML backend"),
    ];
    unavailable_backends.push(BackendIssue { backend: ExecutionBackend::Vulkan, reason: "Candle has no Vulkan backend".into() });
    unavailable_backends.push(BackendIssue { backend: ExecutionBackend::DirectMl, reason: "Candle has no DirectML backend".into() });
    RuntimeCapabilities {
        runtime: RuntimeId::Candle,
        runtime_version: "candle 0.9".into(),
        available: true,
        unavailable_reason: None,
        supported_tasks: vec![ModelTask::TextGeneration],
        supported_formats: vec![ModelFormat::SafeTensors],
        supported_architectures: ARCHITECTURES.iter().map(|s| s.to_string()).collect(),
        supported_backends: backends,
        unavailable_backends,
        backend_status,
        supported_quantizations: vec![],
        required_native_dependencies: if cfg!(feature = "cuda") { vec!["NVIDIA driver + CUDA 12 libraries: nvrtc64_120_0, nvrtc-builtins64_12x, curand64_10, cublas64_12, cublasLt64_12".into()] } else { vec![] },
        supports_streaming: true,
        supports_cancellation: true,
        supports_quantization: false,
        known_limitations: vec![
            "Unquantized SafeTensors only; a 7B model needs ~15 GB (BF16) of RAM/VRAM. Prefer GGUF for large models on CPU.".into(),
            "CPU runs BF16/F16 checkpoints in F32 (2× memory).".into(),
            "No Vulkan / DirectML backend in Candle.".into(),
        ],
    }
}

#[async_trait]
impl RuntimeAdapter for CandleAdapter {
    fn id(&self) -> RuntimeId { RuntimeId::Candle }
    fn capabilities(&self) -> RuntimeCapabilities { self.caps.clone() }
    fn assess(&self, d: &ModelDescriptor, _: &HardwareProfile) -> Assessment {
        let arch = d.architecture.model_type.clone().unwrap_or_default();
        let deny = |r: String| Assessment { runtime: RuntimeId::Candle, status: CompatibilityStatus::Unsupported, tasks: vec![], reasons: vec![r], backends: vec![] };
        if d.architecture.quantization.is_some() { return deny(format!("quantized SafeTensors ({}) is not supported by Candle here", d.architecture.quantization.clone().unwrap_or_default())); }
        if d.architecture.requires_custom_code { return deny("model needs custom Python code".into()); }
        if d.tasks.contains(&ModelTask::VisionLanguage) { return deny("vision models are not implemented in the Candle adapter".into()); }
        if !d.files.iter().any(|f| f.path == "tokenizer.json") { return deny("tokenizer.json is required".into()); }
        let ok = VERIFIED_ARCHITECTURES.contains(&arch.as_str());
        Assessment {
            runtime: RuntimeId::Candle,
            status: if ok { CompatibilityStatus::Ready } else { CompatibilityStatus::Experimental },
            tasks: vec![ModelTask::TextGeneration],
            reasons: if ok { vec![] } else { vec![format!("Candle {arch} has not been verified on this build yet.")] },
            backends: self.caps.supported_backends.clone(),
        }
    }
    #[cfg(feature = "native")]
    async fn load(&self, d: &ModelDescriptor, cfg: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> {
        if let Err(reason) = pocketai_core::backend::check_explicit(&self.caps, cfg.backend) {
            if !cfg.allow_cpu_fallback { return Err(RuntimeError::BackendUnavailable { requested: cfg.backend, reason }); }
        }
        Ok(Box::new(llm::CandleLlm::spawn(d.clone(), cfg.clone(), self.caps.supported_backends.clone()).await?))
    }
    #[cfg(not(feature = "native"))]
    async fn load(&self, _: &ModelDescriptor, _: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> { Err(RuntimeError::Unavailable("Candle not compiled in".into())) }
}
