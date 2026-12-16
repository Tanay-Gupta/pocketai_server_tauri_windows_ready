//! Hardware-aware resource planning.
//!
//! `plan_llama` is a faithful port of `hybrid_offload_planner.dart` (same
//! constants, same layer-split memory model) generalised to take metadata
//! from GGUF headers or config.json instead of the bundled catalogue.
//! `plan_generic` covers non-layer-split runtimes (ONNX, Candle, Transformers,
//! Diffusers) where the whole model lives on one device.

use crate::hardware::{GpuInfo, GpuVendor, HardwareProfile};
use crate::model::{ArchitectureInfo, ExecutionBackend, ModelFormat, ModelTask};
use crate::runtime::KvCacheType;
use serde::{Deserialize, Serialize};

const MIB: u64 = 1024 * 1024;
pub const VRAM_RESERVE: u64 = 512 * MIB;
pub const GPU_COMPUTE_BASE: u64 = 256 * MIB;
pub const CPU_COMPUTE: u64 = 256 * MIB;
pub const RUNTIME_OVERHEAD: u64 = 128 * MIB;
pub const NON_LAYER_SHARE: f64 = 0.04;
pub const MICRO_BATCH: u64 = 512;
pub const DESKTOP_CONTEXT_OPTIONS: [u32; 6] = [4096, 8192, 16384, 32768, 65536, 131072];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    FullGpu,
    Hybrid,
    CpuRam,
    ExceedsMemory,
}

impl Fit {
    pub fn can_run(self) -> bool { self != Fit::ExceedsMemory }
    pub fn label(self) -> &'static str {
        match self {
            Fit::FullGpu => "Full GPU",
            Fit::Hybrid => "Hybrid GPU + CPU",
            Fit::CpuRam => "CPU RAM Offload",
            Fit::ExceedsMemory => "Exceeds PC Memory",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRequest {
    pub backend: ExecutionBackend,
    pub context_length: u32,
    pub kv_cache: KvCacheType,
    pub flash_attention: bool,
    pub gpu_layers: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourcePlan {
    pub fit: Fit,
    pub backend: ExecutionBackend,
    pub block_count: u32,
    pub block_count_known: bool,
    pub gpu_layers: u32,
    pub auto_gpu_layers: u32,
    pub context_length: u32,
    pub max_safe_context_length: u32,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub vram_capacity_bytes: u64,
    pub ram_capacity_bytes: u64,
    pub storage_bytes: u64,
    pub est_tokens_per_second: Option<f64>,
    /// `low` < 60 %, `medium` < 85 %, `high` otherwise, of the binding budget.
    pub memory_pressure: String,
    pub warnings: Vec<String>,
}

struct GpuPool { usable: bool, total: u64, free: u64, borrowed_ram: u64, bandwidth: f64 }

fn gpu_pool(hw: &HardwareProfile, backend: ExecutionBackend) -> GpuPool {
    let none = GpuPool { usable: false, total: 0, free: 0, borrowed_ram: 0, bandwidth: 0.0 };
    if backend == ExecutionBackend::Cpu { return none; }
    let eligible: Vec<&GpuInfo> = hw.discrete_gpus().filter(|g| backend != ExecutionBackend::Cuda || g.vendor == GpuVendor::Nvidia).collect();
    if !eligible.is_empty() {
        // llama.cpp splits layers across devices of one backend; the planner
        // treats them as one pool exactly like the Flutter planner did.
        return GpuPool {
            usable: true,
            total: eligible.iter().map(|g| g.dedicated_vram_bytes).sum(),
            free: eligible.iter().map(|g| g.usable_free_vram()).sum(),
            borrowed_ram: 0,
            bandwidth: discrete_bandwidth(eligible[0]),
        };
    }
    if backend != ExecutionBackend::Cuda {
        if let Some(ig) = hw.gpus.iter().find(|g| g.is_integrated) {
            let shared = ig.shared_memory_bytes.min(hw.available_ram_bytes / 2);
            return GpuPool { usable: shared > VRAM_RESERVE * 2, total: ig.shared_memory_bytes, free: shared, borrowed_ram: shared, bandwidth: 70e9 };
        }
    }
    none
}

fn discrete_bandwidth(g: &GpuInfo) -> f64 {
    let gb = g.dedicated_vram_bytes as f64 / (1u64 << 30) as f64;
    if gb >= 20.0 { 900e9 } else if gb >= 14.0 { 600e9 } else if gb >= 10.0 { 450e9 } else if gb >= 7.0 { 280e9 } else { 180e9 }
}

fn pressure(used: u64, budget: u64) -> String {
    if budget == 0 { return "high".into(); }
    let r = used as f64 / budget as f64;
    (if r < 0.6 { "low" } else if r < 0.85 { "medium" } else { "high" }).into()
}

/// Layer-split plan for llama.cpp (GGUF).
pub fn plan_llama(arch: &ArchitectureInfo, weights: u64, hw: &HardwareProfile, req: &PlanRequest) -> ResourcePlan {
    let max_ctx = arch.context_length.filter(|c| *c > 0).unwrap_or(8192).min(u32::MAX as u64) as u32;
    let ctx = req.context_length.min(max_ctx);
    let main = eval_llama(arch, weights, hw, req, ctx);
    let mut safe = DESKTOP_CONTEXT_OPTIONS[0];
    for opt in DESKTOP_CONTEXT_OPTIONS {
        if opt > max_ctx { break; }
        let p = eval_llama(arch, weights, hw, &PlanRequest { gpu_layers: None, ..req.clone() }, opt);
        if p.fit.can_run() { safe = opt; }
    }
    ResourcePlan { max_safe_context_length: safe.min(max_ctx), ..main }
}

fn eval_llama(arch: &ArchitectureInfo, weights: u64, hw: &HardwareProfile, req: &PlanRequest, ctx: u32) -> ResourcePlan {
    let known = arch.block_count.map_or(false, |b| b > 0);
    let blocks = arch.block_count.filter(|b| *b > 0).unwrap_or_else(|| ((weights / (150 * MIB)) as u32).max(16)) as u64;
    let bpe = if req.flash_attention { req.kv_cache.bytes_per_element() } else { KvCacheType::F16.bytes_per_element() };
    let kv_heads = arch.kv_heads.unwrap_or(0) as f64;
    let head_dim = arch.head_dim.unwrap_or(0) as f64;
    let kv_per_tok_layer = kv_heads * (head_dim * 2.0) * bpe;
    let kv_total = (kv_per_tok_layer * blocks as f64 * ctx as f64).ceil() as u64;
    let kv_per_layer = kv_total as f64 / blocks as f64;
    let non_layer = (weights as f64 * NON_LAYER_SHARE).ceil() as u64;
    let per_layer_w = (weights - non_layer) as f64 / blocks as f64;
    let per_layer = per_layer_w + kv_per_layer;
    let heads = arch.attention_heads.unwrap_or(32) as u64;
    let gpu_compute = GPU_COMPUTE_BASE + if req.flash_attention { ctx as u64 * 1024 } else { heads * ctx as u64 * MICRO_BATCH * 4 };

    let pool = gpu_pool(hw, req.backend);
    let avail_ram = hw.available_ram_bytes.saturating_sub(pool.borrowed_ram);
    let ram_budget = (avail_ram as f64 * 0.85) as u64;

    let mut auto = 0u64;
    if pool.usable {
        let budget = pool.free as i128 - VRAM_RESERVE as i128 - gpu_compute as i128;
        if budget > 0 && per_layer > 0.0 {
            auto = ((budget as f64 / per_layer).floor() as u64).min(blocks);
            if auto == blocks && (budget as f64) < blocks as f64 * per_layer + non_layer as f64 { auto = blocks - 1; }
        }
    }
    let layers = if !pool.usable { 0 } else { req.gpu_layers.map(|l| (l as u64).min(blocks)).unwrap_or(auto) };
    let full = layers == blocks;
    let vram = if layers == 0 { 0 } else { (layers as f64 * per_layer + if full { non_layer as f64 } else { 0.0 } + gpu_compute as f64).ceil() as u64 };
    let ram = ((blocks - layers) as f64 * per_layer + if full { 0.0 } else { non_layer as f64 } + (CPU_COMPUTE + RUNTIME_OVERHEAD) as f64).ceil() as u64;
    let vram_ok = layers == 0 || vram + VRAM_RESERVE <= pool.free;
    let ram_ok = ram_budget > 0 && ram <= ram_budget;
    let fit = if !vram_ok || !ram_ok { Fit::ExceedsMemory } else if layers == 0 { Fit::CpuRam } else if full { Fit::FullGpu } else { Fit::Hybrid };

    let gpu_bytes_tok = layers as f64 * per_layer_w + if full { non_layer as f64 } else { 0.0 };
    let cpu_bytes_tok = weights as f64 - gpu_bytes_tok;
    let spt = if pool.bandwidth > 0.0 { gpu_bytes_tok / pool.bandwidth } else { 0.0 } + cpu_bytes_tok / 55e9;
    let tps = if spt <= 0.0 { None } else { Some(0.55 / spt) };

    let mut warnings = vec![];
    if !known { warnings.push("Layer count unknown; GPU split is estimated from file size.".into()); }
    if arch.kv_heads.is_none() || arch.head_dim.is_none() { warnings.push("KV-cache size unknown (no attention metadata); context memory is not included.".into()); }
    if req.backend != ExecutionBackend::Cpu && !pool.usable { warnings.push(format!("No usable {} device; the plan assumes CPU only.", req.backend.label())); }
    let (used, budget) = if layers > 0 && !full { (vram.max(ram), pool.free.max(ram_budget)) } else if layers > 0 { (vram, pool.free) } else { (ram, ram_budget) };
    ResourcePlan {
        fit, backend: req.backend, block_count: blocks as u32, block_count_known: known, gpu_layers: layers as u32, auto_gpu_layers: auto as u32,
        context_length: ctx, max_safe_context_length: ctx, weights_bytes: weights, kv_cache_bytes: kv_total, vram_bytes: vram, ram_bytes: ram,
        vram_capacity_bytes: pool.total, ram_capacity_bytes: hw.total_ram_bytes, storage_bytes: weights, est_tokens_per_second: tps,
        memory_pressure: pressure(used, budget), warnings,
    }
}

/// Whole-model plan for runtimes without layer splitting.
pub fn plan_generic(format: &ModelFormat, tasks: &[ModelTask], arch: &ArchitectureInfo, weights: u64, hw: &HardwareProfile, backend: ExecutionBackend, context: Option<u32>) -> ResourcePlan {
    // Activation / workspace overhead per family (conservative).
    let overhead_factor = if tasks.contains(&ModelTask::ImageGeneration) { 0.35 } else if matches!(format, ModelFormat::Onnx) { 0.25 } else { 0.15 };
    // Transformers loads bf16/fp16 checkpoints as-is; fp32 on CPU doubles them.
    let dtype_mult = match (backend, arch.torch_dtype.as_deref(), format) {
        (ExecutionBackend::Cpu, Some("bfloat16") | Some("float16"), ModelFormat::SafeTensors | ModelFormat::PyTorch) => 2.0,
        _ => 1.0,
    };
    let kv = match (tasks.contains(&ModelTask::TextGeneration), context) {
        (true, Some(c)) => {
            let per_tok = arch.kv_heads.unwrap_or(0) as u64 * arch.head_dim.unwrap_or(0) as u64 * 2 * 2 * arch.block_count.unwrap_or(0) as u64;
            per_tok * c as u64
        }
        _ => 0,
    };
    let need = ((weights as f64 * dtype_mult) * (1.0 + overhead_factor)) as u64 + kv + RUNTIME_OVERHEAD;
    let pool = gpu_pool(hw, backend);
    let on_gpu = backend != ExecutionBackend::Cpu && pool.usable;
    let ram_budget = (hw.available_ram_bytes as f64 * 0.85) as u64;
    let (vram, ram) = if on_gpu { (need, RUNTIME_OVERHEAD + CPU_COMPUTE) } else { (0, need) };
    let fit = if on_gpu {
        if vram + VRAM_RESERVE <= pool.free && ram <= ram_budget { Fit::FullGpu } else { Fit::ExceedsMemory }
    } else if ram <= ram_budget { Fit::CpuRam } else { Fit::ExceedsMemory };
    let mut warnings = vec!["Estimate for a whole-model runtime; actual usage depends on the runtime's allocator.".to_string()];
    if backend != ExecutionBackend::Cpu && !pool.usable { warnings.push(format!("No usable {} device found.", backend.label())); }
    ResourcePlan {
        fit, backend, block_count: arch.block_count.unwrap_or(0), block_count_known: arch.block_count.is_some(), gpu_layers: 0, auto_gpu_layers: 0,
        context_length: context.unwrap_or(0), max_safe_context_length: context.unwrap_or(0), weights_bytes: weights, kv_cache_bytes: kv,
        vram_bytes: vram, ram_bytes: ram, vram_capacity_bytes: pool.total, ram_capacity_bytes: hw.total_ram_bytes, storage_bytes: weights,
        est_tokens_per_second: None,
        memory_pressure: if on_gpu { pressure(vram, pool.free) } else { pressure(ram, ram_budget) },
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;

    fn hw(vram: u64, ram: u64) -> HardwareProfile {
        HardwareProfile {
            total_ram_bytes: ram, available_ram_bytes: ram,
            gpus: if vram > 0 { vec![GpuInfo { name: "RTX".into(), vendor: GpuVendor::Nvidia, dedicated_vram_bytes: vram, shared_memory_bytes: 0, available_vram_bytes: Some(vram), is_integrated: false, driver_version: None }] } else { vec![] },
            ..Default::default()
        }
    }
    fn qwen7b() -> ArchitectureInfo {
        ArchitectureInfo { block_count: Some(28), attention_heads: Some(28), kv_heads: Some(4), head_dim: Some(128), context_length: Some(32768), ..Default::default() }
    }
    fn req(b: ExecutionBackend, ctx: u32) -> PlanRequest { PlanRequest { backend: b, context_length: ctx, kv_cache: KvCacheType::F16, flash_attention: true, gpu_layers: None } }

    #[test]
    fn full_gpu_on_big_card() {
        let p = plan_llama(&qwen7b(), 4_700_000_000, &hw(24 * GIB, 32 * GIB), &req(ExecutionBackend::Vulkan, 8192));
        assert_eq!(p.fit, Fit::FullGpu);
        assert_eq!(p.gpu_layers, 28);
        // 28 layers * 4 kv heads * 256 * 2 bytes * 8192 = 469,762,048
        assert_eq!(p.kv_cache_bytes, 469_762_048);
    }

    #[test]
    fn hybrid_on_small_card() {
        let p = plan_llama(&qwen7b(), 4_700_000_000, &hw(4 * GIB, 32 * GIB), &req(ExecutionBackend::Vulkan, 8192));
        assert_eq!(p.fit, Fit::Hybrid);
        assert!(p.gpu_layers > 0 && p.gpu_layers < 28);
    }

    #[test]
    fn cpu_and_exceeds() {
        let p = plan_llama(&qwen7b(), 4_700_000_000, &hw(0, 16 * GIB), &req(ExecutionBackend::Cpu, 8192));
        assert_eq!(p.fit, Fit::CpuRam);
        let p = plan_llama(&qwen7b(), 40 * GIB, &hw(0, 16 * GIB), &req(ExecutionBackend::Cpu, 8192));
        assert_eq!(p.fit, Fit::ExceedsMemory);
    }

    #[test]
    fn cuda_ignores_non_nvidia() {
        let mut h = hw(8 * GIB, 32 * GIB);
        h.gpus[0].vendor = GpuVendor::Amd;
        let p = plan_llama(&qwen7b(), 4 * GIB, &h, &req(ExecutionBackend::Cuda, 4096));
        assert_eq!(p.gpu_layers, 0);
        assert!(p.warnings.iter().any(|w| w.contains("CUDA")));
    }

    #[test]
    fn manual_layers_and_safe_context() {
        let mut r = req(ExecutionBackend::Vulkan, 131072);
        r.gpu_layers = Some(10);
        let p = plan_llama(&qwen7b(), 4_700_000_000, &hw(24 * GIB, 32 * GIB), &r);
        assert_eq!(p.gpu_layers, 10);
        assert_eq!(p.context_length, 32768, "clamped to model max");
        assert!(p.max_safe_context_length <= 32768);
    }

    #[test]
    fn generic_diffusion() {
        let p = plan_generic(&ModelFormat::Diffusers, &[ModelTask::ImageGeneration], &ArchitectureInfo::default(), 5 * GIB, &hw(8 * GIB, 32 * GIB), ExecutionBackend::Cuda, None);
        assert_eq!(p.fit, Fit::FullGpu);
        let p = plan_generic(&ModelFormat::Diffusers, &[ModelTask::ImageGeneration], &ArchitectureInfo::default(), 12 * GIB, &hw(8 * GIB, 32 * GIB), ExecutionBackend::Cuda, None);
        assert_eq!(p.fit, Fit::ExceedsMemory);
    }
}
