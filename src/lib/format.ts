import type { Backend, CompatibilityStatus, Fit, ModelFormat, ModelTask, RuntimeId } from "./types";

export function bytes(n: number | null | undefined, digits = 1): string {
  if (n == null || !Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${n} B`;
  const u = ["KB", "MB", "GB", "TB"];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(v >= 100 ? 0 : digits)} ${u[i]}`;
}

export function duration(s: number | null | undefined): string {
  if (s == null || !Number.isFinite(s)) return "—";
  if (s < 60) return `${Math.max(0, Math.round(s))}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${Math.round(s % 60)}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export const taskLabel: Record<ModelTask, string> = {
  text_generation: "Text generation", vision_language: "Vision + language", embedding: "Embeddings", reranking: "Reranking",
  speech_to_text: "Speech to text", text_to_speech: "Text to speech", audio_understanding: "Audio understanding",
  image_generation: "Image generation", image_classification: "Image classification", object_detection: "Object detection",
  segmentation: "Segmentation", ocr: "OCR", pose_estimation: "Pose estimation",
};

export const runtimeLabel: Record<RuntimeId, string> = {
  llama_cpp: "llama.cpp", candle: "Candle", mistral_rs: "mistral.rs", onnx_runtime: "ONNX Runtime", python_transformers: "Transformers (optional)",
};

export const backendLabel: Record<Backend, string> = {
  cpu: "CPU", vulkan: "Vulkan", cuda: "CUDA", direct_ml: "DirectML", windows_ml: "Windows ML", open_vino: "OpenVINO", npu: "NPU",
};

export function formatLabel(f: ModelFormat): string {
  switch (f.kind) {
    case "gguf": return "GGUF";
    case "safe_tensors": return "SafeTensors";
    case "onnx": return "ONNX";
    case "py_torch": return "PyTorch (pickle)";
    case "diffusers": return "Diffusers";
    case "open_vino": return "OpenVINO IR";
    case "tensor_rt": return "TensorRT";
    case "other": return f.name;
  }
}

export const statusMeta: Record<CompatibilityStatus, { label: string; tone: "ok" | "warn" | "info" | "bad" }> = {
  ready: { label: "Ready", tone: "ok" },
  experimental: { label: "Experimental", tone: "warn" },
  needs_runtime: { label: "Needs runtime", tone: "info" },
  needs_trust: { label: "Needs review", tone: "warn" },
  unsupported: { label: "Unsupported", tone: "bad" },
};

export const fitLabel: Record<Fit, string> = { full_gpu: "Full GPU", hybrid: "Hybrid GPU + CPU", cpu_ram: "CPU RAM Offload", exceeds_memory: "Exceeds PC Memory" };

export function hardwarePill(h: { gpus: { name: string; is_integrated: boolean; dedicated_vram_bytes: number }[]; total_ram_bytes: number } | null): string {
  if (!h) return "Detecting hardware…";
  const gpu = h.gpus.find((g) => !g.is_integrated) ?? h.gpus[0];
  const ram = `${Math.round(h.total_ram_bytes / 1024 ** 3)} GB RAM`;
  if (!gpu) return `CPU · ${ram}`;
  const name = gpu.name.replace(/^(NVIDIA|AMD|Intel\(R\))\s+/i, "").replace(/GeForce\s+/i, "");
  return gpu.is_integrated ? `${name} · ${ram}` : `${name} · ${bytes(gpu.dedicated_vram_bytes, 0)}`;
}
