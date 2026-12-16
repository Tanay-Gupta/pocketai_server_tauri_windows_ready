//! Hardware profile types. Probing lives in `src-tauri` (Windows APIs); this
//! module only holds data so the planner and router stay testable.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Qualcomm,
    Microsoft,
    Other,
}

impl GpuVendor {
    pub fn from_pci_vendor(id: u32) -> Self {
        match id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x5143 | 0x4D4F4351 => Self::Qualcomm,
            0x1414 => Self::Microsoft,
            _ => Self::Other,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: GpuVendor,
    pub dedicated_vram_bytes: u64,
    pub shared_memory_bytes: u64,
    /// From DXGI `QueryVideoMemoryInfo` budget − usage, when available.
    pub available_vram_bytes: Option<u64>,
    pub is_integrated: bool,
    pub driver_version: Option<String>,
}

impl GpuInfo {
    pub fn usable_free_vram(&self) -> u64 {
        self.available_vram_bytes.unwrap_or(self.dedicated_vram_bytes)
    }
}

/// One CUDA-capable device as reported by the NVIDIA *driver API*
/// (`cuInit` + `cuDeviceGet*`), not by DXGI.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CudaDevice {
    pub name: String,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub total_memory_bytes: u64,
}

/// Outcome of one *real* secure load attempt (`LoadLibraryExW` with explicit
/// `LOAD_LIBRARY_SEARCH_*` flags). A DLL file merely existing on disk, or being
/// reachable through `PATH`, is not a successful probe.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DllProbe {
    pub name: String,
    pub loaded: bool,
    /// Where the loader resolved it from (only when `loaded`).
    pub resolved_path: Option<String>,
    /// Win32 error code (`GetLastError`) when the load failed. 126 = module or
    /// one of *its* dependencies not found, 193 = wrong architecture/bad image.
    pub win32_error: Option<u32>,
    /// Human-readable failure reason.
    pub reason: Option<String>,
}

impl DllProbe {
    /// Plain-English description of a Win32 `LoadLibrary` failure code.
    pub fn explain_win32(code: u32) -> String {
        match code {
            2 => "file not found".into(),
            126 => "not found, or one of its own dependencies is missing".into(),
            127 => "found, but a required function is missing (version mismatch)".into(),
            193 => "found, but it is not a valid image for this architecture (32/64-bit mismatch or corrupt file)".into(),
            1114 => "found, but its initialisation routine failed".into(),
            n => format!("Win32 error {n}"),
        }
    }
}

/// One mandatory dependency of a runtime. `any_of` lists interchangeable file
/// names (e.g. the `nvrtc-builtins64_12x.dll` that matches the toolkit minor).
#[derive(Debug, Clone, Copy)]
pub struct DllRequirement {
    pub label: &'static str,
    pub any_of: &'static [&'static str],
}

const fn req(label: &'static str, any_of: &'static [&'static str]) -> DllRequirement {
    DllRequirement { label, any_of }
}

/// Native libraries each runtime needs in a CUDA build, derived from the
/// pinned dependency versions (see docs/INFERENCE_RUNTIMES.md for provenance).
/// "Load-time" libraries are linked into the executable: if one is missing the
/// application does not start at all, so they must ship in the installer.
pub mod dll_requirements {
    use super::{req, DllRequirement};

    pub const NVRTC: &[&str] = &["nvrtc64_120_0.dll"];
    pub const NVRTC_BUILTINS: &[&str] = &[
        "nvrtc-builtins64_120.dll", "nvrtc-builtins64_121.dll", "nvrtc-builtins64_122.dll", "nvrtc-builtins64_123.dll", "nvrtc-builtins64_124.dll",
        "nvrtc-builtins64_125.dll", "nvrtc-builtins64_126.dll", "nvrtc-builtins64_127.dll", "nvrtc-builtins64_128.dll", "nvrtc-builtins64_129.dll",
    ];

    /// llama-cpp-sys-2 0.1.161 links `cuda`, `cudart`, `cublas`, `cublasLt`.
    pub const LLAMACPP_CUDA: &[DllRequirement] = &[
        req("CUDA runtime", &["cudart64_12.dll"]),
        req("cuBLAS", &["cublas64_12.dll"]),
        req("cuBLASLt", &["cublasLt64_12.dll"]),
    ];

    /// candle-core 0.9.2 → cudarc 0.19.10 with `dynamic-linking`: links
    /// `cuda`, `nvrtc`, `curand`, `cublas`, `cublasLt` (not `cudart`).
    /// NVRTC loads `nvrtc-builtins64_*` itself at first compile.
    pub const CANDLE_CUDA: &[DllRequirement] = &[
        req("NVRTC", NVRTC),
        req("NVRTC builtins", NVRTC_BUILTINS),
        req("cuRAND", &["curand64_10.dll"]),
        req("cuBLAS", &["cublas64_12.dll"]),
        req("cuBLASLt", &["cublasLt64_12.dll"]),
    ];

    /// ONNX Runtime 1.22 (ort 2.0.0-rc.10, pyke `cu12` build). The provider
    /// DLLs are loaded lazily by ONNX Runtime when the CUDA EP is registered.
    pub const ORT_CUDA: &[DllRequirement] = &[
        req("ONNX Runtime CUDA provider", &["onnxruntime_providers_cuda.dll"]),
        req("ONNX Runtime provider bridge", &["onnxruntime_providers_shared.dll"]),
        req("CUDA runtime", &["cudart64_12.dll"]),
        req("cuBLAS", &["cublas64_12.dll"]),
        req("cuBLASLt", &["cublasLt64_12.dll"]),
        req("cuFFT", &["cufft64_11.dll"]),
        req("cuDNN 9", &["cudnn64_9.dll"]),
    ];

    /// cuDNN 9 is split into sub-libraries that `cudnn64_9.dll` loads lazily on
    /// first use. They are reported for diagnostics but do not gate availability
    /// on their own: completeness of the set is decided by the execution proof
    /// (a real graph run on the CUDA provider), not by a name list.
    pub const ORT_CUDNN_SUBLIBS: &[DllRequirement] = &[
        req("cuDNN 9 graph", &["cudnn_graph64_9.dll"]),
        req("cuDNN 9 ops", &["cudnn_ops64_9.dll"]),
        req("cuDNN 9 cnn", &["cudnn_cnn64_9.dll"]),
        req("cuDNN 9 adv", &["cudnn_adv64_9.dll"]),
        req("cuDNN 9 engines (precompiled)", &["cudnn_engines_precompiled64_9.dll"]),
        req("cuDNN 9 engines (runtime compiled)", &["cudnn_engines_runtime_compiled64_9.dll"]),
        req("cuDNN 9 heuristics", &["cudnn_heuristic64_9.dll"]),
    ];

    /// Every file name a probe must try, so adapters can query one shared result.
    pub fn all_probe_names() -> Vec<&'static str> {
        let mut v: Vec<&'static str> = Vec::new();
        for set in [LLAMACPP_CUDA, CANDLE_CUDA, ORT_CUDA, ORT_CUDNN_SUBLIBS] {
            for r in set {
                for n in r.any_of {
                    if !v.contains(n) { v.push(n); }
                }
            }
        }
        v
    }
}

/// Result of actually talking to the NVIDIA driver. `nvcuda.dll` merely being
/// loadable proves nothing; `init_ok` + a non-empty `devices` list does.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CudaInfo {
    pub driver_loaded: bool,
    /// `cuInit(0)` returned success.
    pub init_ok: bool,
    /// `cuDriverGetVersion`, e.g. 12060 for CUDA 12.6.
    pub driver_cuda_version: Option<u32>,
    pub devices: Vec<CudaDevice>,
    /// CUDA / cuDNN runtime DLLs that *actually loaded* through the secure
    /// search (file names only). Derived from `dll_probes`.
    pub runtime_dlls_found: Vec<String>,
    /// Every DLL attempted, with the loader's answer for each.
    #[serde(default)]
    pub dll_probes: Vec<DllProbe>,
    /// cuDNN 9 state explained from the actual load result (see
    /// `cuda_dirs::diagnose_cudnn`); empty on non-CUDA builds / non-Windows.
    #[serde(default)]
    pub cudnn: crate::cuda_dirs::CudnnStatus,
    /// Search-directory problems: invalid `CUDA_PATH*` values and
    /// `AddDllDirectory` failures. Informational; a missed directory only
    /// makes a DLL report as missing, which is the safe side.
    #[serde(default)]
    pub dll_search_notes: Vec<String>,
    /// Why the probe stopped early, if it did.
    pub error: Option<String>,
}

/// Oldest compute capability this application will attempt to use. CUDA 12.x
/// toolkits still build for 5.0; CUDA 13 toolkits dropped everything below
/// 7.5, so a CUDA 13 build raises the real floor (docs/CUDA_BUILD.md).
pub const MIN_CUDA_COMPUTE: (u32, u32) = (5, 0);

impl CudaInfo {
    pub fn driver_version_label(&self) -> Option<String> {
        self.driver_cuda_version.map(|v| format!("{}.{}", v / 1000, (v % 1000) / 10))
    }
    pub fn has_dll(&self, name: &str) -> bool {
        self.runtime_dlls_found.iter().any(|d| d.eq_ignore_ascii_case(name))
    }
    /// `None` when the NVIDIA driver is usable for a CUDA `toolkit_major`
    /// build; otherwise the exact reason it is not.
    pub fn driver_problem(&self, toolkit_major: u32) -> Option<String> {
        if !self.driver_loaded { return Some("The NVIDIA driver (nvcuda.dll) is not installed.".into()); }
        if !self.init_ok {
            return Some(self.error.clone().map(|e| format!("The NVIDIA driver is installed but CUDA failed to initialise: {e}")).unwrap_or_else(|| "The NVIDIA driver is installed but CUDA failed to initialise.".into()));
        }
        if self.devices.is_empty() { return Some("The NVIDIA driver reports no CUDA devices.".into()); }
        if let Some(v) = self.driver_cuda_version {
            if v / 1000 < toolkit_major {
                return Some(format!("The NVIDIA driver supports CUDA {} but this build needs CUDA {toolkit_major}.x. Update the NVIDIA driver.", self.driver_version_label().unwrap_or_default()));
            }
        }
        if !self.devices.iter().any(|d| (d.compute_major, d.compute_minor) >= MIN_CUDA_COMPUTE) {
            let best = self.devices.iter().map(|d| (d.compute_major, d.compute_minor)).max().unwrap_or((0, 0));
            return Some(format!("No NVIDIA GPU with compute capability {}.{} or newer (best found: {}.{}).", MIN_CUDA_COMPUTE.0, MIN_CUDA_COMPUTE.1, best.0, best.1));
        }
        None
    }
    /// Names from `required` that are not resolvable on this machine.
    pub fn missing_dlls(&self, required: &[&str]) -> Vec<String> {
        required.iter().filter(|r| !self.has_dll(r)).map(|r| r.to_string()).collect()
    }
    /// Requirements that no alternative satisfies, each rendered as
    /// `"label (file.dll: reason)"` so the UI can say exactly what is missing.
    pub fn unmet(&self, required: &[DllRequirement]) -> Vec<String> {
        required
            .iter()
            .filter(|r| !r.any_of.iter().any(|n| self.has_dll(n)))
            .map(|r| {
                let first = r.any_of[0];
                let why = self
                    .dll_probes
                    .iter()
                    .find(|p| p.name.eq_ignore_ascii_case(first))
                    .and_then(|p| p.reason.clone())
                    .unwrap_or_else(|| "was not probed".into());
                if r.any_of.len() > 1 {
                    format!("{} (none of {}…: {why})", r.label, first)
                } else {
                    format!("{} ({first}: {why})", r.label)
                }
            })
            .collect()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareProfile {
    pub cpu_name: String,
    pub physical_cores: u32,
    pub logical_processors: u32,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub gpus: Vec<GpuInfo>,
    pub npu_name: Option<String>,
    pub models_disk_free_bytes: u64,
    /// True only if `vulkan-1.dll` loaded AND `vkCreateInstance` +
    /// `vkEnumeratePhysicalDevices` succeeded with at least one device.
    pub vulkan_available: bool,
    pub vulkan_device_count: u32,
    /// True only if the NVIDIA driver initialised (`cuInit`) and reports at
    /// least one device. Says nothing about whether a runtime in *this build*
    /// can use it — adapters decide that.
    pub cuda_driver_present: bool,
    pub cuda: CudaInfo,
    pub d3d12_available: bool,
    /// Probe problems worth showing in Diagnostics (never fatal).
    pub diagnostics: Vec<String>,
}

impl HardwareProfile {
    pub fn discrete_gpus(&self) -> impl Iterator<Item = &GpuInfo> {
        self.gpus.iter().filter(|g| !g.is_integrated && g.vendor != GpuVendor::Microsoft)
    }
    pub fn has_nvidia(&self) -> bool {
        self.gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia)
    }
    /// Hardware-level DirectML precondition: a D3D12 hardware adapter exists.
    /// Whether the runtime has a DirectML execution provider is the ONNX
    /// adapter's call.
    pub fn directml_hardware_present(&self) -> bool {
        self.d3d12_available && self.gpus.iter().any(|g| g.vendor != GpuVendor::Microsoft)
    }
}

/// `32.0.15.6094` (WDDM, from DXGI) → `560.94`, the number NVIDIA prints on
/// its driver downloads: the last five digits of the concatenated version.
pub fn nvidia_marketing_driver(wddm: &str) -> Option<String> {
    let digits: String = wddm.split('.').collect();
    if digits.len() < 5 || !digits.chars().all(|c| c.is_ascii_digit()) { return None; }
    let tail = &digits[digits.len() - 5..];
    Some(format!("{}.{}", tail[..3].trim_start_matches('0'), &tail[3..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_cuda() -> CudaInfo {
        CudaInfo { driver_loaded: true, init_ok: true, driver_cuda_version: Some(12060), devices: vec![CudaDevice { name: "GPU".into(), compute_major: 8, compute_minor: 6, total_memory_bytes: 8 << 30 }], runtime_dlls_found: vec!["cudart64_12.dll".into()], dll_probes: vec![], cudnn: Default::default(), dll_search_notes: vec![], error: None }
    }

    fn with_probes(loaded: &[&str], failed: &[(&str, u32)]) -> CudaInfo {
        let mut c = ok_cuda();
        c.runtime_dlls_found = loaded.iter().map(|s| s.to_string()).collect();
        c.dll_probes = loaded
            .iter()
            .map(|n| DllProbe { name: n.to_string(), loaded: true, ..Default::default() })
            .chain(failed.iter().map(|(n, e)| DllProbe { name: n.to_string(), loaded: false, win32_error: Some(*e), reason: Some(DllProbe::explain_win32(*e)), resolved_path: None }))
            .collect();
        c
    }

    #[test]
    fn candle_requires_nvrtc_curand_and_builtins() {
        // cudart is NOT a Candle dependency; NVRTC + builtins + cuRAND are.
        let c = with_probes(&["cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"], &[("nvrtc64_120_0.dll", 126), ("curand64_10.dll", 126)]);
        let unmet = c.unmet(dll_requirements::CANDLE_CUDA);
        assert_eq!(unmet.len(), 3, "{unmet:?}");
        assert!(unmet.iter().any(|m| m.contains("NVRTC (nvrtc64_120_0.dll") && m.contains("dependencies is missing")));
        assert!(unmet.iter().any(|m| m.starts_with("NVRTC builtins")));
        assert!(unmet.iter().any(|m| m.contains("curand64_10.dll")));
    }

    #[test]
    fn nvrtc_builtins_accepts_any_toolkit_minor() {
        let c = with_probes(&["nvrtc64_120_0.dll", "nvrtc-builtins64_126.dll", "curand64_10.dll", "cublas64_12.dll", "cublasLt64_12.dll"], &[]);
        assert!(c.unmet(dll_requirements::CANDLE_CUDA).is_empty());
    }

    #[test]
    fn llamacpp_needs_cudart_but_not_nvrtc() {
        let c = with_probes(&["cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"], &[]);
        assert!(c.unmet(dll_requirements::LLAMACPP_CUDA).is_empty());
        assert!(!c.unmet(dll_requirements::CANDLE_CUDA).is_empty());
    }

    #[test]
    fn ort_cuda_reports_every_missing_cudnn_piece() {
        let c = with_probes(&["onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "cufft64_11.dll"], &[("cudnn64_9.dll", 126)]);
        let unmet = c.unmet(dll_requirements::ORT_CUDA);
        assert_eq!(unmet.len(), 1, "{unmet:?}");
        assert!(unmet[0].starts_with("cuDNN 9 (cudnn64_9.dll"));
        // The lazily-loaded sub-libraries are reported separately, each by name.
        let sub = c.unmet(dll_requirements::ORT_CUDNN_SUBLIBS);
        assert_eq!(sub.len(), dll_requirements::ORT_CUDNN_SUBLIBS.len());
    }

    #[test]
    fn probe_names_cover_every_requirement_once() {
        let names = dll_requirements::all_probe_names();
        for set in [dll_requirements::LLAMACPP_CUDA, dll_requirements::CANDLE_CUDA, dll_requirements::ORT_CUDA, dll_requirements::ORT_CUDNN_SUBLIBS] {
            for r in set { for n in r.any_of { assert!(names.contains(n), "{n}"); } }
        }
        let mut dedup = names.clone(); dedup.sort(); dedup.dedup();
        assert_eq!(dedup.len(), names.len());
    }

    #[test]
    fn win32_failure_codes_are_explained() {
        assert!(DllProbe::explain_win32(126).contains("dependencies"));
        assert!(DllProbe::explain_win32(193).contains("architecture"));
        assert!(DllProbe::explain_win32(5).contains("5"));
    }

    #[test]
    fn marketing_driver_version() {
        assert_eq!(nvidia_marketing_driver("32.0.15.6094").as_deref(), Some("560.94"));
        assert_eq!(nvidia_marketing_driver("31.0.15.3623").as_deref(), Some("536.23"));
        assert_eq!(nvidia_marketing_driver("garbage"), None);
    }

    #[test]
    fn cuda_driver_problems_are_specific() {
        assert!(ok_cuda().driver_problem(12).is_none());
        assert!(CudaInfo::default().driver_problem(12).unwrap().contains("not installed"));
        let mut c = ok_cuda(); c.init_ok = false; c.error = Some("CUDA_ERROR_NO_DEVICE".into());
        assert!(c.driver_problem(12).unwrap().contains("CUDA_ERROR_NO_DEVICE"));
        let mut c = ok_cuda(); c.devices.clear();
        assert!(c.driver_problem(12).unwrap().contains("no CUDA devices"));
        let mut c = ok_cuda(); c.driver_cuda_version = Some(11080);
        assert!(c.driver_problem(12).unwrap().contains("Update the NVIDIA driver"));
        let mut c = ok_cuda(); c.devices[0].compute_major = 3; c.devices[0].compute_minor = 5;
        assert!(c.driver_problem(12).unwrap().contains("compute capability"));
    }

    #[test]
    fn missing_dll_listing_is_case_insensitive() {
        let c = ok_cuda();
        assert_eq!(c.missing_dlls(&["CUDART64_12.dll", "cudnn64_9.dll"]), vec!["cudnn64_9.dll".to_string()]);
    }

    #[test]
    fn directml_needs_a_non_software_adapter() {
        let mut hw = HardwareProfile { d3d12_available: true, ..Default::default() };
        assert!(!hw.directml_hardware_present());
        hw.gpus.push(GpuInfo { name: "x".into(), vendor: GpuVendor::Amd, dedicated_vram_bytes: 0, shared_memory_bytes: 0, available_vram_bytes: None, is_integrated: false, driver_version: None });
        assert!(hw.directml_hardware_present());
    }
}
