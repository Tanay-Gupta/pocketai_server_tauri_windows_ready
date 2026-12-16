//! Hardware probe. CPU/RAM via `sysinfo`; GPUs via DXGI (dedicated/shared
//! memory, live budget through `IDXGIAdapter3::QueryVideoMemoryInfo`, driver
//! version through `CheckInterfaceSupport`); NPU via DXCore.
//!
//! Backends are probed by *using* them, not by looking for a DLL:
//! * Vulkan: `vkCreateInstance` + `vkEnumeratePhysicalDevices` must succeed.
//! * CUDA: `cuInit` + `cuDeviceGet*` on `nvcuda.dll` must succeed; the CUDA /
//!   cuDNN runtime DLLs are looked up separately because a driver alone cannot
//!   run a CUDA-built application.
//! * D3D12: `d3d12.dll` loads and a non-software DXGI adapter exists.
//!
//! Nothing here claims a runtime can *use* a device — adapters decide that.

#[cfg(windows)]
use pocketai_core::cuda_dirs::{self, CudaDirInputs, CudaDirPlan};
#[cfg(windows)]
use pocketai_core::hardware::{dll_requirements, nvidia_marketing_driver, CudaDevice, CudaInfo, DllProbe, GpuInfo, GpuVendor};
use pocketai_core::hardware::HardwareProfile;
use std::path::Path;

/// Add the packaged ONNX Runtime resource directory to the secure DLL search
/// list so ONNX Runtime can resolve its sibling DLLs without searching PATH.
#[cfg(all(windows, feature = "onnx-cpu"))]
pub fn register_onnxruntime_resource_dir(dir: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows::core::PCWSTR;
    use windows::Win32::System::LibraryLoader::AddDllDirectory;

    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let cookie = unsafe { AddDllDirectory(PCWSTR(wide.as_ptr())) };
    if cookie.is_null() {
        Err(format!("AddDllDirectory failed for {}", dir.display()))
    } else {
        // Keep this directory registered until process exit, like CUDA/cuDNN.
        Ok(())
    }
}

#[cfg(all(not(windows), feature = "onnx-cpu"))]
pub fn register_onnxruntime_resource_dir(_dir: &Path) -> Result<(), String> {
    Ok(())
}

pub fn probe(models_dir: &Path) -> HardwareProfile {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.refresh_cpu_all();
    let cpu_name = sys.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default();
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut hw = HardwareProfile {
        cpu_name,
        physical_cores: sys.physical_core_count().unwrap_or(0) as u32,
        logical_processors: sys.cpus().len() as u32,
        total_ram_bytes: sys.total_memory(),
        available_ram_bytes: sys.available_memory(),
        models_disk_free_bytes: fs4::available_space(models_dir).unwrap_or(0),
        ..Default::default()
    };
    #[cfg(windows)]
    win::fill(&mut hw);
    hw
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::c_void;
    use windows::core::{Interface, PCWSTR, s};
    use windows::Win32::Graphics::Dxgi::*;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::OnceLock;
    use windows::Win32::Foundation::{FreeLibrary, GetLastError};
    use windows::Win32::System::LibraryLoader::{
        AddDllDirectory, GetModuleFileNameW, GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_SYSTEM32,
    };

    fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(Some(0)).collect() }

    fn dll_present(name: &str) -> bool {
        let w = wide(name);
        unsafe {
            match LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) {
                Ok(h) => { let _ = FreeLibrary(h); true }
                Err(_) => false,
            }
        }
    }

    // ------------------------------------------------- secure DLL load probing
    //
    // `SearchPathW` only answers "does a file with this name exist somewhere on
    // PATH?" and uses a different search order from the loader, so it can say
    // yes for a DLL that will never load (wrong bitness, missing dependency) or
    // for a copy planted in the current directory. Every probe below performs a
    // real `LoadLibraryExW` with explicit `LOAD_LIBRARY_SEARCH_*` flags:
    //
    //   LOAD_LIBRARY_SEARCH_DEFAULT_DIRS = application directory
    //                                    + System32
    //                                    + directories added with AddDllDirectory
    //
    // The current working directory and %PATH% are NOT searched. Per the
    // LoadLibraryEx documentation these flags also govern how the DLL's own
    // dependencies are resolved, so "loaded" means the whole chain resolved.

    /// The directory allow-list and the outcome of registering it. Computed
    /// once per process (see "Lifecycle" below).
    struct Registered { plan: CudaDirPlan, failures: Vec<String> }

    /// Lifecycle
    /// ---------
    /// 1. `cuda_dirs::plan` decides which directories are trusted (pure, tested
    ///    on every platform): `CUDA_PATH*`, `CUDNN_PATH`, and the official cuDNN
    ///    install layout; absolute, existing, deduplicated.
    /// 2. Each is registered with `AddDllDirectory`. The returned cookie is
    ///    deliberately never passed to `RemoveDllDirectory`: the directories
    ///    are an immutable allow-list for the whole process (probes, adapters
    ///    and lazily loaded provider DLLs all need them until exit, and the OS
    ///    releases them with the process). A NULL cookie is a failure and is
    ///    recorded, not ignored.
    /// 3. Environment changes after this point are NOT picked up: the plan is
    ///    computed exactly once, so changing `CUDA_PATH` / `CUDNN_PATH`
    ///    requires restarting PocketAI Server (docs/CUDA_BUILD.md).
    fn registered() -> &'static Registered {
        static ONCE: OnceLock<Registered> = OnceLock::new();
        ONCE.get_or_init(|| {
            let plan = cuda_dirs::plan(&CudaDirInputs::from_env());
            let mut failures = Vec::new();
            for d in &plan.dirs {
                let w: Vec<u16> = d.as_os_str().encode_wide().chain(Some(0)).collect();
                let cookie = unsafe { AddDllDirectory(PCWSTR(w.as_ptr())) };
                if cookie.is_null() {
                    let code = unsafe { GetLastError() }.0;
                    failures.push(format!("AddDllDirectory failed for {} (Win32 error {code}); DLLs in it will not be found.", d.display()));
                }
            }
            Registered { plan, failures }
        })
    }

    /// One secure load attempt. The module is released again immediately.
    fn probe_dll(name: &str) -> DllProbe {
        let w = wide(name);
        unsafe {
            match LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) {
                Ok(h) => {
                    let mut buf = [0u16; 1024];
                    let n = GetModuleFileNameW(Some(h), &mut buf) as usize;
                    let resolved_path = (n > 0 && n < buf.len()).then(|| String::from_utf16_lossy(&buf[..n]));
                    let _ = FreeLibrary(h);
                    DllProbe { name: name.to_string(), loaded: true, resolved_path, win32_error: None, reason: None }
                }
                Err(e) => {
                    // HRESULT_FROM_WIN32(code) = 0x8007_0000 | code
                    let hr = e.code().0 as u32;
                    let code = if hr >> 16 == 0x8007 { hr & 0xFFFF } else { hr };
                    DllProbe { name: name.to_string(), loaded: false, resolved_path: None, win32_error: Some(code), reason: Some(DllProbe::explain_win32(code)) }
                }
            }
        }
    }

    fn probe_runtime_dlls(info: &mut CudaInfo) {
        let reg = registered();
        for name in dll_requirements::all_probe_names() {
            let p = probe_dll(name);
            if p.loaded { info.runtime_dlls_found.push(name.to_string()); }
            info.dll_probes.push(p);
        }
        info.dll_search_notes = reg.plan.notes.iter().chain(reg.failures.iter()).cloned().collect();
        info.cudnn = cuda_dirs::diagnose_cudnn(&reg.plan, info);
    }

    // ---------------------------------------------------------------- Vulkan
    #[repr(C)] struct VkInstanceCreateInfo { s_type: i32, p_next: *const c_void, flags: u32, p_app: *const c_void, layer_count: u32, layers: *const *const i8, ext_count: u32, exts: *const *const i8 }
    type VkCreateInstance = unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
    type VkEnumPhysical = unsafe extern "system" fn(*mut c_void, *mut u32, *mut c_void) -> i32;
    type VkDestroyInstance = unsafe extern "system" fn(*mut c_void, *const c_void);

    /// Returns the number of Vulkan physical devices, or why there are none.
    fn probe_vulkan() -> Result<u32, String> {
        let w = wide("vulkan-1.dll");
        unsafe {
            let h = LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32).map_err(|_| "vulkan-1.dll (Vulkan loader) is not installed".to_string())?;
            let r = (|| {
                let create: VkCreateInstance = std::mem::transmute(GetProcAddress(h, s!("vkCreateInstance")).ok_or("vkCreateInstance missing from vulkan-1.dll")?);
                let enumerate: VkEnumPhysical = std::mem::transmute(GetProcAddress(h, s!("vkEnumeratePhysicalDevices")).ok_or("vkEnumeratePhysicalDevices missing")?);
                let destroy: VkDestroyInstance = std::mem::transmute(GetProcAddress(h, s!("vkDestroyInstance")).ok_or("vkDestroyInstance missing")?);
                let info = VkInstanceCreateInfo { s_type: 1, p_next: std::ptr::null(), flags: 0, p_app: std::ptr::null(), layer_count: 0, layers: std::ptr::null(), ext_count: 0, exts: std::ptr::null() };
                let mut inst: *mut c_void = std::ptr::null_mut();
                let rc = create(&info, std::ptr::null(), &mut inst);
                if rc != 0 { return Err(format!("vkCreateInstance failed (VkResult {rc}); no working Vulkan driver")); }
                let mut n = 0u32;
                let rc = enumerate(inst, &mut n, std::ptr::null_mut());
                destroy(inst, std::ptr::null());
                if rc != 0 { return Err(format!("vkEnumeratePhysicalDevices failed (VkResult {rc})")); }
                if n == 0 { return Err("Vulkan loader found no physical devices (no Vulkan driver installed)".into()); }
                Ok(n)
            })();
            let _ = FreeLibrary(h);
            r
        }
    }

    // ------------------------------------------------------------------ CUDA
    type CuInit = unsafe extern "system" fn(u32) -> i32;
    type CuDriverGetVersion = unsafe extern "system" fn(*mut i32) -> i32;
    type CuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> i32;
    type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDeviceGetName = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;
    type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
    const CU_ATTR_COMPUTE_MAJOR: i32 = 75;
    const CU_ATTR_COMPUTE_MINOR: i32 = 76;

    fn cu_error_name(rc: i32) -> String {
        match rc {
            100 => "CUDA_ERROR_NO_DEVICE".into(),
            101 => "CUDA_ERROR_INVALID_DEVICE".into(),
            999 => "CUDA_ERROR_UNKNOWN".into(),
            803 => "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH".into(),
            804 => "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE".into(),
            n => format!("CUresult {n}"),
        }
    }

    fn probe_cuda() -> CudaInfo {
        let mut info = CudaInfo::default();
        let w = wide("nvcuda.dll");
        unsafe {
            let Ok(h) = LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_LIBRARY_SEARCH_SYSTEM32) else { return info };
            info.driver_loaded = true;
            macro_rules! sym { ($n:literal, $t:ty) => { match GetProcAddress(h, windows::core::PCSTR(concat!($n, "\0").as_ptr())) { Some(p) => std::mem::transmute::<_, $t>(p), None => { info.error = Some(format!("nvcuda.dll lacks {}", $n)); let _ = FreeLibrary(h); return info; } } }; }
            let cu_init: CuInit = sym!("cuInit", CuInit);
            let cu_ver: CuDriverGetVersion = sym!("cuDriverGetVersion", CuDriverGetVersion);
            let cu_count: CuDeviceGetCount = sym!("cuDeviceGetCount", CuDeviceGetCount);
            let cu_get: CuDeviceGet = sym!("cuDeviceGet", CuDeviceGet);
            let cu_name: CuDeviceGetName = sym!("cuDeviceGetName", CuDeviceGetName);
            let cu_mem: CuDeviceTotalMem = sym!("cuDeviceTotalMem_v2", CuDeviceTotalMem);
            let cu_attr: CuDeviceGetAttribute = sym!("cuDeviceGetAttribute", CuDeviceGetAttribute);
            let rc = cu_init(0);
            if rc != 0 { info.error = Some(cu_error_name(rc)); let _ = FreeLibrary(h); return info; }
            info.init_ok = true;
            let mut v = 0i32;
            if cu_ver(&mut v) == 0 && v > 0 { info.driver_cuda_version = Some(v as u32); }
            let mut n = 0i32;
            if cu_count(&mut n) != 0 { n = 0; }
            for i in 0..n {
                let mut dev = 0i32;
                if cu_get(&mut dev, i) != 0 { continue; }
                let mut name = [0u8; 256];
                let _ = cu_name(name.as_mut_ptr(), 256, dev);
                let end = name.iter().position(|b| *b == 0).unwrap_or(name.len());
                let (mut maj, mut min, mut mem) = (0i32, 0i32, 0usize);
                let _ = cu_attr(&mut maj, CU_ATTR_COMPUTE_MAJOR, dev);
                let _ = cu_attr(&mut min, CU_ATTR_COMPUTE_MINOR, dev);
                let _ = cu_mem(&mut mem, dev);
                info.devices.push(CudaDevice { name: String::from_utf8_lossy(&name[..end]).to_string(), compute_major: maj.max(0) as u32, compute_minor: min.max(0) as u32, total_memory_bytes: mem as u64 });
            }
            // Intentionally not FreeLibrary'd after a successful cuInit: unloading the driver
            // while it holds a primary context is undefined; the process keeps it anyway.
        }
        info
    }

    fn wddm_version(adapter: &IDXGIAdapter1) -> Option<String> {
        // IDXGIDevice's IID is the documented key for this query.
        let v = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID).ok()? };
        Some(format!("{}.{}.{}.{}", (v >> 48) & 0xffff, (v >> 32) & 0xffff, (v >> 16) & 0xffff, v & 0xffff))
    }

    pub fn fill(hw: &mut HardwareProfile) {
        match probe_vulkan() { Ok(n) => { hw.vulkan_available = true; hw.vulkan_device_count = n; } Err(e) => hw.diagnostics.push(format!("Vulkan: {e}")) }
        hw.cuda = probe_cuda();
        // Probed even when the driver is absent (probe_cuda returns early then) so
        // the UI can tell "no NVIDIA driver" apart from "runtime DLLs missing".
        probe_runtime_dlls(&mut hw.cuda);
        hw.cuda_driver_present = hw.cuda.init_ok && !hw.cuda.devices.is_empty();
        if !hw.cuda_driver_present {
            if let Some(why) = hw.cuda.driver_problem(12) { hw.diagnostics.push(format!("CUDA: {why}")); }
        }
        hw.d3d12_available = dll_present("d3d12.dll");
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { hw.diagnostics.push("DXGI: could not enumerate graphics adapters".into()); return };
            let mut i = 0;
            while let Ok(adapter) = factory.EnumAdapters1(i) {
                i += 1;
                let Ok(desc) = adapter.GetDesc1() else { continue };
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 { continue; }
                let name = String::from_utf16_lossy(&desc.Description).trim_end_matches('\0').to_string();
                let vendor = GpuVendor::from_pci_vendor(desc.VendorId);
                let available = adapter.cast::<IDXGIAdapter3>().ok().and_then(|a3| {
                    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                    a3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info).ok()?;
                    Some(info.Budget.saturating_sub(info.CurrentUsage))
                });
                let driver_version = wddm_version(&adapter).map(|w| match (vendor, nvidia_marketing_driver(&w)) {
                    (GpuVendor::Nvidia, Some(m)) => format!("{m} ({w})"),
                    _ => w,
                });
                let dedicated = desc.DedicatedVideoMemory as u64;
                hw.gpus.push(GpuInfo {
                    name,
                    vendor,
                    dedicated_vram_bytes: dedicated,
                    shared_memory_bytes: desc.SharedSystemMemory as u64,
                    available_vram_bytes: if dedicated > 512 * 1024 * 1024 { available } else { None },
                    // Integrated GPUs report little/no dedicated memory.
                    is_integrated: dedicated <= 512 * 1024 * 1024,
                    driver_version,
                });
            }
        }
        hw.npu_name = npu_name();
    }

    fn npu_name() -> Option<String> {
        use windows::Win32::Graphics::DXCore::*;
        unsafe {
            let factory: IDXCoreAdapterFactory = DXCoreCreateAdapterFactory().ok()?;
            // DXCORE_ADAPTER_ATTRIBUTE_D3D12_GENERIC_ML. windows-rs 0.61 does not export
            // it, so the GUID is spelled out from dxcore_interface.h. UNVERIFIED on a
            // real Windows SDK: a wrong value only makes NPU detection find nothing.
            const D3D12_GENERIC_ML: windows::core::GUID = windows::core::GUID::from_u128(0xb71b0d41_1088_422f_a27c_0250b7d3a988);
            let list: IDXCoreAdapterList = factory.CreateAdapterList(&[D3D12_GENERIC_ML]).ok()?;
            for i in 0..list.GetAdapterCount() {
                let a: IDXCoreAdapter = list.GetAdapter(i).ok()?;
                if a.IsAttributeSupported(&DXCORE_ADAPTER_ATTRIBUTE_D3D12_GRAPHICS) { continue; }
                let size = a.GetPropertySize(DriverDescription).ok()?;
                let mut buf = vec![0u8; size];
                a.GetProperty(DriverDescription, size, buf.as_mut_ptr() as *mut _).ok()?;
                return Some(String::from_utf8_lossy(&buf).trim_end_matches('\0').to_string());
            }
            None
        }
    }
}
