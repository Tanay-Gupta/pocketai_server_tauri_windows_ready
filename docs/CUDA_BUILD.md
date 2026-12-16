# CUDA build

**Status: build-ready, unverified.** Nothing in this document has been compiled or run on Windows or against an NVIDIA GPU. `scripts\build-cuda.ps1` has only been parse-checked with PowerShell 7 on macOS; it has never been executed. The CUDA edition is a separate, opt-in artifact; the standard and CPU builds never need the CUDA Toolkit.

```powershell
.\scripts\build-cuda.ps1                  # compute capability is read from nvidia-smi
.\scripts\build-cuda.ps1 -ComputeCap 86   # no GPU on the build machine (86 = RTX 30 series / Ampere)
```

Parameters: `-ComputeCap` (digits, no dot), `-CudaArchitectures` (`CMAKE_CUDA_ARCHITECTURES` for llama.cpp, e.g. `"75-real;86-real;89-real"`), `-CudnnPath` (default `$env:CUDNN_PATH`), `-SkipTests`.

`cuda` = `llamacpp-cuda` + `onnx-cuda` + `candle-cuda` (`src-tauri/Cargo.toml`); it also keeps Vulkan, DirectML and CPU. Nothing is tied to one GPU: `86` is just the value for an RTX 30-series card, other GPUs pass a different `-ComputeCap`.

## What `build-cuda.ps1` does (and where it stops)

The script **fails hard (exit 1)** on every item below. It does not warn and continue with an incomplete package, and it only reports success if installers exist afterwards.

| # | Check / action | Fails when |
|---|---|---|
| 1 | MSVC toolchain, Rust, CMake ≥ 3.24, libclang, Node, npm | any is missing |
| 2 | `VULKAN_SDK` set and `Bin\glslc.exe` present (the CUDA edition still includes llama.cpp's Vulkan backend) | missing |
| 3 | `ORT_LIB_LOCATION` / `ORT_SKIP_DOWNLOAD` are **unset** | either is set (ort would not use the pinned cu12 binaries the script verifies) |
| 4 | `ort-sys` version in `Cargo.lock` equals `2.0.0-rc.10` | different version (the pinned hashes belong to that version only) |
| 5 | `CUDA_PATH` set, `nvcc` found, release read from `nvcc --version` | missing; **major is not 12** (CUDA 13 is rejected, not warned about) |
| 6 | Compute capability (`-ComputeCap` or `nvidia-smi`), digits only → `CUDA_COMPUTE_CAP` | undeterminable or not `^\d{2,3}$` |
| 7 | Copies `cudart64_12`, `cublas64_12`, `cublasLt64_12`, `curand64_10`, `nvrtc64_120_0` from the toolkit `bin` into `src-tauri\cuda-dlls` (old DLLs there are deleted first) | any missing, not x64, or < 1 KB |
| 8 | Copies exactly `nvrtc-builtins64_12<minor>.dll` where `<minor>` is the **nvcc minor** (NVRTC loads it at first kernel compile and it must come from the same toolkit as the compiler). Other builtins files are listed and *not* bundled | the matching file is missing |
| 9 | Copies `cufft64_11.dll` | missing |
| 10 | cuDNN 9: resolves directories with the same rules as the app (see below), requires `cudnn64_9.dll`, copies every `cudnn*64_9.dll` of that one installation, and requires `cudnn_graph64_9.dll` and `cudnn_ops64_9.dll` | no directory, no `cudnn64_9.dll`, or an incomplete set |
| 11 | `npm ci`, `npm test`, workspace `cargo test` (unless `-SkipTests`), `npm run build` | any step fails |
| 12 | **Step 1:** `cargo build --release --locked --features cuda -p pocketai-server`. This makes `ort-sys` download/extract the cu12 archive and `copy-dylibs` place its DLLs under `target\release` | build fails |
| 13 | **Step 2:** locates `onnxruntime_providers_cuda.dll`, `onnxruntime_providers_shared.dll` and `DirectML.dll` in `target\release`, `target\release\deps`, then `%LOCALAPPDATA%\ort.pyke.io\dfbin\x86_64-pc-windows-msvc\743380b97fac…5e55\onnxruntime\lib` | not found |
| 14 | For each provider DLL: PE is x64, size ≥ minimum (cuda ≥ 100 MB, shared ≥ 4 KB), **SHA-256 equals the pinned value** (cuda `bfe2b370…2355`, shared `7cc9c8d2…bbdd`) | mismatch → "download is corrupt or a different ONNX Runtime build" |
| 15 | **Step 3:** verifies all 13 required DLLs are in `src-tauri\cuda-dlls` and every DLL there is an x64 PE image | any missing / not x64 |
| 16 | **Step 4:** `npx tauri build --features cuda -c src-tauri/tauri.cuda.conf.json -- --locked`, run only after step 15 | build fails |
| 17 | `Assert-Installers` (NSIS `.exe` and MSI exist) and `Assert-InstallerContains` (opens them with 7-Zip and checks the 13 DLLs; if 7-Zip is not installed it **says plainly that it could not inspect** the installers) | no installer, or a DLL is absent from an installer that could be inspected |

The 13 required DLLs: `cudart64_12`, `cublas64_12`, `cublasLt64_12`, `curand64_10`, `nvrtc64_120_0`, `nvrtc-builtins64_12<minor>`, `cufft64_11`, `cudnn64_9`, `cudnn_graph64_9`, `cudnn_ops64_9`, `onnxruntime_providers_cuda`, `onnxruntime_providers_shared`, `DirectML` (all `.dll`).

Not bundled: `onnxruntime_providers_tensorrt.dll` (TensorRT is unused). **The static `cu12` archive has no `onnxruntime.dll`**: it contains `DirectML.dll`, `onnxruntime.lib`, `onnxruntime_providers_cuda.dll`, `onnxruntime_providers_shared.dll` and `onnxruntime_providers_tensorrt.dll`, and ONNX Runtime is linked statically into the standard/CUDA exe. The CPU edition uses a separate dynamic CPU package; see [WINDOWS_BUILD.md](WINDOWS_BUILD.md).

Manual equivalent (after the DLLs are in `src-tauri\cuda-dlls\`, which the script prepares):

```powershell
$env:CUDA_COMPUTE_CAP = "86"
npx tauri build --features cuda -c src-tauri/tauri.cuda.conf.json -- --locked
```

## Toolkit version
* **CUDA Toolkit 12.x only.** Every DLL name in this repo (`cudart64_12`, `cublas64_12`, `cublasLt64_12`, `nvrtc64_120_0`, `cudnn64_9` for CUDA 12) is a CUDA 12 name, and the pinned ONNX Runtime provider is the `cu12` build. The script **fails** on CUDA 13 (which also dropped GPUs below compute capability 7.5 and relocated DLLs to `bin\x64`). CUDA 13 is not a target.
* Also required: CMake ≥ 3.24, VS 2022 Build Tools (MSVC x64 + Windows SDK), LLVM (`LIBCLANG_PATH`), Vulkan SDK, cuDNN 9 for CUDA 12.
* **NVRTC builtins mismatch** is enforced **at build time only** (step 8). The app does not detect a mismatch at run time: `hardware.rs` only checks that *some* `nvrtc-builtins64_120…129` loads. A hand-assembled DLL folder with mismatched NVRTC/builtins would pass the app's probe and fail at the first Candle kernel compile.

## `CUDA_PATH` and `CUDNN_PATH` search rules

One rule set, implemented twice and kept identical: Rust in `crates/pocketai-core/src/cuda_dirs.rs` (19 unit tests, run on macOS) and PowerShell in `scripts/_common.ps1` (`Resolve-CudnnDirs`, used by `build-cuda.ps1` and `diagnose.ps1`; parse-checked only).

| Source | Directories searched |
|---|---|
| `CUDA_PATH`, `CUDA_PATH_V12_*` | `<root>\bin`, `<root>\bin\x64` |
| `CUDNN_PATH` | `<root>\bin`, `<root>\bin\12.*` |
| `%ProgramFiles%\NVIDIA\CUDNN\<version>` (e.g. `C:\Program Files\NVIDIA\CUDNN\v9.x`, NVIDIA's installer location) | treated like a `CUDNN_PATH` root |

Roots must be **absolute and local**: relative paths, UNC paths and anything containing `..` are rejected. Duplicates are removed case-insensitively. Directories are registered with `AddDllDirectory` and DLLs are loaded with `LoadLibraryExW` and `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | SYSTEM32` (never the current directory, never `PATH`, and `SearchPathW` is never taken as proof of loadability). **A restart of the app (and a new login/shell for environment variable changes to be seen) is required** after installing CUDA/cuDNN or changing `CUDA_PATH`/`CUDNN_PATH`; the directory set is registered once per process.

## What each runtime needs

| Runtime | Build time | Run-time DLLs (bundled next to the exe by this script; also found via the rules above) |
|---|---|---|
| **llama.cpp** (`llama-cpp-2/cuda`) | CUDA Toolkit + CMake. CUDA is linked **dynamically**: `cudart`, `cublas`, `cublasLt` (+ the `cuda` driver API). Default CMake CUDA architectures include `86-real`; override with `-CudaArchitectures`. | `cudart64_12`, `cublas64_12`, `cublasLt64_12`, NVIDIA driver (`nvcuda.dll`) |
| **Candle** (`candle-*/cuda`) | `nvcc` + `CUDA_COMPUTE_CAP` (digits). `bindgen_cuda` reads it or calls `nvidia-smi`, which fails on a GPU-less build machine. | `nvrtc64_120_0`, `nvrtc-builtins64_12<minor>`, `curand64_10`, `cublas64_12`, `cublasLt64_12` (+ `cudart64_12`) |
| **ONNX Runtime** (`ort/cuda`, `onnx-cuda`) | `ort-sys 2.0.0-rc.10` downloads the prebuilt ONNX Runtime 1.22.0 `cu12` archive. | `onnxruntime_providers_cuda`, `onnxruntime_providers_shared`, `cudart64_12`, `cublas64_12`, `cublasLt64_12`, `cufft64_11`, `cudnn64_9` (+ `cudnn_graph64_9`, `cudnn_ops64_9` and the other `cudnn*64_9`), and `DirectML.dll` for the static ORT Windows artifact |
| **Python** | None. The CUDA profile installs `torch==2.7.1+cu126` which bundles its own CUDA 12.6 runtime and cuDNN. | NVIDIA driver ≥ 560.76. See [PYTHON_RUNTIME.md](PYTHON_RUNTIME.md). |

## Caveats and unknowns (be explicit)
* **The script has never been run.** Every hash, path and file name above comes from inspecting the ort 1.22.0 `cu12` archive and the crate sources on macOS, not from a Windows build.
* **Installer layout is unconfirmed.** `tauri.cuda.conf.json` maps `"cuda-dlls/*.dll": "./"`; according to the tauri-utils source this places the DLLs next to the exe, but it has not been checked against a real installer. `Assert-InstallerContains` checks the installer contents only if 7-Zip is installed.
* **Redistribution:** the NVIDIA DLLs are copied at build time from your installation into `src-tauri\cuda-dlls\` (git-ignored, never committed). Check the CUDA Toolkit EULA (Attachment A) and the cuDNN licence before distributing the installer.
* **Blackwell (RTX 50, sm_120):** the Python profile (`cu126`) does not cover it; whether the Rust CUDA 12 build covers it depends on the nvcc version and `-ComputeCap`/`-CudaArchitectures` you pass. Not tested.
* llama.cpp GPU offload is reported from a device-memory measurement after load (`LoadReport.gpu_offload_verified`); it has not been exercised on real hardware. Candle, ONNX and Python report offload as "could not be verified".

## How the app decides CUDA is usable
Probing runs at start-up and is shown on **Engine → This PC** and per runtime ("Unavailable backends"):
1. `nvcuda.dll` loads and `cuInit` succeeds → driver CUDA version and each device's name / compute capability / memory are read.
2. The driver must support CUDA ≥ 12 and a device must be compute ≥ 5.0.
3. Each adapter adds its own check: llama.cpp must see a CUDA device through ggml; Candle creates `Device::new_cuda(0)`; ONNX Runtime must have the provider built in *and* register it; Python runs a real GPU matmul self-test (not just `torch.cuda.is_available()`).
4. `CudaInfo` also reports `cudnn` status and `dll_search_notes` (which directories were registered, failures from `AddDllDirectory`); the Engine page shows both.

If any step fails the backend is listed as unavailable with the reason. It is never silently replaced by the CPU unless the user enabled **Allow CPU fallback**, and a fallback is labelled in the load report together with its reason.

## After building
Run `scripts\diagnose.ps1` on the target PC and work through [WINDOWS_VALIDATION_CHECKLIST.md](WINDOWS_VALIDATION_CHECKLIST.md). None of it has been done yet.
