<#
.SYNOPSIS
  Complete CUDA Windows build: llama.cpp CUDA + Candle CUDA + ONNX Runtime CUDA EP (plus the standard
  Vulkan/DirectML/CPU backends), with every required NVIDIA/ONNX DLL bundled next to the executable.

  This script FAILS (exit 1) if any required DLL is missing, has the wrong architecture, is truncated, or
  does not match the pinned ONNX Runtime provider hash. It never prints a warning and carries on with an
  incomplete package, and it only reports success if an installer exists afterwards.

  Needs the CUDA Toolkit 12.x (NOT 13.x), cuDNN 9 for CUDA 12, CMake >= 3.24, the VS 2022 toolchain,
  LLVM (libclang) and the Vulkan SDK. DLLs are copied at build time into src-tauri\cuda-dlls (git-ignored) and
  bundled via src-tauri\tauri.cuda.conf.json. They are never committed.

  NOT verified on a real Windows machine or against a real GPU (see docs/WINDOWS_VALIDATION_CHECKLIST.md).

.PARAMETER ComputeCap
  Compute capability as digits without the dot ("86" = RTX 30 series incl. RTX 3050, "89" = RTX 40, "75" = RTX 20).
  Used for candle's CUDA kernels (CUDA_COMPUTE_CAP). If omitted it is read from nvidia-smi on this machine;
  if there is no GPU the script stops and asks for the parameter.
.PARAMETER CudaArchitectures
  Optional value for CMAKE_CUDA_ARCHITECTURES (llama.cpp), e.g. "75-real;86-real;89-real". If omitted
  llama.cpp's defaults are used (they include 86-real).
.PARAMETER CudnnPath
  cuDNN 9 root (contains bin\), default $env:CUDNN_PATH. If neither is given the official installer location
  %ProgramFiles%\NVIDIA\CUDNN\<version> is searched. Same rules as the application (docs/CUDA_BUILD.md).
.PARAMETER SkipTests
  Skip `npm test` and the workspace `cargo test` before building.
#>
[CmdletBinding()]
param(
    [string]$ComputeCap,
    [string]$CudaArchitectures,
    [string]$CudnnPath = $env:CUDNN_PATH,
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-RepoRoot
Set-Location $root

# The ONNX Runtime binaries that `ort-sys 2.0.0-rc.10` downloads for the `cuda` feature (feature set `cu12`,
# ONNX Runtime 1.22.0, https://cdn.pyke.io/0/pyke:ort-rs/ms@1.22.0/x86_64-pc-windows-msvc+cu12.tgz,
# archive SHA-256 743380b9...5e55). The two provider DLLs below were extracted from that archive and hashed.
# If Cargo.lock moves to another ort-sys version these values MUST be re-derived (docs/CUDA_BUILD.md).
$ortSysVersion  = '2.0.0-rc.10'
$ortArchiveHash = '743380b97fac97edb2cb0dd656c517b99c5fedd37516da40f696335a3edb5e55'
$ortProviders = @(
    @{ Name = 'onnxruntime_providers_cuda.dll';   Sha256 = 'bfe2b37002764728a188a212d1ac72cdbf073e8b1b2c7f48ba1f82bd11382355'; MinBytes = 100MB },
    @{ Name = 'onnxruntime_providers_shared.dll'; Sha256 = '7cc9c8d28a850e9290d329f06170e5ac25cf87ab3318506bf4d227ba0312bbdd'; MinBytes = 4KB }
)
# DirectML.dll is linked (import library) by every pyke ONNX Runtime build on Windows, so the exe needs it at start-up.
$ortDirectMl = 'DirectML.dll'

Write-BuildProfile 'CUDA (llama.cpp CUDA + Candle CUDA + ONNX Runtime CUDA)' '--features cuda  (llamacpp-cuda, onnx-cuda, candle-cuda; includes Vulkan + DirectML + CPU)' `
    @('CUDA_PATH', 'CUDNN_PATH', 'CUDA_COMPUTE_CAP', 'CMAKE_CUDA_ARCHITECTURES', 'VULKAN_SDK', 'LIBCLANG_PATH', 'CARGO_TARGET_DIR', 'ORT_LIB_LOCATION', 'ORT_SKIP_DOWNLOAD')

Write-Host 'Checking prerequisites...'
Assert-MsvcToolchain
Assert-Rust
Assert-CMake
Assert-LibClang
Assert-Node
Assert-Tool 'npm' 'Install Node.js.'
if (-not $env:VULKAN_SDK -or -not (Test-Path (Join-Path $env:VULKAN_SDK 'Bin\glslc.exe'))) {
    Fail 'VULKAN_SDK is not set or glslc.exe is missing (the CUDA build still includes llama.cpp Vulkan).'
}
if ($env:ORT_LIB_LOCATION -or $env:ORT_SKIP_DOWNLOAD) {
    Fail 'ORT_LIB_LOCATION / ORT_SKIP_DOWNLOAD is set: ort would not use the pinned cu12 binaries this script verifies. Unset them for the CUDA build.'
}

# The hashes above belong to exactly this ort-sys version.
$lock = Get-Content -LiteralPath (Join-Path $root 'Cargo.lock') -Raw
$ortMatch = [regex]::Match($lock, '(?ms)name = "ort-sys"\s+version = "([^"]+)"')
if (-not $ortMatch.Success) { Fail 'ort-sys not found in Cargo.lock.' }
if ($ortMatch.Groups[1].Value -ne $ortSysVersion) { Fail "Cargo.lock pins ort-sys $($ortMatch.Groups[1].Value) but this script is verified for $ortSysVersion. Re-derive the provider hashes (docs/CUDA_BUILD.md) before building." }
Ok "ort-sys $ortSysVersion (cu12 provider hashes apply)"

if (-not $env:CUDA_PATH) { Fail 'CUDA_PATH is not set. Install the CUDA Toolkit 12.x.' }
$cudaBin = Get-CudaBin
if (-not $cudaBin) { Fail "nvcc.exe not found under $env:CUDA_PATH\bin. Reinstall the CUDA Toolkit (compiler component)." }
Ok "CUDA_PATH=$env:CUDA_PATH"
Assert-Tool 'nvcc' "Add $cudaBin to PATH."
$nvccOut = (& nvcc --version) -join "`n"
$nvccMatch = [regex]::Match($nvccOut, 'release (\d+)\.(\d+)')
if (-not $nvccMatch.Success) { Fail "Could not read the CUDA release from 'nvcc --version':`n$nvccOut" }
$cudaMajor = [int]$nvccMatch.Groups[1].Value; $cudaMinor = [int]$nvccMatch.Groups[2].Value
Ok "nvcc release $cudaMajor.$cudaMinor"
if ($cudaMajor -ne 12) { Fail "CUDA $cudaMajor.$cudaMinor found. This build supports CUDA 12.x only: the DLL names (cudart64_12, nvrtc64_120_0, cudnn64_9 for CUDA 12) and the pinned ONNX Runtime cu12 provider are CUDA-12 specific." }

# ---- compute capability for candle's bindgen_cuda (CUDA_COMPUTE_CAP is read at build time)
if (-not $ComputeCap) {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $cap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1)
        if ($LASTEXITCODE -eq 0 -and $cap) { $ComputeCap = ($cap.Trim() -replace '\.', ''); Ok "compute capability from nvidia-smi: $cap" }
    }
}
if (-not $ComputeCap) { Fail 'Could not determine the compute capability. Pass -ComputeCap 86 (RTX 3050) or similar.' }
if ($ComputeCap -notmatch '^\d{2,3}$') { Fail "-ComputeCap must be digits without a dot (e.g. 86), got '$ComputeCap'." }
$env:CUDA_COMPUTE_CAP = $ComputeCap
Ok "CUDA_COMPUTE_CAP=$ComputeCap"
if ($CudaArchitectures) { $env:CMAKE_CUDA_ARCHITECTURES = $CudaArchitectures; Ok "CMAKE_CUDA_ARCHITECTURES=$CudaArchitectures" }

# ---- collect NVIDIA DLLs into src-tauri\cuda-dlls (bundled by tauri.cuda.conf.json)
$dest = Join-Path $root 'src-tauri\cuda-dlls'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Get-ChildItem -LiteralPath $dest -Filter *.dll -ErrorAction SilentlyContinue | Remove-Item -Force

function Copy-Required([string]$Dir, [string]$Name, [string]$Why) {
    $p = Join-Path $Dir $Name
    Assert-DllFile $p $Name "$Dir  ($Why)" 1KB
    Copy-Item -LiteralPath (Resolve-RealFile $p) -Destination (Join-Path $dest $Name) -Force
    Ok "bundled $Name  <- $Dir"
}

# llama.cpp (llama-cpp-sys-2 0.1.161, dynamic): cudart, cublas, cublasLt are load-time imports of the exe.
foreach ($n in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll') { Copy-Required $cudaBin $n 'CUDA 12 Toolkit; required by llama.cpp CUDA, Candle CUDA and the ONNX CUDA provider' }
# Candle (cudarc 0.19.10, dynamic-linking): NVRTC and cuRAND are load-time imports; the exe does not start without them.
Copy-Required $cudaBin 'curand64_10.dll'    'CUDA 12 Toolkit; Candle CUDA'
Copy-Required $cudaBin 'nvrtc64_120_0.dll'  'CUDA 12 Toolkit; Candle CUDA (NVRTC for all CUDA 12.x)'
# NVRTC loads nvrtc-builtins64_12<minor>.dll from its own directory. It must come from the SAME toolkit as the
# compiler, otherwise the first kernel compile fails at run time. Copy exactly the one matching nvcc.
$builtins = "nvrtc-builtins64_12$cudaMinor.dll"
Copy-Required $cudaBin $builtins "must match nvcc $cudaMajor.$cudaMinor; NVRTC loads it at first kernel compile"
$otherBuiltins = Get-ChildItem -LiteralPath $cudaBin -Filter 'nvrtc-builtins64_*.dll' | Where-Object { $_.Name -ne $builtins }
foreach ($o in $otherBuiltins) { Write-Host "note  $($o.Name) exists in $cudaBin but does not match nvcc $cudaMajor.$cudaMinor; it is NOT bundled." -ForegroundColor Yellow }
# ONNX Runtime CUDA provider (cu12): imports cudart, cublas, cublasLt, cuFFT, cuDNN 9.
Copy-Required $cudaBin 'cufft64_11.dll' 'CUDA 12 Toolkit; ONNX Runtime CUDA provider'

# cuDNN 9: same directory rules as the application (CUDNN_PATH\bin, CUDNN_PATH\bin\12.x, %ProgramFiles%\NVIDIA\CUDNN\<ver>).
$cudnnDirs = Resolve-CudnnDirs $CudnnPath
if ($cudnnDirs.Count -eq 0) {
    Fail "cuDNN 9 (CUDA 12 build) not found. Install it from https://developer.nvidia.com/cudnn (default C:\Program Files\NVIDIA\CUDNN\v9.x) or set CUDNN_PATH to its root (the folder that contains bin\). Required by the ONNX Runtime CUDA provider (cudnn64_9.dll)."
}
Write-Host "cuDNN search directories: $($cudnnDirs -join '; ')"
$cudnnMain = $null
foreach ($d in $cudnnDirs) { if (Test-Path -LiteralPath (Join-Path $d 'cudnn64_9.dll')) { $cudnnMain = $d; break } }
if (-not $cudnnMain) { Fail "cudnn64_9.dll not found in any of: $($cudnnDirs -join '; ')" }
# All cudnn*64_9.dll of that one installation (the main DLL loads the sub-libraries lazily).
$cudnnFiles = Get-ChildItem -LiteralPath $cudnnMain -Filter 'cudnn*64_9.dll' -File
foreach ($f in $cudnnFiles) {
    Assert-DllFile $f.FullName $f.Name $cudnnMain 1KB
    Copy-Item -LiteralPath $f.FullName -Destination (Join-Path $dest $f.Name) -Force
    Ok "bundled $($f.Name)  <- $cudnnMain"
}
foreach ($must in 'cudnn64_9.dll', 'cudnn_graph64_9.dll', 'cudnn_ops64_9.dll') {
    if (-not (Test-Path -LiteralPath (Join-Path $dest $must))) { Fail "$must not found in $cudnnMain. This is not a complete cuDNN 9 installation." }
}

# ---- front end first: tauri::generate_context! needs ../dist to exist when pocketai-server is compiled
Invoke-Checked 'npm' @('ci')
if (-not $SkipTests) {
    Invoke-Checked 'npm' @('test')
    Invoke-Checked 'cargo' @('test', '--locked', '--workspace', '--no-default-features', '--exclude', 'pocketai-server')
}
Invoke-Checked 'npm' @('run', 'build')

# ---- Step 1: Rust build. This makes ort-sys download + verify + extract the cu12 archive into
#      %LOCALAPPDATA%\ort.pyke.io\dfbin\x86_64-pc-windows-msvc\<archive sha256>\onnxruntime\lib, and the
#      `copy-dylibs` feature link/copy those DLLs into the cargo profile directory (target\release).
Write-Host 'Step 1: Rust build (downloads the ONNX Runtime cu12 binaries)...'
Clear-OldBundles $root
Invoke-Checked 'cargo' @('build', '--release', '--locked', '--features', 'cuda', '-p', 'pocketai-server')

# ---- Step 2: locate and verify the ONNX Runtime DLLs. The authoritative location is the ort cache directory
#      (its name IS the archive hash); target\release is checked first only because copy-dylibs puts them there.
Write-Host 'Step 2: locating ONNX Runtime provider DLLs...'
$profileDir = Join-Path (Get-TargetDir $root) 'release'
$cacheRoots = @()
if ($env:LOCALAPPDATA) { $cacheRoots += Join-Path $env:LOCALAPPDATA "ort.pyke.io\dfbin\x86_64-pc-windows-msvc\$ortArchiveHash\onnxruntime\lib" }
$searchDirs = @($profileDir, (Join-Path $profileDir 'deps')) + $cacheRoots

function Find-OrtDll([string]$Name) {
    foreach ($d in $searchDirs) {
        $p = Join-Path $d $Name
        if (Test-Path -LiteralPath $p -PathType Leaf) { return $p }
    }
    return $null
}
function Get-Sha256([string]$Path) { return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }

foreach ($prov in $ortProviders) {
    $found = Find-OrtDll $prov.Name
    if (-not $found) {
        Fail ("$($prov.Name) was not found after the Rust build.`n  searched: $($searchDirs -join '; ')`n" +
              "  expected: the ort-sys cu12 download for ONNX Runtime 1.22.0, extracted by ort-sys to $($cacheRoots -join '')`n" +
              "  check:    the build output for 'selected feature set: cu12' (cargo build -vv); if it says 'none' the ort/cuda feature was not enabled.")
    }
    $real = Resolve-RealFile $found
    Assert-DllFile $real $prov.Name $found $prov.MinBytes
    $h = Get-Sha256 $real
    if ($h -ne $prov.Sha256) { Fail "$($prov.Name) at $real has SHA-256 $h, expected $($prov.Sha256) (ONNX Runtime 1.22.0 cu12). The download is corrupt or a different ONNX Runtime build." }
    Copy-Item -LiteralPath $real -Destination (Join-Path $dest $prov.Name) -Force
    Ok "bundled $($prov.Name)  <- $real  (sha256 verified)"
}
$dml = Find-OrtDll $ortDirectMl
if (-not $dml) { Fail "$ortDirectMl was not found after the Rust build. searched: $($searchDirs -join '; '). The exe imports it (ort links DirectML on Windows)." }
$dmlReal = Resolve-RealFile $dml
Assert-DllFile $dmlReal $ortDirectMl $dml 1MB
Copy-Item -LiteralPath $dmlReal -Destination (Join-Path $dest $ortDirectMl) -Force
Ok "bundled $ortDirectMl  <- $dmlReal"
# onnxruntime_providers_tensorrt.dll is also in the archive; TensorRT is not used by this application and is deliberately NOT bundled.
# There is no onnxruntime.dll: ONNX Runtime itself is statically linked into the exe from onnxruntime.lib.

# ---- Step 3: verify the complete set BEFORE packaging
$required = @('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll', 'curand64_10.dll', 'nvrtc64_120_0.dll', $builtins, 'cufft64_11.dll',
              'cudnn64_9.dll', 'cudnn_graph64_9.dll', 'cudnn_ops64_9.dll',
              'onnxruntime_providers_cuda.dll', 'onnxruntime_providers_shared.dll', $ortDirectMl)
$missingFinal = @($required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $dest $_) -PathType Leaf) })
if ($missingFinal.Count -gt 0) { Fail "Incomplete CUDA package; missing from ${dest}: $($missingFinal -join ', ')" }
Get-ChildItem -LiteralPath $dest -Filter *.dll | ForEach-Object { if (-not (Test-PeX64 $_.FullName)) { Fail "$($_.Name) in $dest is not an x64 PE image." } }
Ok "all $($required.Count) required DLLs present in $dest"

# ---- Step 4: Tauri bundle (tauri.cuda.conf.json maps cuda-dlls\*.dll into the install directory, next to the exe)
Write-Host 'Step 4: Tauri bundle...'
Invoke-Checked 'npx' @('tauri', 'build', '--features', 'cuda', '-c', 'src-tauri/tauri.cuda.conf.json', '--', '--locked')

Assert-Installers $root
Assert-InstallerContains $root $required
Write-Host 'Next: install it, run scripts\diagnose.ps1 -AppDir "<install dir>" and work through docs\WINDOWS_VALIDATION_CHECKLIST.md.'
Write-Host 'This script does not prove GPU inference works; backends stay "not inference-tested" until the checklist passes.'
