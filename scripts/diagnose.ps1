<#
.SYNOPSIS
  Read-only diagnostics for GPU / CUDA / Vulkan / Python-runtime problems. Changes nothing.
  Paste the output into a bug report.
.PARAMETER AppDir
  Folder containing pocketai-server.exe (searched first for DLLs).
.PARAMETER DataDir
  PocketAI local data folder; runtimes\python\venv is checked for torch/CUDA. Default: %LOCALAPPDATA%\PocketAI Server
#>
[CmdletBinding()]
param(
    [string]$AppDir = (Get-Location).Path,
    [string]$DataDir = (Join-Path $env:LOCALAPPDATA 'PocketAI Server')
)
$ErrorActionPreference = 'Continue'

function Section([string]$t) { Write-Host "`n=== $t ===" -ForegroundColor Cyan }

Section 'OS'
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, OSArchitecture | Format-List

Section 'GPUs (Windows)'
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, AdapterRAM | Format-Table -AutoSize

Section 'nvidia-smi'
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    & nvidia-smi
    & nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
} else { Write-Host 'nvidia-smi not found (no NVIDIA driver, or not on PATH).' }

Section 'CUDA environment'
Write-Host "CUDA_PATH = $env:CUDA_PATH"
Write-Host "CUDNN_PATH = $env:CUDNN_PATH"
$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if ($nvcc) { & nvcc --version } else { Write-Host 'nvcc not found (only needed to BUILD the CUDA edition).' }

Section 'DLL secure load probe (AddDllDirectory + LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)'
# Uses the same mechanism as the app: AddDllDirectory adds the app directory (and CUDA/cuDNN dirs if
# set) to the loader's search order, then LoadLibraryExW with LOAD_LIBRARY_SEARCH_DEFAULT_DIRS performs
# the load. A DLL file existing on disk or in PATH is NOT counted as found — only a successful load counts.
# Standard/CUDA builds use ort-sys's static ONNX Runtime package. The CPU build
# loads its pinned Microsoft CPU package from the Tauri resources directory.
# A PATH search alone is insecure (DLL planting risk) and does not prove the DLL actually loads.
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;
public class DllLoader {
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    public static extern IntPtr AddDllDirectory(string NewDirectory);
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    public static extern IntPtr LoadLibraryExW(string lpFileName, IntPtr hFile, uint dwFlags);
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern bool FreeLibrary(IntPtr hModule);
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    public static extern uint GetModuleFileNameW(IntPtr hModule, StringBuilder lpFilename, uint nSize);
    public static uint GetLastError() { return (uint)Marshal.GetLastWin32Error(); }
}
'@

# LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: searches application dir, Windows system dirs, and AddDllDirectory paths.
$LOAD_LIBRARY_SEARCH_DEFAULT_DIRS = 0x00001000

# Register the same directories as the application (crates/pocketai-core/src/cuda_dirs.rs):
#   CUDA_PATH / CUDA_PATH_V12*  -> <root>\bin, <root>\bin\x64
#   CUDNN_PATH                  -> <root>\bin, <root>\bin\12*
#   %ProgramFiles%\NVIDIA\CUDNN\<version> -> treated like a CUDNN_PATH root
# Roots must be absolute, local (no UNC) and free of '..'. The current directory and PATH are never searched.
function Test-TrustedRoot([string]$Root, [string]$Name) {
    if (-not $Root) { return $false }
    if ($Root.StartsWith('\\') -or $Root.StartsWith('//')) { Write-Host "  ignored ${Name}: network path ($Root)" -ForegroundColor Yellow; return $false }
    if ($Root -notmatch '^[A-Za-z]:[\\/]') { Write-Host "  ignored ${Name}: not an absolute path ($Root)" -ForegroundColor Yellow; return $false }
    if ($Root -match '(^|[\\/])\.\.([\\/]|$)') { Write-Host "  ignored ${Name}: contains '..' ($Root)" -ForegroundColor Yellow; return $false }
    if (-not (Test-Path -LiteralPath $Root -PathType Container)) { Write-Host "  ignored ${Name}: directory does not exist ($Root)" -ForegroundColor Yellow; return $false }
    return $true
}
$registered = @{}
function Add-SearchDir([string]$Dir, [string]$Why) {
    if (-not (Test-Path -LiteralPath $Dir -PathType Container)) { return }
    $k = $Dir.TrimEnd('\').ToLowerInvariant()
    if ($registered.ContainsKey($k)) { return }
    $registered[$k] = 1
    $cookie = [DllLoader]::AddDllDirectory($Dir)
    if ($cookie -eq [IntPtr]::Zero) { Write-Host "  AddDllDirectory FAILED ($([DllLoader]::GetLastError())): $Dir" -ForegroundColor Yellow }
    else { Write-Host "  AddDllDirectory: $Dir   [$Why]" }
}
Add-SearchDir $AppDir 'application directory'
$ortResourceDir = Join-Path $AppDir 'resources\onnxruntime'
Add-SearchDir $ortResourceDir 'packaged CPU ONNX Runtime resources'
foreach ($e in Get-ChildItem Env: | Where-Object { $_.Name -eq 'CUDA_PATH' -or $_.Name -like 'CUDA_PATH_V12*' } | Sort-Object Name) {
    if (Test-TrustedRoot $e.Value $e.Name) { foreach ($sub in 'bin', 'bin\x64') { Add-SearchDir (Join-Path $e.Value $sub) $e.Name } }
}
$cudnnRoots = @()
if ($env:CUDNN_PATH) { if (Test-TrustedRoot $env:CUDNN_PATH 'CUDNN_PATH') { $cudnnRoots += $env:CUDNN_PATH } }
else { Write-Host '  CUDNN_PATH is not set (the official installer location is still searched)' }
if ($env:ProgramFiles -and (Test-Path -LiteralPath (Join-Path $env:ProgramFiles 'NVIDIA\CUDNN'))) {
    $cudnnRoots += (Get-ChildItem -LiteralPath (Join-Path $env:ProgramFiles 'NVIDIA\CUDNN') -Directory | Sort-Object Name | ForEach-Object FullName)
}
foreach ($r in $cudnnRoots) {
    $bin = Join-Path $r 'bin'
    if (-not (Test-Path -LiteralPath $bin -PathType Container)) { Write-Host "  cuDNN root $r has no 'bin' directory" -ForegroundColor Yellow; continue }
    Add-SearchDir $bin 'cuDNN'
    Get-ChildItem -LiteralPath $bin -Directory | Where-Object { $_.Name -like '12*' } | Sort-Object Name | ForEach-Object { Add-SearchDir $_.FullName 'cuDNN' }
}
# Note: the application reads these variables once at start-up. Changing CUDA_PATH/CUDNN_PATH requires restarting it.

$dlls = @('onnxruntime.dll', 'nvcuda.dll', 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll', 'curand64_10.dll', 'cufft64_11.dll',
          'nvrtc64_120_0.dll', 'nvrtc-builtins64_120.dll', 'nvrtc-builtins64_121.dll', 'nvrtc-builtins64_122.dll',
          'nvrtc-builtins64_123.dll', 'nvrtc-builtins64_124.dll', 'nvrtc-builtins64_125.dll', 'nvrtc-builtins64_126.dll',
          'nvrtc-builtins64_127.dll', 'nvrtc-builtins64_128.dll', 'nvrtc-builtins64_129.dll',
          'cudnn64_9.dll', 'cudnn_graph64_9.dll', 'cudnn_ops64_9.dll',
          'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll', 'DirectML.dll', 'vulkan-1.dll')

foreach ($dll in $dlls) {
    $hmod = [DllLoader]::LoadLibraryExW($dll, [IntPtr]::Zero, $LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
    if ($hmod -ne [IntPtr]::Zero) {
        $sb = New-Object System.Text.StringBuilder 1024
        [DllLoader]::GetModuleFileNameW($hmod, $sb, 1024) | Out-Null
        $path = $sb.ToString()
        [DllLoader]::FreeLibrary($hmod) | Out-Null
        Write-Host ("  LOADED   {0,-42} {1}" -f $dll, $path) -ForegroundColor Green
    } else {
        $err = [DllLoader]::GetLastError()
        $msg = switch ($err) {
            2    { "file not found" }
            126  { "not found, or a dependency is missing (err 126)" }
            127  { "found but a required function is missing (version mismatch, err 127)" }
            193  { "found but wrong architecture or corrupt (err 193)" }
            1114 { "found but its init routine failed (err 1114)" }
            default { "Win32 error $err" }
        }
        Write-Host ("  MISSING  {0,-42} {1}" -f $dll, $msg) -ForegroundColor Yellow
    }
}

Section 'Vulkan'
$vk = Get-Command vulkaninfo -ErrorAction SilentlyContinue
if ($vk) { & vulkaninfo --summary } else { Write-Host 'vulkaninfo not found (install the Vulkan SDK/runtime tools to get it); vulkan-1.dll presence is listed above.' }

Section 'PocketAI Python runtime'
$pyRoot = Join-Path $DataDir 'runtimes\python'
$py = Join-Path $pyRoot 'venv\Scripts\python.exe'
if ($py -and (Test-Path $py)) {
    Write-Host "venv python: $py"
    $code = @'
import json, sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out.update(torch=torch.__version__, torch_cuda_build=getattr(torch.version, "cuda", None), cuda_available=bool(torch.cuda.is_available()))
    if torch.cuda.is_available():
        out.update(device=torch.cuda.get_device_name(0), capability="%d.%d" % torch.cuda.get_device_capability(0))
except Exception as e:
    out["torch_error"] = repr(e)
print(json.dumps(out, indent=2))
'@
    & $py -I -c $code
    $inst = Join-Path $pyRoot 'installed.json'
    if (Test-Path $inst) { Write-Host "installed.json:"; Get-Content $inst }
} else { Write-Host "No Python runtime venv found under $DataDir (it is optional; install it from the Engine page)." }

Write-Host "`nDone. Nothing was modified."
