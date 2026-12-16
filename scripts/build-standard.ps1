<#
.SYNOPSIS
  Standard Windows build: llama.cpp (Vulkan + CPU), ONNX Runtime (DirectML + CPU), Candle (CPU).
  No CUDA toolkit needed. Needs the Vulkan SDK (glslc) for llama.cpp's Vulkan backend.
  NOT verified on a real Windows machine; see docs/WINDOWS_VALIDATION_CHECKLIST.md.

  ONNX Runtime comes from the ort-sys `none` download (statically linked into the exe; there is no
  onnxruntime.dll). The exe imports DirectML.dll. This installer does NOT bundle a DirectML.dll, so the
  import must resolve from System32 (DirectML ships with Windows 10 1903 and later; NOT verified here). If the
  installed app does not start on a clean machine, that is the first thing to check
  (docs/WINDOWS_VALIDATION_CHECKLIST.md). The CUDA installer does bundle DirectML.dll.
#>
[CmdletBinding()]
param([switch]$SkipTests)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-RepoRoot
Set-Location $root

Write-BuildProfile 'Standard (llama.cpp Vulkan + CPU, ONNX Runtime DirectML + CPU, Candle CPU)' '(default features: llamacpp, onnx, candle)' `
    @('VULKAN_SDK', 'LIBCLANG_PATH', 'CARGO_TARGET_DIR', 'CUDA_PATH')
if ($env:CUDA_PATH) { Write-Host 'note  CUDA_PATH is set but is not used by this profile.' -ForegroundColor Yellow }

Write-Host 'Checking prerequisites...'
Assert-MsvcToolchain
Assert-Rust
Assert-CMake
Assert-LibClang
Assert-Node
Assert-Tool 'npm' 'Install Node.js.'
if (-not $env:VULKAN_SDK -or -not (Test-Path (Join-Path $env:VULKAN_SDK 'Bin\glslc.exe'))) {
    Fail 'VULKAN_SDK is not set or glslc.exe is missing. Install the LunarG Vulkan SDK, or use scripts\build-cpu.ps1.'
}
Ok "VULKAN_SDK=$env:VULKAN_SDK"

Invoke-Checked 'npm' @('ci')
if (-not $SkipTests) {
    Invoke-Checked 'npm' @('test')
    Invoke-Checked 'cargo' @('test', '--locked', '--workspace', '--no-default-features', '--exclude', 'pocketai-server')
}
Clear-OldBundles $root
Invoke-Checked 'npx' @('tauri', 'build', '--', '--locked')

Assert-Installers $root
