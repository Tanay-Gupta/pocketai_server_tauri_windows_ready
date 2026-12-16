<#
.SYNOPSIS
  CPU-only Windows build: llama.cpp (CPU), ONNX Runtime (CPU), Candle (CPU).
  No Vulkan SDK, no DirectML provider, no CUDA. ONNX Runtime CPU DLLs are
  loaded dynamically from the packaged Tauri resources.
  Build script tests include a CPU ONNX graph proof and package inspection. A clean-machine app launch and
  real model inference still require the checks in docs/WINDOWS_VALIDATION_CHECKLIST.md.
#>
[CmdletBinding()]
param([switch]$SkipTests, [switch]$InternalTesting)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-RepoRoot
Set-Location $root

if ($InternalTesting) {
    if ([string]::IsNullOrWhiteSpace($env:POCKETAI_TEST_ADMIN_SECRET)) { Fail 'Internal testing requires the owner-provided POCKETAI_TEST_ADMIN_SECRET in this local PowerShell environment. The value is never read back or printed.' }
    $internalAdminSecret = $env:POCKETAI_TEST_ADMIN_SECRET
    Remove-Item Env:POCKETAI_TEST_ADMIN_SECRET -ErrorAction SilentlyContinue
    $env:POCKETAI_ALLOW_INTERNAL_TESTING_RELEASE = '1'
    $cargoFeatures = 'cpu,internal-testing'
    $tauriConfig = 'src-tauri/tauri.internal-testing.conf.json'
    $profile = 'INTERNAL TESTING CPU-only (private build; includes compiled Admin Secret)'
} else {
    $cargoFeatures = 'cpu'
    $tauriConfig = 'src-tauri/tauri.cpu.conf.json'
    $profile = 'CPU-only (no Vulkan, no DirectML, no CUDA)'
}

Write-BuildProfile $profile "--no-default-features --features $cargoFeatures  (llamacpp-cpu, onnx-cpu, candle)" `
    @('CARGO_TARGET_DIR', 'LIBCLANG_PATH', 'VULKAN_SDK', 'CUDA_PATH')
if ($env:CUDA_PATH) { Write-Host 'note  CUDA_PATH is set but is not used by this profile.' -ForegroundColor Yellow }

Write-Host 'Checking prerequisites...'
Assert-MsvcToolchain
Assert-Rust
Assert-CMake
Assert-LibClang
Assert-Node
Assert-Tool 'npm' 'Install Node.js.'

Invoke-Checked 'npm' @('ci')

$ortFeatures = (& cargo tree --locked --no-default-features --features $cargoFeatures -p pocketai-server -e features -i ort-sys 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0) { Fail "Could not inspect the CPU ONNX Runtime feature graph:`n$ortFeatures" }
if ($ortFeatures -notmatch 'ort feature "load-dynamic"') { Fail 'The CPU ONNX profile must load the explicitly packaged ONNX Runtime dynamically.' }
foreach ($forbidden in @('copy-dylibs', 'download-binaries', 'directml', 'cuda', 'vulkan')) {
    if ($ortFeatures -match "feature `"$forbidden`"") { Fail "The CPU ONNX feature graph unexpectedly enables $forbidden.`n$ortFeatures" }
}
$tauriFeatures = (& cargo tree --locked --no-default-features --features $cargoFeatures -p pocketai-server -e features -i tauri 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0) { Fail "Could not inspect CPU Tauri features:`n$tauriFeatures" }
if ($tauriFeatures -match 'tauri feature "devtools"') { Fail 'The production CPU profile must not include Tauri DevTools.' }

& (Join-Path $PSScriptRoot 'prepare-onnxruntime-cpu.ps1')
if (-not $SkipTests) {
    Invoke-Checked 'npm' @('test')
    Invoke-Checked 'cargo' @('test', '--locked', '--workspace', '--no-default-features')
    $oldOrtDll = $env:POCKETAI_ORT_DLL
    $env:POCKETAI_ORT_DLL = Join-Path $root 'src-tauri\onnxruntime-cpu\onnxruntime.dll'
    try { Invoke-Checked 'cargo' @('test', '--locked', '-p', 'runtime-onnx', '--no-default-features', '--features', 'cpu-dynamic') }
    finally { $env:POCKETAI_ORT_DLL = $oldOrtDll }
    if ($InternalTesting) {
        $env:POCKETAI_TEST_ADMIN_SECRET = $internalAdminSecret
        try { Invoke-Checked 'cargo' @('test', '--locked', '-p', 'pocketai-server', '--no-default-features', '--features', $cargoFeatures) }
        finally { Remove-Item Env:POCKETAI_TEST_ADMIN_SECRET -ErrorAction SilentlyContinue }
    } else {
        Invoke-Checked 'cargo' @('test', '--locked', '-p', 'pocketai-server', '--no-default-features', '--features', $cargoFeatures)
    }
}
Clear-OldBundles $root
# Tauri flags (--features) come before `--`; everything after `--` goes to cargo.
# --no-default-features drops Vulkan + DirectML; the `cpu` feature re-adds the CPU adapters.
if ($InternalTesting) {
    Write-Host 'SECURITY: The resulting private installer contains the owner-provided Admin Secret. Do not distribute it publicly.' -ForegroundColor Yellow
}
if ($InternalTesting) {
    $env:POCKETAI_TEST_ADMIN_SECRET = $internalAdminSecret
    try { Invoke-Checked 'npx' @('tauri', 'build', '--features', $cargoFeatures, '--config', $tauriConfig, '--', '--locked', '--no-default-features') }
    finally { Remove-Item Env:POCKETAI_TEST_ADMIN_SECRET -ErrorAction SilentlyContinue }
} else {
    Invoke-Checked 'npx' @('tauri', 'build', '--features', $cargoFeatures, '--config', $tauriConfig, '--', '--locked', '--no-default-features')
}

Assert-Installers $root
Assert-FrontendAssets $root
Assert-InstallerContains $root @('onnxruntime.dll', 'onnxruntime_providers_shared.dll') -RequireInspector -MustNotContain @('DirectML.dll', 'onnxruntime_providers_cuda.dll', 'cudart64_12.dll', 'vulkan-1.dll')
Write-Host 'The CPU installer contains both pinned ONNX Runtime CPU DLLs and no CUDA/Vulkan/DirectML provider DLLs.'
Write-Host 'The synthetic ONNX graph proof does not replace clean-machine launch or real-model validation; see docs\WINDOWS_VALIDATION_CHECKLIST.md.'
