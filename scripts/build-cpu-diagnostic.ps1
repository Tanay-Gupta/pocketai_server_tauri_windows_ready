<#
.SYNOPSIS
  Build a diagnostic CPU installer with persistent frontend/Rust logs and DevTools.
#>
[CmdletBinding()]
param([switch]$SkipTests)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-RepoRoot
Set-Location $root

Write-BuildProfile 'CPU diagnostic (DevTools enabled only for this build)' '--no-default-features --features diagnostic' `
    @('CARGO_TARGET_DIR', 'LIBCLANG_PATH', 'VULKAN_SDK', 'CUDA_PATH')
if ($env:CUDA_PATH) { Write-Host 'note  CUDA_PATH is set but is not used by this profile.' -ForegroundColor Yellow }

Assert-MsvcToolchain
Assert-Rust
Assert-CMake
Assert-LibClang
Assert-Node
Assert-Tool 'npm' 'Install Node.js.'
Invoke-Checked 'npm' @('ci')

$ortFeatures = (& cargo tree --locked --no-default-features --features diagnostic -p pocketai-server -e features -i ort-sys 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0) { Fail "Could not inspect diagnostic ONNX Runtime features:`n$ortFeatures" }
if ($ortFeatures -notmatch 'ort feature "load-dynamic"') { Fail 'Diagnostic CPU build must load the explicitly packaged ONNX Runtime dynamically.' }
foreach ($forbidden in @('copy-dylibs', 'download-binaries', 'directml', 'cuda', 'vulkan')) {
    if ($ortFeatures -match "feature `"$forbidden`"") { Fail "Diagnostic CPU feature graph unexpectedly enables $forbidden.`n$ortFeatures" }
}
$tauriFeatures = (& cargo tree --locked --no-default-features --features diagnostic -p pocketai-server -e features -i tauri 2>&1) -join "`n"
if ($LASTEXITCODE -ne 0 -or $tauriFeatures -notmatch 'tauri feature "devtools"') { Fail "Diagnostic build must include Tauri's devtools feature:`n$tauriFeatures" }

& (Join-Path $PSScriptRoot 'prepare-onnxruntime-cpu.ps1')
if (-not $SkipTests) {
    Invoke-Checked 'npm' @('test')
    Invoke-Checked 'cargo' @('test', '--locked', '--workspace', '--no-default-features')
    $oldOrtDll = $env:POCKETAI_ORT_DLL
    $env:POCKETAI_ORT_DLL = Join-Path $root 'src-tauri\onnxruntime-cpu\onnxruntime.dll'
    try { Invoke-Checked 'cargo' @('test', '--locked', '-p', 'runtime-onnx', '--no-default-features', '--features', 'cpu-dynamic') }
    finally { $env:POCKETAI_ORT_DLL = $oldOrtDll }
    Invoke-Checked 'cargo' @('test', '--locked', '-p', 'pocketai-server', '--no-default-features', '--features', 'diagnostic')
}

Clear-OldBundles $root
$oldDiagnosticEnv = $env:POCKETAI_DIAGNOSTIC
$env:POCKETAI_DIAGNOSTIC = '1'
try { Invoke-Checked 'npx' @('tauri', 'build', '--features', 'diagnostic', '--config', 'src-tauri/tauri.cpu.conf.json', '--', '--locked', '--no-default-features') }
finally { $env:POCKETAI_DIAGNOSTIC = $oldDiagnosticEnv }
Assert-Installers $root
Assert-FrontendAssets $root
Assert-InstallerContains $root @('onnxruntime.dll', 'onnxruntime_providers_shared.dll') -RequireInspector -MustNotContain @('DirectML.dll', 'onnxruntime_providers_cuda.dll', 'cudart64_12.dll', 'vulkan-1.dll')
Write-Host 'Diagnostic installer enables DevTools; logs are written to %LOCALAPPDATA%\app.pocketaiserver.windows\logs\pocketai.log.' -ForegroundColor Green
Write-Host 'Run the installer, launch PocketAI Server, and capture DevTools console plus pocketai.log before closing it.'
