<#
.SYNOPSIS
  Fetch and stage the pinned CPU-only ONNX Runtime DLLs for the Tauri CPU bundle.
#>
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-RepoRoot

# ort 2.0.0-rc.10 uses ONNX Runtime API 22. Keep this exact 1.22.0 CPU
# NuGet package and hashes in sync with the ORT version expected by the crate.
$version = '1.22.0'
$packageHash = 'D571E63A2329BAACB713F441E65AD75284DE354DB6E1AC435FE4BEBBB417986A'
$files = @(
    @{ Name = 'onnxruntime.dll'; Hash = '579B636403983254346A5C1D80BD28F1519CD1E284CD204F8D4FF41F8D711559'; MinBytes = 1MB },
    @{ Name = 'onnxruntime_providers_shared.dll'; Hash = 'BA00EA1EF846C9B909C7854BC56C51051A20F9773B3E1153DDA118D4B85D0B93'; MinBytes = 4KB }
)

$cache = Join-Path $env:LOCALAPPDATA "PocketAI Server\build-cache\onnxruntime-cpu-$version"
$package = Join-Path $cache "microsoft.ml.onnxruntime.$version.nupkg"
$stage = Join-Path $root 'src-tauri\onnxruntime-cpu'
$extract = Join-Path $env:TEMP ("pocketai-ort-cpu-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $cache | Out-Null

$validCachedPackage = (Test-Path -LiteralPath $package) -and
    ((Get-FileHash -LiteralPath $package -Algorithm SHA256).Hash -eq $packageHash)
if (-not $validCachedPackage) {
    Write-Host "Downloading Microsoft.ML.OnnxRuntime $version CPU package..."
    Invoke-WebRequest -Uri "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$version/microsoft.ml.onnxruntime.$version.nupkg" -OutFile $package -TimeoutSec 120
}
if ((Get-FileHash -LiteralPath $package -Algorithm SHA256).Hash -ne $packageHash) {
    Fail "Microsoft.ML.OnnxRuntime $version package hash mismatch: $package"
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::ExtractToDirectory($package, $extract)
$native = Join-Path $extract 'runtimes\win-x64\native'
New-Item -ItemType Directory -Force -Path $stage | Out-Null
foreach ($file in $files) {
    $source = Join-Path $native $file.Name
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        Fail "CPU ONNX Runtime package is missing $($file.Name): $source"
    }
    $sourceHash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    if ($sourceHash -ne $file.Hash) { Fail "CPU ONNX Runtime DLL hash mismatch: $source" }

    $destination = Join-Path $stage $file.Name
    Copy-Item -LiteralPath $source -Destination $destination -Force
    Assert-DllFile $destination $file.Name "Microsoft.ML.OnnxRuntime $version CPU NuGet package" $file.MinBytes
}

Write-Host "Staged only the CPU ONNX Runtime DLLs in $stage" -ForegroundColor Green
