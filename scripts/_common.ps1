# Shared helpers for the build/diagnose scripts. Dot-source this file.
Set-StrictMode -Version Latest

function Fail([string]$Message) { Write-Host "ERROR: $Message" -ForegroundColor Red; exit 1 }
function Ok([string]$Message)   { Write-Host "  ok  $Message" -ForegroundColor Green }
function Warn([string]$Message) { Write-Host "warn  $Message" -ForegroundColor Yellow }

function Get-RepoRoot { return (Resolve-Path (Join-Path $PSScriptRoot '..')).Path }

function Assert-Tool([string]$Name, [string]$Hint) {
    $c = Get-Command $Name -ErrorAction SilentlyContinue
    if (-not $c) { Fail "$Name not found on PATH. $Hint" }
    Ok "$Name -> $($c.Source)"
}

function Assert-CMake([version]$Min = [version]'3.24') {
    Assert-Tool 'cmake' 'Install CMake >= 3.24 (https://cmake.org/download/) and add it to PATH.'
    $line = (& cmake --version | Select-Object -First 1)
    $v = [version](($line -replace '[^0-9.]', '').Trim('.'))
    if ($v -lt $Min) { Fail "CMake $v is older than $Min." }
    Ok "CMake $v"
}

function Assert-MsvcToolchain {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { Fail 'vswhere.exe not found. Install Visual Studio 2022 Build Tools (Desktop development with C++).' }
    $vs = & $vswhere -latest -products * -version '[17.0,)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { Fail 'No Visual Studio 2022 installation with the MSVC x64 toolset (VC.Tools.x86.x64).' }
    Ok "Visual Studio: $vs"
    $sdk = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\Include" -Directory -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    if (-not $sdk) { Fail 'Windows 10/11 SDK not found (install it with the VS Build Tools).' }
    Ok "Windows SDK $($sdk.Name)"
}

function Assert-Rust {
    Assert-Tool 'rustc' 'Install Rust via https://rustup.rs'
    $host_line = (& rustc -vV | Select-String '^host:').ToString()
    $triple = $host_line.Split(' ')[1]
    if ($triple -ne 'x86_64-pc-windows-msvc') { Fail "Rust host is $triple. Run: rustup default stable-x86_64-pc-windows-msvc" }
    Ok "Rust host $triple"
}

function Assert-LibClang {
    $dir = $null
    foreach ($d in @($env:LIBCLANG_PATH, "$env:ProgramFiles\LLVM\bin")) {
        if ($d -and (Test-Path (Join-Path $d 'libclang.dll'))) { $dir = $d; break }
    }
    if (-not $dir) { Fail 'libclang.dll not found. Install LLVM (https://releases.llvm.org) and set LIBCLANG_PATH to its bin directory.' }
    $env:LIBCLANG_PATH = $dir
    Ok "LIBCLANG_PATH=$dir"
}

function Assert-Node {
    Assert-Tool 'node' 'Install Node.js >= 26 (https://nodejs.org/). The .nvmrc pins 26; use nvm or fnm to switch.'
    $v = (& node -v).TrimStart('v')
    $major = [int]($v.Split('.')[0])
    if ($major -lt 26) { Fail "Node $v is too old. Node 26 is required (see .nvmrc and docs/WINDOWS_BUILD.md). Current: $v" }
    Ok "Node $v"
}

function Assert-FrontendAssets([string]$Root) {
    $dist = Join-Path $Root 'dist'
    $index = Join-Path $dist 'index.html'
    if (-not (Test-Path -LiteralPath $index -PathType Leaf)) { Fail "Vite output is missing: $index" }
    $html = Get-Content -LiteralPath $index -Raw
    if ($html -match '/src/main\.tsx') { Fail 'dist/index.html still references the Vite development entry /src/main.tsx.' }
    $references = [regex]::Matches($html, '(?:src|href)="(/[^"#?]+)"')
    if ($references.Count -eq 0) { Fail 'dist/index.html has no packaged script or stylesheet references.' }
    foreach ($match in $references) {
        $relative = $match.Groups[1].Value.TrimStart('/') -replace '/', [System.IO.Path]::DirectorySeparatorChar
        $asset = Join-Path $dist $relative
        if (-not (Test-Path -LiteralPath $asset -PathType Leaf)) { Fail "Frontend asset referenced by dist/index.html is missing: $asset" }
        Write-Host "  ok  frontend asset: $relative"
    }
    foreach ($required in @('startup-diagnostics.js', 'assets')) {
        if (-not (Test-Path -LiteralPath (Join-Path $dist $required))) { Fail "Required frontend build output is missing: $required" }
    }
    Write-Host '  ok  production frontend assets are present for Tauri embedding' -ForegroundColor Green
}

# Directory holding cudart64_*.dll / cublas64_*.dll for the installed toolkit (12.x: bin, 13.x: bin\x64).
function Get-CudaBin {
    if (-not $env:CUDA_PATH) { return $null }
    foreach ($c in @((Join-Path $env:CUDA_PATH 'bin'), (Join-Path $env:CUDA_PATH 'bin\x64'))) {
        if (Test-Path (Join-Path $c 'nvcc.exe')) { return $c }
    }
    return $null
}

function Invoke-Checked([string]$Exe, [string[]]$ArgList) {
    Write-Host "> $Exe $($ArgList -join ' ')" -ForegroundColor Cyan
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) { Fail "$Exe exited with code $LASTEXITCODE" }
}

# ---------------------------------------------------------------------------------------------
# Build-script helpers shared by build-cpu / build-standard / build-cuda.
# ---------------------------------------------------------------------------------------------

function Write-BuildProfile([string]$Name, [string]$CargoFeatures, [string[]]$EnvNames) {
    Write-Host ''
    Write-Host "=== Build profile: $Name ===" -ForegroundColor Cyan
    Write-Host "  cargo features : $CargoFeatures"
    foreach ($n in $EnvNames) {
        $v = [Environment]::GetEnvironmentVariable($n)
        $shown = if ($v) { $v } else { '(not set)' }
        Write-Host ("  {0,-24} {1}" -f $n, $shown)
    }
    Write-Host ''
}

# $true when the file is a PE image for x64 (IMAGE_FILE_MACHINE_AMD64 = 0x8664). Reads headers only.
function Test-PeX64([string]$Path) {
    try {
        $fs = [System.IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
        try {
            if ($fs.Length -lt 0x100) { return $false }
            $br = New-Object System.IO.BinaryReader($fs)
            if ($br.ReadUInt16() -ne 0x5A4D) { return $false }          # 'MZ'
            $fs.Seek(0x3C, 'Begin') | Out-Null
            $peOff = $br.ReadUInt32()
            if ($peOff -gt ($fs.Length - 6)) { return $false }
            $fs.Seek($peOff, 'Begin') | Out-Null
            if ($br.ReadUInt32() -ne 0x00004550) { return $false }      # 'PE\0\0'
            return ($br.ReadUInt16() -eq 0x8664)
        } finally { $fs.Dispose() }
    } catch { return $false }
}

# The ort `copy-dylibs` feature tries a symlink first, so a file in target\release may be a link.
# Returns the path of the real file (or the input path when it is not a link).
function Resolve-RealFile([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force
    if ($item.LinkType) {
        $t = $item.ResolveLinkTarget($true)
        if ($t) { return $t.FullName }
    }
    return $item.FullName
}

# Hard requirement: the file exists, is a real x64 PE image and is at least $MinBytes large.
# $Expected describes where it should have come from, so the error names both file and location.
function Assert-DllFile([string]$Path, [string]$Label, [string]$Expected, [long]$MinBytes = 1024) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { Fail "$Label is missing: $Path`n  expected source: $Expected" }
    $real = Resolve-RealFile $Path
    $len = (Get-Item -LiteralPath $real).Length
    if ($len -lt $MinBytes) { Fail "$Label is too small ($len bytes, expected >= $MinBytes): $real`n  expected source: $Expected" }
    if (-not (Test-PeX64 $real)) { Fail "$Label is not a valid x64 PE image (wrong architecture or corrupt): $real`n  expected source: $Expected" }
}

# Same rules as crates/pocketai-core/src/cuda_dirs.rs: <root>\bin and <root>\bin\12*, absolute local roots only.
# Returns existing directories, priority order: CUDNN_PATH first, then %ProgramFiles%\NVIDIA\CUDNN\<version>.
function Resolve-CudnnDirs([string]$CudnnPath) {
    $roots = [System.Collections.Generic.List[string]]::new()
    if ($CudnnPath) {
        if ($CudnnPath.StartsWith('\\') -or $CudnnPath.StartsWith('//')) { Fail "CUDNN_PATH '$CudnnPath' is a network path; use a local absolute path." }
        if (-not [System.IO.Path]::IsPathRooted($CudnnPath) -or $CudnnPath -notmatch '^[A-Za-z]:[\\/]') { Fail "CUDNN_PATH '$CudnnPath' is not an absolute path (use e.g. C:\Program Files\NVIDIA\CUDNN\v9.x)." }
        if ($CudnnPath -match '(^|[\\/])\.\.([\\/]|$)') { Fail "CUDNN_PATH '$CudnnPath' contains '..'." }
        if (-not (Test-Path -LiteralPath $CudnnPath -PathType Container)) { Fail "CUDNN_PATH '$CudnnPath' does not exist or is not a directory." }
        $roots.Add($CudnnPath)
    }
    $pf = $env:ProgramFiles
    if ($pf) {
        $base = Join-Path $pf 'NVIDIA\CUDNN'
        if (Test-Path -LiteralPath $base -PathType Container) {
            Get-ChildItem -LiteralPath $base -Directory | Sort-Object Name | ForEach-Object { $roots.Add($_.FullName) }
        }
    }
    $dirs = [System.Collections.Generic.List[string]]::new()
    foreach ($r in $roots) {
        $bin = Join-Path $r 'bin'
        if (-not (Test-Path -LiteralPath $bin -PathType Container)) { continue }
        $dirs.Add($bin)
        Get-ChildItem -LiteralPath $bin -Directory | Where-Object { $_.Name -like '12*' } | Sort-Object Name | ForEach-Object { $dirs.Add($_.FullName) }
    }
    # case-insensitive de-duplication, like the Rust implementation on Windows
    $seen = @{}
    $out = foreach ($d in $dirs) { $k = $d.TrimEnd('\').ToLowerInvariant(); if (-not $seen.ContainsKey($k)) { $seen[$k] = 1; $d } }
    return @($out)
}

# Removes previous bundle output so a stale installer is never reported as the result of this build.
function Get-TargetDir([string]$Root) {
    if ($env:CARGO_TARGET_DIR) { return $env:CARGO_TARGET_DIR }
    return (Join-Path $Root 'target')
}

function Clear-OldBundles([string]$Root) {
    foreach ($sub in @('nsis', 'msi')) {
        $d = Join-Path (Get-TargetDir $Root) "release\bundle\$sub"
        if (Test-Path -LiteralPath $d) { Get-ChildItem -LiteralPath $d -File | Where-Object { $_.Extension -in '.exe', '.msi' } | Remove-Item -Force }
    }
}

# Fails unless this build produced a non-empty NSIS and/or MSI installer; prints the real paths.
function Assert-Installers([string]$Root) {
    $found = @()
    foreach ($spec in @(@('nsis', '*.exe', 'NSIS'), @('msi', '*.msi', 'MSI '))) {
        $d = Join-Path (Get-TargetDir $Root) "release\bundle\$($spec[0])"
        if (Test-Path -LiteralPath $d) { $found += Get-ChildItem -LiteralPath $d -Filter $spec[1] -File | ForEach-Object { [pscustomobject]@{ Kind = $spec[2]; File = $_ } } }
    }
    if ($found.Count -eq 0) { Fail "tauri build reported success but no installer exists under $(Get-TargetDir $Root)\release\bundle\{nsis,msi}." }
    Write-Host ''
    Write-Host 'Build complete. Installers:' -ForegroundColor Green
    foreach ($f in $found) {
        if ($f.File.Length -le 0) { Fail "Installer is empty: $($f.File.FullName)" }
        Write-Host ("  {0}: {1}  ({2:N1} MB)" -f $f.Kind, $f.File.FullName, ($f.File.Length / 1MB))
    }
}

# Lists the installer payload with 7-Zip (reads NSIS and MSI) and fails when a required file is not inside.
# Without 7-Zip the check cannot run; that is reported plainly rather than treated as a pass.
function Assert-InstallerContains([string]$Root, [string[]]$Names, [switch]$RequireInspector, [string[]]$MustNotContain = @()) {
    $sevenZip = Get-Command 7z -ErrorAction SilentlyContinue
    if (-not $sevenZip) {
        $p = Join-Path $env:ProgramFiles '7-Zip\7z.exe'
        if (Test-Path -LiteralPath $p) { $sevenZip = Get-Item $p }
    }
    if (-not $sevenZip) {
        if ($RequireInspector) { Fail '7-Zip is required to verify that the CPU installer contains its ONNX Runtime DLLs.' }
        Write-Host 'note  installer payload NOT inspected (7-Zip not found). Verify the DLLs after installing; see docs/WINDOWS_VALIDATION_CHECKLIST.md.' -ForegroundColor Yellow
        return
    }
    $exe = if ($sevenZip -is [System.Management.Automation.ApplicationInfo]) { $sevenZip.Source } else { $sevenZip.FullName }
    $bundle = Join-Path (Get-TargetDir $Root) 'release\bundle'
    $installers = @(
        Get-ChildItem -LiteralPath (Join-Path $bundle 'nsis') -Filter '*.exe' -File -ErrorAction SilentlyContinue
        Get-ChildItem -LiteralPath (Join-Path $bundle 'msi') -Filter '*.msi' -File -ErrorAction SilentlyContinue
    )
    foreach ($installer in $installers) {
        $listing = (& $exe l -ba $installer.FullName) -join "`n"
        if ($LASTEXITCODE -ne 0) { Fail "7-Zip could not inspect installer $($installer.Name)." }
        foreach ($n in $Names) {
            if ($listing -notmatch [regex]::Escape($n)) { Fail "Installer $($installer.Name) does not contain $n." }
            Ok "$($installer.Name) contains $n"
        }
        foreach ($n in $MustNotContain) {
            if ($listing -match [regex]::Escape($n)) { Fail "Installer $($installer.Name) unexpectedly contains $n." }
            Ok "$($installer.Name) omits $n"
        }
    }
}
