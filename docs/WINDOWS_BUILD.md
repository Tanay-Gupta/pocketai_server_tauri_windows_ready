# Windows build

The CPU build script and NSIS packaging path have been run on Windows. App launch on a clean machine, GGUF inference, and application-level model inference remain unverified; see [WINDOWS_VALIDATION_CHECKLIST.md](WINDOWS_VALIDATION_CHECKLIST.md).

## Prerequisites
| Need | Version / note | Required for |
|---|---|---|
| Windows | 10 22H2+ or 11, x64 | all |
| Visual Studio 2022 Build Tools | "Desktop development with C++": MSVC x64 toolset + Windows 10/11 SDK | all |
| Rust | stable, `rustup default stable-x86_64-pc-windows-msvc` (MSRV 1.85) | all |
| CMake | **≥ 3.24** | llama.cpp (native build) |
| LLVM / clang | `libclang.dll`; set `LIBCLANG_PATH` to its `bin` | bindgen (llama.cpp) |
| Node.js | `.nvmrc` = 26 (CI uses 26); `package.json` `engines.node >= 26`. The macOS dev box ran 24.15.0 / npm 11.12.1 (engine warning expected); **Node 26 has not been tested locally** | frontend |
| WebView2 runtime | preinstalled on Win 11; the installer embeds the bootstrapper | running the app |
| Vulkan SDK (`glslc`, headers; `VULKAN_SDK` set) | only for builds that include llama.cpp Vulkan (standard, CUDA) — **not** the CPU build | standard / CUDA |
| CUDA Toolkit 12.x + cuDNN 9 | only for the CUDA build, see [CUDA_BUILD.md](CUDA_BUILD.md) | CUDA |
| Python 3.10–3.12 | only to run the optional Python runtime and `test_worker.py` | optional |

`Cargo.lock` is committed. Always build with `--locked`.

## Build editions
| Edition | Script | What is compiled in |
|---|---|---|
| Standard | `scripts\build-standard.ps1` | llama.cpp (CPU + Vulkan), ONNX Runtime (CPU + DirectML), Candle (CPU) |
| CPU-only | `scripts\build-cpu.ps1` | llama.cpp (CPU), ONNX Runtime (CPU), Candle (CPU). No Vulkan SDK needed |
| CUDA | `scripts\build-cuda.ps1` | Standard + llama.cpp CUDA + ONNX CUDA EP + Candle CUDA |

Each script prints the build profile, verifies the toolchain and stops with a specific message. `build-cuda.ps1` is a complete, fail-hard CUDA build (see [CUDA_BUILD.md](CUDA_BUILD.md) for exactly what it checks). Manual equivalents:

```powershell
npm ci
npm test
cargo test --locked --workspace --no-default-features --exclude pocketai-server   # pure-Rust crates
python crates\runtime-python\python\test_worker.py

# Standard
npx tauri build -- --locked
# CPU-only (prefer scripts\build-cpu.ps1, which prepares and tests the runtime DLLs)
npx tauri build --features cpu -c src-tauri/tauri.cpu.conf.json -- --locked --no-default-features
# CUDA (see CUDA_BUILD.md; DLLs must be in src-tauri\cuda-dlls first)
$env:CUDA_COMPUTE_CAP = "86"
npx tauri build --features cuda -c src-tauri/tauri.cuda.conf.json -- --locked
```

Cargo features of `pocketai-server`: `default = [llamacpp, onnx, candle]`, `cpu`, `llamacpp-cpu`, `onnx-cpu`, `llamacpp-cuda`, `onnx-cuda`, `candle-cuda`, `cuda`.

Installers: `target\release\bundle\nsis\*.exe` and `target\release\bundle\msi\*.msi`. Each script clears the old bundles first and fails if no installer exists afterwards.

**ONNX Runtime packaging.**
* The CPU edition loads the pinned Microsoft.ML.OnnxRuntime 1.22.0 CPU package dynamically and includes `onnxruntime.dll` plus `onnxruntime_providers_shared.dll` under the Tauri resource directory. `scripts\build-cpu.ps1` verifies their hashes, runs a CPU graph proof, and checks the NSIS installer payload.
* Standard/CUDA editions still use the `ort-sys` static ONNX Runtime package; the downloaded Windows archive has no `onnxruntime.dll` and stages provider DLLs separately.
* **CUDA installer:** `build-cuda.ps1` bundles 13 DLLs (list and checks in [CUDA_BUILD.md](CUDA_BUILD.md)), including `DirectML.dll`.
* The CPU profile excludes DirectML, CUDA and Vulkan providers. The standard profile still uses the static `ort-sys` artifact and its Windows link behavior; that edition's clean-machine DirectML resolution remains unverified.
* llama.cpp is statically linked in the standard/CPU builds; in the CUDA build it links the CUDA runtime dynamically.

## Diagnostics
`scripts\diagnose.ps1` is read-only: `nvidia-smi`; CUDA/cuDNN/ONNX/DirectML/Vulkan DLL probing via `LoadLibraryExW` with `AddDllDirectory` and `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (not a simple PATH search); `vulkaninfo` if present; Python venv `torch.cuda` status. Reports the exact resolved DLL path on success, or the Win32 error code and human reason on failure.

## Inference test commands (after the app is running, default port 11434)
```powershell
$key = "<access key shown in Server page>"
curl http://127.0.0.1:11434/health
curl -H "Authorization: Bearer $key" http://127.0.0.1:11434/v1/models
curl -H "Authorization: Bearer $key" -H "Content-Type: application/json" `
  -d '{\"model\":\"<loaded model id>\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"stream\":false}' `
  http://127.0.0.1:11434/v1/chat/completions
curl -H "Authorization: Bearer $key" -H "Content-Type: application/json" `
  -d '{\"model\":\"<embedding model id>\",\"input\":\"hello\"}' http://127.0.0.1:11434/v1/embeddings
```
Then check **Engine → Active** for the *actual* backend/device and notes. Record results in the validation checklist.

## Backend status ladder
The Engine page shows a six-step ladder per backend:
1. **Implemented** — adapter code exists in this build.
2. **Compiled** — the feature flag was enabled at build time.
3. **Deps detected** — required DLLs (or Python packages) found and loaded successfully.
4. **Initialized** — runtime initialised without error (e.g. `Device::new_cuda(0)`, ORT session, Python `hello`).
5. **Inference tested** — a real model ran end-to-end and produced output. **Never set without evidence.**
6. **Architecture verified** — a named model's architecture is in the adapter's `VERIFIED_*` list. **Never set without evidence.**

Steps 5 and 6 remain false until Windows validation; see `docs/WINDOWS_VALIDATION_CHECKLIST.md`.

## Known build limitations
* **Nothing has run on Windows**, including every `scripts\*.ps1` (they were only parse-checked with PowerShell 7 on macOS).
* **Windows-target compile check (compile-only, partial).** The Windows-only code in `src-tauri/src/hardware.rs` (`mod win`), `crates/pocketai-core/src/cuda_dirs.rs` and `src-tauri/src/platform.rs` was type-checked with `cargo check --target x86_64-pc-windows-msvc` in an isolated scratch workspace outside this repo (`#[path]` includes of the real files). That found and fixed real errors (e.g. `FreeLibrary` lives in `Foundation`, DXCore property signatures). It is **not a Windows build**: it covers those files only, links nothing, and this scratch workspace is not part of the ZIP. The whole `pocketai-server` crate has not been cross-compiled (`ring`/llama.cpp need a Windows toolchain), and neither has the `#[cfg(windows)]` Job-Object code in `crates/runtime-python`.
* The DXCore interface GUID used for NPU detection is a hand-written constant and is **unverified**; it only affects NPU detection.
* llama.cpp native compile: the adapter (`crates/runtime-llamacpp/src/engine.rs`) was type-checked against `llama-cpp-2 0.1.161` on macOS with a temporary CMake (`cargo check -p runtime-llamacpp --no-default-features --features native` and `cargo check -p pocketai-server --no-default-features --features cpu`); that is a type check of the host (macOS) configuration, not a Windows or Vulkan/CUDA build.
* Node 26 is required (`package.json` engines, scripts `Assert-Node`). An `EBADENGINE` warning appears on Node 24 (dev machine only); CI uses Node 26.
* `npm audit` reports advisories in dev-only `vitest`/`tinypool` (fix needs a breaking vitest upgrade); they are not part of the shipped app and are not fixed here.
