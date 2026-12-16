# Windows validation checklist

The CPU build script, CPU ONNX runtime graph proof, and NSIS resource inspection have passed on Windows. App launch on a clean machine and real model inference remain unverified. Tick an item only after doing it on a real Windows 10/11 x64 PC and recording the evidence (model, revision, runtime version, backend, device, tok/s, peak RAM/VRAM, log excerpt). Only then move the architecture into the adapter's `VERIFIED_*` list; all of those lists are currently empty.

## Validation status (honest summary)

| Area | Status |
|---|---|
| Windows CPU build (`scripts\build-cpu.ps1`) | passed; NSIS produced |
| CPU NSIS payload (Tauri resources) | passed; required CPU ONNX DLLs included, DirectML/CUDA/Vulkan DLLs absent |
| Other PowerShell scripts (build-standard, build-cuda, diagnose, provision-device-token, provision-device) | **not run** |
| Standard-edition `DirectML.dll` resolution | **not run** |
| Windows-only Rust code (`hardware.rs` `mod win`, `cuda_dirs.rs`, `platform.rs`) | compiled in the Windows CPU Tauri test build; standard/CUDA profiles untested |
| ONNX CPU generated MatMul graph with the packaged 1.22.0 DLL | passed in the CPU runtime test |
| Application launch on a clean machine; GGUF/Candle/Python and real ONNX model inference | **not run** |
| Vulkan / DirectML inference | **not run** |
| CUDA build, CUDA inference, cuDNN loading | **not run** |
| NPU detection (DXCore GUID) | **not run** |
| Flutter → Tauri migration against a real Flutter install | **not run** |
| Controller relay with a provisioned device token | **not run** |
| macOS: frontend typecheck / tests / build, Rust workspace tests, Python protocol tests | run on macOS only; counts in [MIGRATION_STATUS.md](MIGRATION_STATUS.md) |

Machine under test: ______________  GPU/driver: ______________  Build: standard / CUDA / CPU  Commit: ______

## A. Build (standard) — `scripts\build-standard.ps1`
- [ ] Prerequisites check passes (VS 2022 + Windows SDK, CMake ≥ 3.24, LLVM/`LIBCLANG_PATH`, Vulkan SDK, Rust `stable-x86_64-pc-windows-msvc`)
- [ ] `cargo check -p pocketai-server --locked` compiles the Windows-only code (`src-tauri/src/hardware.rs` `mod win`, `platform.rs`) — only a partial compile-only check of those files was done on macOS; the full crate has **never been built on Windows**
- [ ] `cargo test --locked --workspace` passes on Windows
- [ ] `npx tauri build` produces NSIS and MSI installers
- [ ] The standard app **starts on a clean machine**: confirm its static ONNX build's DirectML dependency resolves as expected
- [ ] Installer installs for the current user; app starts; WebView2 present
- [ ] CI workflow `windows.yml` is green (Node 26, `--locked`)

## A2. CI workflow (`.github/workflows/windows.yml`)
A green hosted Windows run proves **neither CUDA nor any GPU inference**; it only shows the CPU/standard editions compile and bundle.
- [ ] `cpu` job (no Vulkan SDK): `scripts/build-cpu.ps1` → uploads `installers-cpu`
- [ ] `standard` job (Vulkan SDK pinned to a commit SHA): `npx tauri build -- --locked` → uploads the standard installers
- [ ] Both jobs pass on Node 26 with `npm ci` (no engine warning)
- [ ] `cuda` job is manual and self-hosted (needs CUDA 12 toolkit + cuDNN 9 + an NVIDIA GPU); never run by hosted runners

## B. Build (CPU-only) — `scripts\build-cpu.ps1`
- [x] Builds without the Vulkan SDK; `scripts\build-cpu.ps1` produces `target\release\bundle\nsis\*.exe` (CPU config targets NSIS because the app's alpha version is not accepted by WiX MSI)
- [x] NSIS payload includes `onnxruntime.dll` and `onnxruntime_providers_shared.dll`, and excludes DirectML/CUDA/Vulkan DLLs
- [ ] Install and launch on a machine without Rust, Node, Visual Studio, or CUDA Toolkit
- [ ] Run a real ONNX model and a CPU GGUF model in the installed app
- [ ] Engine shows only CPU; Vulkan/DirectML/CUDA listed as "compiled out" with reasons
- [ ] Runs on a machine with no GPU

## C. Hardware detection
- [ ] CPU name, cores/threads, RAM correct
- [ ] GPU list and VRAM correct on: NVIDIA ☐  AMD ☐  Intel ☐  CPU-only/VM ☐
- [ ] Vulkan device count matches `vulkaninfo`
- [ ] NVIDIA: driver version, CUDA driver version, device name, compute capability, memory match `nvidia-smi`
- [ ] Missing CUDA DLLs are reported by name; diagnostics list is sensible
- [ ] `physical_core_count` fix: physical cores ≤ logical processors

## D. Standard build — inference
- [ ] llama.cpp CPU: GGUF text generation (`Qwen/Qwen2.5-0.5B-Instruct-GGUF`)
- [ ] llama.cpp Vulkan: same model, GPU layers > 0, device name in load report matches the real GPU
- [ ] llama.cpp embedding (`nomic-embed-text-v1.5-GGUF`)
- [ ] ONNX CPU: embedding, reranking, image classification (reference models in MODEL_COMPATIBILITY.md)
- [ ] ONNX DirectML: loads and runs; **confirm the start-up `provider_registers` probe does not wrongly mark DirectML unavailable** (see MIGRATION_STATUS.md)
- [ ] Candle CPU: SafeTensors `Qwen/Qwen2.5-0.5B-Instruct`
- [ ] "Automatic" backend picks the expected backend and shows its reason
- [ ] Explicit backend that cannot run → load fails with the reason (no silent CPU); with **Allow CPU fallback** on, fallback is labelled
- [ ] Cancel generation; unload; load a second model

## D2. BackendStatus ladder verification (per backend)
Run `scripts\diagnose.ps1` and inspect Engine → This PC → each runtime card:
- [ ] CPU backend ladder: implemented ✓ compiled ✓ deps_detected ✓ initialized ✓; inference_tested and architecture_verified start `false`
- [ ] After a successful GGUF generation: llama.cpp CPU `inference_tested` becomes true for that architecture
- [ ] llama.cpp Vulkan / CUDA: ladder advances correctly when DLLs present and driver supports it
- [ ] Candle CPU: ladder shows deps_detected and initialized once session created
- [ ] ONNX CPU: same; DirectML: `deps_detected` only after `provider_registers` succeeds
- [ ] Python CPU: `initialized` after worker hello; `deps_detected` reflects torch import success
- [ ] Python CUDA: `initialized` only after real GPU kernel self-test passes (not from `is_available()` alone)
- [ ] `missing` field lists exact DLL names (not "CUDA not available")
- [ ] `detail` field contains arch list and compute capability for Python CUDA

## E. CUDA build — `scripts\build-cuda.ps1` (NVIDIA only)
- [ ] CUDA Toolkit 12.x detected (script **fails** on 13); `CUDA_COMPUTE_CAP` set (86 for RTX 30-series); cuDNN 9 complete set found
- [ ] Script reaches `Assert-InstallerContains` and reports all 13 DLLs inside both installers (needs 7-Zip; otherwise it says it could not inspect — then check by hand)
- [ ] `ort-sys` is `2.0.0-rc.10`; provider SHA-256 values match (cuda `bfe2b370…2355`, shared `7cc9c8d2…bbdd`)
- [ ] Installed app has the 13 DLLs next to the exe (`tauri.cuda.conf.json` `"cuda-dlls/*.dll": "./"` unconfirmed)
- [ ] Engine lists CUDA as available on a machine with driver + DLLs
- [ ] llama.cpp CUDA: layers offloaded; VRAM use rises; tok/s recorded vs Vulkan/CPU
- [ ] Candle CUDA: `Device::new_cuda(0)` succeeds; generation runs on GPU
- [ ] ONNX CUDA: provider + shared + cudnn loaded from the install dir; a session really runs on the CUDA EP
- [ ] Without cuDNN / DLLs: CUDA shown unavailable with the exact missing file, nothing crashes
- [ ] `CUDNN_PATH=C:\Program Files\NVIDIA\CUDNN\v9.x` set → after **restarting the app** the Engine page shows cuDNN found and the directory in the search notes
- [ ] NVRTC / `nvrtc-builtins` from different toolkits: confirm the failure mode (the app does not detect this at run time)
- [ ] Engine → Active shows requested vs offloaded layers and "could not be verified" where the runtime can't tell; llama.cpp `gpu_offload_verified` agrees with `nvidia-smi`
- [ ] Old driver (< CUDA 12): CUDA unavailable with "update the driver" reason
- [ ] CUDA build on an AMD/Intel/CPU-only PC: starts, CUDA unavailable, other backends work
- [ ] `scripts\diagnose.ps1` output is accurate

## F. Python runtime
- [ ] CPU profile: install from a Python 3.10–3.12; import validation passes; `installed.json` written
- [ ] CUDA option is disabled on a PC without a working NVIDIA GPU
- [ ] CUDA profile: `torch==2.7.1+cu126` installs; `torch.version.cuda` set; `torch.cuda.is_available()` true on a supported GPU
- [ ] Switching profile recreates the venv
- [ ] Driver < 560.76 → clear warning/reason
- [ ] Blackwell/RTX 50: failure is reported, not hidden
- [ ] Task runs: text generation ☐  embedding ☐  Whisper STT ☐  Diffusers image (`sd-turbo`) ☐
- [ ] Requested CUDA but torch used CPU → error (or labelled fallback when enabled)
- [ ] No DirectML option anywhere in the UI
- [ ] Exit leaves no `python.exe` process

## G. Flutter → Tauri migration (needs a PC with the old Flutter app installed)
- [ ] Old config found at `%APPDATA%\Miraidyo\PocketAI Server\shared_preferences.json` (**path UNVERIFIED — assumed from the Flutter `Runner.rc`; the original Flutter ZIP was never provided**). If it differs, record the real path and fix `migration.rs`
- [ ] `flutter.pocketai_desktop_shell_settings_v1` → `modelsFolder` read; custom folder honoured
- [ ] Missing/invalid folder → warning notice, falls back to default, app still starts
- [ ] Models stay in place (not copied or moved), de-duplicated, not re-downloaded
- [ ] Second launch is a no-op (idempotent); models folder unchanged
- [ ] Single `ModelStore`, created after migration (startup order)
- [ ] Chat history import, if present
- [ ] Windows paths with spaces / non-ASCII / UNC / junctions

## H. Desktop shell
- [ ] Tray hide/restore; single instance; launch at startup (Run key) round-trip
- [ ] LAN toggle + firewall rule add/remove with UAC; the API is not reachable from LAN when LAN is off
- [ ] API bound to loopback unless LAN enabled; access key enforced
- [ ] Exit leaves no listening port and no child processes

## I. Local API and controller
- [ ] `/health`, `/v1/models`, `/v1/chat/completions` (stream + non-stream), `/v1/embeddings` via `curl`
- [ ] Hosting separates gateway worker status from the advanced local HTTP API; no worker URL, admin route, ADMIN_SECRET or device token is shown
- [ ] Developer Access shows the remote base URL and masks the developer API key until explicitly shown or copied
- [ ] Run `scripts\provision-device.ps1` as the target Windows user; confirm exact backend registration, one-time key capture, and separate Credential Manager entries
- [ ] Restart the app, confirm secure device detection, use **Start Server**, and verify `ready` appears only after `ready_ack`
- [ ] Send a real external non-streaming chat completion through the backend and confirm local model output and real usage; do not use simulated output as evidence
- [ ] Stop and restart the worker; confirm `not_ready`, graceful close, and reconnection
- [ ] Invalid credentials show administrator setup guidance and stop retrying
- [ ] No stored credential → **Start Pairing** opens the local administrator guide; **Stop Pairing** closes it without claiming a backend session was cancelled

## J. Model download / import
- [ ] HF URL import, pause/resume, kill-app-resume, hash verification
- [ ] Gated/private model with token
