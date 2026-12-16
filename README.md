# PocketAI Server for Windows — Tauri 2 + Rust

Multi-format, multi-runtime local AI server. Successor to the Flutter Windows build.

* `crates/pocketai-core` — model/task/format types, runtime contract, router, HF analysis, downloader, planner, SQLite, migration
* `crates/pocketai-api` — OpenAI-compatible local API + task endpoints
* `crates/pocketai-controller` — authenticated Pocket AI Gateway worker with readiness acknowledgements and local inference relay
* `crates/runtime-*` — llama.cpp, ONNX Runtime, Candle, optional Transformers/Diffusers
* `src-tauri` — desktop host; `src` — React UI (Server · Models · Engine · Chat · Playground · Settings)

Start with `docs/MIGRATION_STATUS.md` (honest status), then `docs/WINDOWS_BUILD.md`. GPU/CUDA: `docs/CUDA_BUILD.md`, `docs/PYTHON_RUNTIME.md`. Test plan: `docs/WINDOWS_VALIDATION_CHECKLIST.md`.

**Nothing has been built or run on Windows or on an NVIDIA GPU yet**, including every `scripts\*.ps1` (parse-checked with PowerShell 7 on macOS only). Every runtime is "implemented, unverified"; `VERIFIED_*` lists are empty and `inference_tested` / `architecture_verified` are false everywhere. macOS results (this session): 107 Rust tests in the workspace crates (core 98, api 4, controller 5) + 17 in `pocketai-server` (lib), 25 frontend tests, 7 Python worker-protocol tests, frontend typecheck/build. Details and open risks: `docs/MIGRATION_STATUS.md`.

**Editions** (see `docs/WINDOWS_BUILD.md`): `scripts\build-cpu.ps1` (CPU only, no Vulkan SDK), `scripts\build-standard.ps1` (CPU + Vulkan + DirectML), `scripts\build-cuda.ps1` (fail-hard CUDA 12 build; needs cuDNN 9, see `docs/CUDA_BUILD.md`). Installers land in `target\release\bundle\nsis\*.exe` and `target\release\bundle\msi\*.msi`. **There is no `onnxruntime.dll`** (ONNX Runtime is static); the ONNX files are `DirectML.dll`, `onnxruntime_providers_cuda.dll`, `onnxruntime_providers_shared.dll`. The standard/CPU installers do not bundle `DirectML.dll` although the exe imports it: first-launch check on a clean Windows PC.

**Backend.** First run starts on **Automatic** with the CPU as the fallback choice (`auto_backend: true`, `backend: Cpu`, written only when no engine setting exists). Automatic picks the best backend each runtime can really use and shows why; an explicit unsupported choice fails with a reason (no silent CPU unless *Allow CPU fallback* is on). Diagnostics: `scripts\diagnose.ps1`; logs: `%APPDATA%\PocketAI Server (Tauri)\logs\` (daily files named `pocketai.log.<date>`).

**Gateway credentials.** The worker device token (`pn_dev_`) and developer API key (`pn_sk_`) live in separate Windows Credential Manager entries. An administrator provisions them with `scripts\provision-device.ps1`; the utility prompts for ADMIN_SECRET at runtime and is excluded from the Windows installer. The old Flutter admin key is compromised and must be rotated server-side.

**Flutter migration.** The old app's data path `%APPDATA%\Miraidyo\PocketAI Server` is **unverified** (assumed; the original Flutter ZIP was not available). Migration only reads that data.

**Server connection.** Hosting distinguishes device setup, model readiness, and the outbound gateway worker. The external base URL is `https://api.pocketaiserver.app/v1`; Developer Access can reveal or copy the developer key on request. Device tokens and the internal worker URL stay native-only. The local HTTP API is kept under Advanced settings (see `docs/CONTROLLER_INTEGRATION.md`).
