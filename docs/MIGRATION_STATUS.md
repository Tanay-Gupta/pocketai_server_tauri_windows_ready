# Migration status

Honest state of this commit. Dev machine: macOS (arm64). **Nothing has been built or run on Windows, and nothing has run on an NVIDIA GPU.** All `VERIFIED_*` lists in the adapters are empty, `inference_tested` and `architecture_verified` are `false` for every backend, and `docs/WINDOWS_VALIDATION_CHECKLIST.md` is fully unticked.

## Flutter data location: UNVERIFIED

The Flutter app's data folder `%APPDATA%\Miraidyo\PocketAI Server` (file `shared_preferences.json`, key `flutter.pocketai_desktop_shell_settings_v1` → `modelsFolder`) is **assumed** from the Flutter `Runner.rc` company/product strings and from knowledge of how the `shared_preferences` Windows plugin behaves. **The original Flutter ZIP was not provided and no real Flutter install was inspected.** The 24 migration tests prove the Rust logic against synthetic files in temp directories; they do not prove the path or the file format match a real install. First step of checklist section G: confirm the real path on a PC that has the old app, and fix `crates/pocketai-core/src/migration.rs` if it differs.

What the migration is designed to do (tested with temp dirs on macOS only): read the Flutter settings, honour a custom models folder if it exists and is writable, fall back to the default folder with a visible notice if it is missing / on an unavailable drive / not writable, never move, copy, delete or overwrite Flutter data or model files (covered by `startup_never_modifies_flutter_data_or_models`, a byte-level snapshot comparison), be idempotent on repeat launches, and finish **before** the single `ModelStore` is created (`build_state` calls `migration::startup` first; `model_store_uses_imported_directory_after_startup` covers it).

Test caveats: `permission_denied_custom_directory_is_reported` is `#[cfg(unix)]` (skipped on Windows, and it self-skips when run as root). `missing_drive_falls_back_without_creating_anything` uses a real unmounted drive letter only on Windows; on macOS it exercises the "not an absolute path" branch instead, so the unmounted-drive branch itself has not run.

## Feature status matrix
| Feature | Status |
|---|---|
| Frontend (6 sections, Engine page BackendStatus ladder, cuDNN status + search notes, load-report offload lines, Server address field) | Typecheck clean, 25 vitest tests, `vite build` on macOS (Node 24.15.0; engines wants 26, `EBADENGINE` warning) |
| Core logic: router, analysis, GGUF parsing, planner, budget, db, store, backend selection, `cuda_dirs` (19 tests), migration (24 tests) | Tested on macOS: 98 core tests |
| First-run engine settings (`auto_backend: true`, `backend: Cpu`, written only when `engine` setting is absent) | 15 tests (`first_run_tests`) on macOS |
| `BackendStatus` ladder | Types tested on macOS; per-backend values only verifiable on Windows with real hardware |
| `LoadReport` (requested/selected backend, device, fallback + reason, layers requested/offloaded, `gpu_offload_verified`) | Type-checked; llama.cpp measures device memory, Candle/ONNX/Python report "could not be verified". **Never exercised on a GPU** |
| `DllProbe`, `CudnnStatus`, `dll_search_notes` (`LoadLibraryExW` + `AddDllDirectory`) | Windows-only code; partial **compile-only** type check of `hardware.rs`, `cuda_dirs.rs`, `platform.rs` in a scratch workspace (see below). Never run |
| Flutter → Tauri migration | Logic tested with temp dirs on macOS; **real Flutter path/format unverified**; Windows paths untested |
| Local API (`pocketai-api`) | 4 contract tests on macOS |
| Controller protocol (`pocketai-controller`) | 5 protocol tests on macOS; real server never contacted |
| Device-token provisioning (`scripts/provision-device-token.ps1`, `CredWriteW`, target `controller_device_token.PocketAI Server (Windows)`) | Script parse-checked only; 2 Rust tests pin the target name/format to keyring 3.6.3's Windows behaviour. **Not run on Windows** |
| Python worker protocol (incl. CUDA self-test fields) | 7 tests on macOS (Python 3.14, no torch) |
| Python runtime CPU / NVIDIA CUDA profiles | Build-ready, unverified. No torch has been installed or run |
| Python DirectML | **Unsupported** (not implemented, not exposed) |
| `src-tauri` host | `cargo check -p pocketai-server --no-default-features --features cpu` passes on macOS (with a temporary CMake); 17 lib tests pass |
| `#[cfg(windows)]` code | Partial compile-only check only; `runtime-python`'s job-object code was **not** cross-compiled |
| llama.cpp (CPU, Vulkan, CUDA) | Adapter type-checks against `llama-cpp-2 0.1.161` on macOS; Windows/Vulkan/CUDA builds never done. The adapter previously did **not** compile against the locked crate version; fixed in this commit (see below) |
| ONNX Runtime (CPU, DirectML, CUDA) | `cargo check` passes for the `native` and `directml` features on macOS; never run. `onnx-cuda` was not checked here |
| Candle (CPU, CUDA) | `cargo check -p runtime-candle --features native` passes; `cuda` not built (needs the toolkit) |
| PowerShell scripts, CI workflow | PowerShell 7 parse checks on macOS earlier in this work, YAML parsed. **No script has run on Windows; no workflow has run** |
| Vision (mmproj), ONNX detection/segmentation/OCR/audio, OpenVINO, TensorRT, NPU | Unsupported / detected only |
| mistral.rs, Windows ML | Planned |

## Tests that actually ran (macOS arm64, this session)
| Suite | Result |
|---|---|
| `npm ci` (Node 24.15.0 / npm 11.12.1) | 265 packages; `EBADENGINE` warning (needs node >=26); `npm audit`: 3 advisories (1 moderate, 2 critical) in dev-only `vitest`/`tinypool`; fix needs vitest 5 (breaking), not applied |
| `npm run typecheck` | clean |
| `npm test` | 25 / 25 passed |
| `npm run build` | passed |
| `cargo test --workspace --locked --no-default-features --exclude pocketai-server` | core 98 (24 migration, 19 `cuda_dirs`), api 4, controller 5; runtime crates 0 tests — all passed |
| `cargo test -p pocketai-server --lib --locked --no-default-features` | 17 passed (15 first-run + 2 credential-script) |
| `python3 crates/runtime-python/python/test_worker.py` | 7 passed (Python 3.14, no torch) |
| `cargo check -p runtime-candle --features native`, `-p runtime-python`, `-p runtime-onnx --no-default-features --features native`, `-p runtime-onnx --features directml` | passed |
| `cargo check -p runtime-llamacpp --no-default-features --features native`, `cargo check -p pocketai-server --no-default-features --features cpu` | passed with a temporary pip-installed CMake (host macOS config, not Windows) |
| `cargo check -p runtime-llamacpp` default | fails on macOS without CMake/Vulkan (`llama-cpp-sys-2` build script) — environment, not code |
| `cargo check --workspace --locked --no-default-features --tests` | passed (pre-existing dead-code warnings in `platform.rs` on non-Windows) |

**Not re-run in the final session (by instruction):** rustfmt on modified files, PowerShell re-parse of `scripts/*.ps1`, and the Windows-target scratch compile check. Earlier results for those are not claimed as current.

### Windows-target compile check (compile-only, partial; not a Windows build)
Earlier in this work `cargo check --target x86_64-pc-windows-msvc` was run in a scratch workspace outside the repo that pulls in the real `hardware.rs`, `cuda_dirs.rs` and `platform.rs` via `#[path]`. It found and fixed real errors (`FreeLibrary` is in `Foundation`; DXCore property signatures). It covers those three files only, links nothing, and was not re-run for the final package. The full `pocketai-server` crate cannot be cross-checked on macOS (`ring` needs the MSVC sysroot).

## Changes in this commit
* **First-run backend:** `EngineSettings::first_run()` / `ensure_first_run_engine_settings()` (`src-tauri/src/state.rs`), called from `build_state`.
* **CUDA/cuDNN search:** `crates/pocketai-core/src/cuda_dirs.rs` single rule set; `CudaInfo.cudnn` and `dll_search_notes`; `hardware.rs` `win` module rewritten (`AddDllDirectory` with failure reporting, registered once per process); pre-existing Windows compile errors fixed.
* **Scripts:** `build-cuda.ps1` rewritten as a fail-hard complete build; `build-cpu.ps1` / `build-standard.ps1` print the profile, clear old bundles, assert installers; `diagnose.ps1` uses the same cuDNN rules and no longer expects `onnxruntime.dll`; new `provision-device-token.ps1`; many helpers in `_common.ps1`.
* **Load reporting:** `LoadReport` gained `fallback_reason`, `layers_requested`, `layers_offloaded`, `gpu_offload_verified`; adapters fill them; Engine page shows them.
* **llama.cpp adapter fixed for `llama-cpp-2 0.1.161`:** it used removed APIs (`str_to_token`, `AddBos`, `Special`, `is_eog_token`, `token_to_bytes`) and lacked `backend_status` and the `common` feature (for `json_schema_to_grammar`). Now uses `vocab().tokenize / is_eog / token_to_piece`, sets `backend_status`, and enables the `common` feature (already part of the crate's defaults; it only exposes the grammar helper). `Cargo.lock` was not regenerated. **Only type-checked; tokenisation/detokenisation behaviour is untested.**
* **Migration:** one added test, `startup_never_modifies_flutter_data_or_models`.
* **CI:** separate CPU job (`installers-cpu`, no Vulkan SDK); Vulkan action pinned to a commit SHA; header comment that hosted runs prove neither CUDA nor GPU inference.
* **Docs:** all listed docs aligned with the script behaviour.

## Bugs found and fixed (cumulative)
* Migration only checked the default directory; it now reads the Flutter `modelsFolder` setting.
* `ModelStore` was created before migration ran.
* `physical_core_count` was a wrong call.
* Python `kind_to_err` hardcoded CUDA; Python install was CPU-only with no validation.
* Candle `unload` held a `std::sync::MutexGuard` across `.await`.
* ONNX `provider_registers` did not compile in a CPU-only ONNX build.
* `RuntimeCapabilities` literals in `runtime-python` and `runtime-llamacpp` were missing `backend_status`.
* llama.cpp adapter used APIs removed in `llama-cpp-2 0.1.161`.
* Windows compile errors in `hardware.rs` (`FreeLibrary` module, DXCore signatures).
* Credential provisioning docs used `cmdkey`/PasswordVault, which the app cannot read.

## Known blockers / open risks
* **No Windows or CUDA verification of any kind**, including every `.ps1` script.
* **DirectML.dll on standard/CPU installers.** The exe imports `DirectML.dll` (ort links it on Windows) but those installers do not bundle it. Whether it resolves from `System32` on a clean machine is unverified; first-launch check.
* **Installer layout.** `tauri.cuda.conf.json` (`"cuda-dlls/*.dll": "./"`) should place DLLs next to the exe per the tauri-utils source; unconfirmed on a real installer. `Assert-InstallerContains` helps only if 7-Zip is present.
* **DXCore GUID** used for NPU detection is a manual constant, unverified (only affects NPU detection).
* **NVRTC / builtins mismatch** is enforced at build time only; no run-time detection.
* **ONNX DirectML probe:** `provider_registers` for DirectML in the standard build could wrongly mark DirectML unavailable.
* **Flutter data path** is assumed (see top).
* **Python:** requirements are pinned but not hash-locked; `torch 2.7.1+cu126` does not cover Blackwell (sm_120); CUDA install validation logs a warning (does not fail) when the self-test fails.
* **Supply chain:** `npm audit` advisories in dev-only vitest/tinypool are open.
* Node 26 (CI and `.nvmrc`) was never tested locally; Node 24.15.0 was used.
* **Device authorization** is outside this app. The admin key in the old Flutter source is compromised and must be rotated server-side. Provision per-device tokens with `scripts\provision-device-token.ps1` (see `docs/CONTROLLER_INTEGRATION.md`).
* `BackendStatus.inference_tested` / `architecture_verified` stay false until real inference is recorded on Windows.

## Validation still to do (record in WINDOWS_VALIDATION_CHECKLIST.md)
Per reference model in MODEL_COMPATIBILITY.md: import by URL → download (pause / resume / kill-app-resume) → load on CPU, then Vulkan / DirectML / CUDA → generate / embed via UI and `curl` → record model, revision, runtime version, backend, device, tok/s, peak RAM/VRAM. Only then add the architecture to the adapter's `VERIFIED_*` list and set `inference_tested = true`.
Windows shell: tray hide/restore, single instance, Run key round-trip, firewall rule add/remove with UAC, exit leaves no `python.exe` and no listening port, migration on a machine with the old Flutter app.
Controller: connect, ready, remote request, cancel, network loss → reconnect backoff, rejected authorization → worker stops with no retry loop.
