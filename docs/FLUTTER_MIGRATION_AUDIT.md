# Flutter Windows → Tauri migration audit

> **Provenance caveat.** The findings below were recorded from an earlier reading of the Flutter source archive named here. **The original Flutter ZIP was not provided for the final work in this repository and no installed Flutter app was inspected**, so nothing in this audit about run-time paths or on-disk formats has been re-checked. Treat the `%APPDATA%\Miraidyo\PocketAI Server` location in section 6 as **UNVERIFIED**.

Source: `pocketai_windows (1).zip` (Flutter 1.7.0+7, 220 Dart files, 89 test files, plus a packaged build `pocketai_server_windows.zip`).

## 1. Architecture (as found)
| Area | Files | Notes |
|---|---|---|
| Shell / UI | `lib/windows_ui/{shell,pages,widgets,theme}` | Frameless titlebar, centred segmented nav: Server · Models · GPU & CPU · API · Chat · Settings. Dark canvas `#09090B`, accent `#3F8065` / `#6EE7A8`, Segoe UI Variable + Cascadia, glass panels r=24 blur 28, hero billboard. |
| Inference | `features/inference/data/llamadart_inference_engine.dart`, `llamadart_params_builder.dart` | llamadart 0.17.5 → llama.cpp. Fallback chain CUDA→Vulkan→CPU, silently lands on CPU. Embeddings via `embedBatch`. |
| Planning | `device_intelligence/application/hybrid_offload_planner.dart` | Layer-split memory model; ported 1:1 to `pocketai-core/src/planner.rs` (same constants). |
| Models / download | `features/models/data/**` | Catalogue-only GGUF (19 models, `assets/catalog/models.json`). Segmented Range download (≥128 MiB, 16 MiB units, 2→4 workers), `.part` + `.part.meta`, retry 3× 1→16 s + Retry-After ≤30 s, SHA-256 vs catalogue, `.verified` marker, artifact locks, storage preflight. |
| Local API | `hosting/data/local_openai_http_server.dart` | `dart:io` server, port 11434, `/health`, `/v1/models[/{id}]`, `/v1/chat/completions` (SSE + include_usage), `/v1/embeddings`, Bearer or `x-api-key`, constant-time compare, CORS reflect. |
| Controller | `hosting/application/hosting_controller.dart`, `data/worker_socket_service.dart`, `domain/worker_protocol.dart` | `https://api.pocketaiserver.app`, `wss://…/ws/worker`, Bearer device token, ping 25 s, backoff `min(30,2^min(n,5))`+≤500 ms jitter, 401/403 → worker stops (internal `repair_required` status, no UI). |
| Chat | `features/chat/**` | SQLite `pocketai_chat.db` v2: conversations, messages, summary_checkpoints, memories, memory_sources, app_memory_settings. |
| Windows | `platform/windows/**` | HKCU Run "PocketAI Server" `--minimized`; firewall rule "PocketAI Server (LAN API)" via elevated netsh; DXGI probe; tray; game-mode watcher. |

## 2. CUDA — resolved
Conflicting claims:
* `runtime_capabilities.dart` (windowsDesktop) comment: "bundles the cuda, vulkan and cpu modules".
* `llamadart_params_builder.dart` maps `ComputeBackend.cuda → GpuBackend.cuda`; Engine page shows a "CUDA 12" tile.
* `pubspec.yaml` hooks: `windows-x64: [vulkan, cpu]` only.
* `WINDOWS_README.md` + `docs/windows_build_release_troubleshooting.md`: CUDA sidecar download timed out, not included.
* **Packaged build** contains `ggml-base.dll, ggml-cpu.dll, ggml-vulkan.dll, llama.dll, mtmd.dll` — **no `ggml-cuda.dll`**.

**Verdict: the shipped Flutter build has CPU + Vulkan only.** Selecting "CUDA" silently fell through to Vulkan/CPU. The Tauri build ships Vulkan + CPU by default; CUDA is a separate opt-in artifact (`--features llamacpp-cuda`) and is only shown when compiled in *and* `nvcuda.dll` exists. `mtmd.dll` was packaged but no Dart code feeds images, so multimodal was **not** a working feature.

`ComputeBackend.directmlFallback` mapped to Vulkan — there was never DirectML in llama.cpp.

## 3. Security issues
1. **Hard-coded privileged admin key** in `hosting_controller.dart` (`X-Admin-Key: <redacted>` on `POST /admin/devices` and `/admin/keys`). Anyone with the Flutter binary can mint devices/API keys. **This key is public (found in source). Rotate it server-side before connecting any new instance.** The Tauri app contains no enrollment code and no hardcoded admin key; a fresh install has no device token and cannot connect to the relay until a token is provisioned with `scripts\provision-device-token.ps1` (Credential Manager target `controller_device_token.PocketAI Server (Windows)`; `cmdkey` and PasswordVault do **not** work because the app reads the keyring-crate format: generic credential, UTF-16LE blob). See `docs/CONTROLLER_INTEGRATION.md`.
2. Audit finding about the OLD app: enrollment was not user-bound (any install registered anonymously with a hardcoded key). The new app has no pairing UI and no enrollment endpoint; see `docs/CONTROLLER_INTEGRATION.md`.
3. Download redirect allow-list was a single CDN host; the Hub now also redirects to `*.xethub.hf.co`. Widened to the `hf.co` suffix only.
4. Local API defaults were sound (key required, loopback) — kept.

## 4. Dependencies → replacements
llamadart→llama-cpp-2 · dio/web_socket_channel→reqwest/tokio-tungstenite · sqflite→rusqlite (bundled) · flutter_secure_storage→keyring (Credential Manager) · shared_preferences→SQLite settings · window_manager/tray_manager/acrylic→Tauri 2 window/tray · file_selector→plugin-dialog · qr_flutter→(dropped; no QR in the new app) · crypto→sha2.

## 5. Tests in the source
89 unit/widget tests + 4 integration tests (real inference on device). Behaviour they pin and where it moved: download resume/redirect/P3/P4 → `download/*` tests; storage layout → `store.rs`; output budget → `budget.rs` (exact port, same numbers); context policy/planner → `planner.rs`; hosting/worker → `pocketai-controller`; server contract → `pocketai-api/src/tests.rs`.

## 6. Migration risks
* **UNVERIFIED:** the Flutter data folder `%APPDATA%\Miraidyo\PocketAI Server` is *assumed* from path_provider's behaviour and the CompanyName/ProductName in Runner.rc; no real install or original ZIP was available to confirm it, nor the `shared_preferences.json` format / `flutter.pocketai_desktop_shell_settings_v1` key. `migration.rs` is tested only against synthetic temp-dir files (24 tests, macOS). It only reads Flutter data and never modifies, moves or deletes it. **Verify on a real install** before release (checklist section G).
* Flutter secure-storage secrets are encrypted per-app; not read automatically; the device authorization must be provisioned into Credential Manager outside this app.
* llama-cpp-2 API drifts between releases; all calls isolated in `runtime-llamacpp/src/engine.rs`.

## Limitation of this audit
The user's UI screenshot could not be viewed. The connection UI (single *Server Address* field with a copy button) was built from the Flutter wording and the written requirements, not from the screenshot. Compare it visually against the reference.
