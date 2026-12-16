# Architecture

```
React/TS (Vite, Tailwind) ── Tauri IPC (commands.rs, Channels for streams)
                                   │
src-tauri  ── AppState: Db, ModelStore, RuntimeRegistry, ModelHost, InstallManager, API server, WorkerClient
   │
   ├─ pocketai-core     model vocab · runtime traits · router · HF analysis · downloader · planner · budget · db · migration · store
   ├─ pocketai-api      Axum local API (OpenAI-compatible + task endpoints)
   ├─ pocketai-controller  relay worker WS client (internal bearer auth; no enrollment UI)
   └─ runtimes (each behind `RuntimeAdapter`)
        runtime-llamacpp  GGUF  (CPU, Vulkan; CUDA in the CUDA edition)
        runtime-onnx      ONNX  (CPU, DirectML; CUDA EP in the CUDA edition)  embeddings / rerank / image classification
        runtime-candle    SafeTensors llama/qwen2/mistral (CPU; CUDA in the CUDA edition)
        runtime-python    optional, isolated Transformers/Diffusers worker (CPU or CUDA profile; JSON-lines, Job Object)
```

## Key contracts
* `ModelDescriptor` — runtime-neutral record (format, tasks, architecture, files, revision, integrity).
* `RuntimeAdapter { capabilities(), assess(desc,hw), load(desc,cfg), shutdown() }`.
* `LoadedModel` exposes task interfaces: `as_text_generation / as_embedding / as_reranker / as_speech_to_text / as_text_to_speech / as_image_generation / as_image_classifier`. Absent → API returns a clear 503/400. Nothing is forced through text generation.
* `RuntimeRegistry::route` — a runtime qualifies only if: available ∧ format ∈ caps ∧ task ∩ caps ≠ ∅ ∧ architecture ∈ caps ∧ adapter `assess` agrees. Status ranking: Ready > Experimental > NeedsTrust > NeedsRuntime. Explanation string is shown in the UI.
* `backend::resolve_auto` / `check_explicit` — *Automatic* picks the best usable backend from each runtime's probed `supported_backends` and records why (`LoadConfig.auto_reason`); an explicit choice that a runtime cannot honour fails with that runtime's `unavailable_backends` reason.
* `HardwareProfile` — CPU/RAM/GPUs plus `vulkan_device_count`, `cuda` (driver API probe: version, devices, compute capability, `dll_probes: Vec<DllProbe>`) and `diagnostics`. Windows-only probing lives in `src-tauri/src/hardware.rs`. `DllProbe` records each DLL name, whether it loaded, the resolved path, and the Win32 error/reason on failure.
* `BackendStatus` — six-step ladder per backend: `implemented`, `compiled`, `deps_detected`, `initialized`, `inference_tested`, `architecture_verified`. Plus `missing: Vec<String>` (DLL names / error strings) and `detail: Option<String>`. Included in `RuntimeCapabilities.backend_status`. Rendered by `EnginePage.tsx → BackendLadder`.
* `LoadReport` — what really happened (requested vs selected backend, device, fallback flag and `fallback_reason`, layers requested / offloaded, `gpu_offload_verified`; `None` means "could not be verified"). CPU fallback only when the user enabled it, and always labelled.
* `ModelHost` — loaded models, per-model gate (one generation at a time, queued), shared by Chat, Playground, API and controller.

## Start-up order
`migration::startup` (read-only import of Flutter data, resolve models folder; the Flutter path is **unverified**, see MIGRATION_STATUS.md) → create the single `ModelStore` → hardware probe → first-run engine settings (`ensure_first_run_engine_settings`: `auto_backend: true`, `backend: Cpu`, written only if the `engine` setting is absent) → register adapters → API/worker. The store is never created before migration has decided the models folder.

## Storage
`%APPDATA%\PocketAI Server (Tauri)\pocketai.db` (WAL, `user_version` migrations); models in `%LOCALAPPDATA%\PocketAI Server\models\{blobs/sha256, snapshots/<id>, staging/<job>}`. Large weights are content-addressed and hard-linked into snapshots; a blob is removed only when no model row references it. External (legacy/local) files are never deleted.

## Shutdown
`RunEvent::Exit`: stop API listener → stop worker → `unload_all` (each llama/candle worker thread joined) → `adapter.shutdown()` (Python worker gets `shutdown`, killed after 5 s; Job Object kills it anyway if the app dies).
