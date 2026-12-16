# Inference runtimes

| Runtime | Crate / dep | Decision |
|---|---|---|
| llama.cpp | `llama-cpp-2` (features `vulkan` in standard; `cuda` via `llamacpp-cuda`; none in `llamacpp-cpu`), built with CMake ≥ 3.24 + MSVC + libclang | **Primary.** Matches Flutter's packaged capability (CPU+Vulkan). Contexts are !Send → one OS thread per model. |
| Candle | `candle-* 0.9` | **Included, narrow.** llama/qwen2/mistral unquantized SafeTensors. No Vulkan/DirectML in Candle; CPU always, CUDA only in CUDA builds (`candle-cuda`; probed with a real `Device::new_cuda(0)`). Big models are memory-hungry → planner warns, GGUF preferred. |
| mistral.rs | — | **Evaluated, not integrated.** Broad (GGUF, SafeTensors, VLMs, diffusion, speech) but large dep tree, Windows GPU path is CUDA-only and needs a toolkit build; overlaps llama.cpp/Candle. Adapter id `MistralRs` reserved; add as `crates/runtime-mistralrs` implementing `RuntimeAdapter` without other changes. |
| ONNX Runtime | `ort 2.0.0-rc.10` | **Included.** CPU + DirectML in the standard build (static `ort-sys` package); CUDA via `onnx-cuda`; CPU edition uses `load-dynamic` with the pinned Microsoft.ML.OnnxRuntime 1.22.0 CPU package in Tauri resources. The CPU edition requires `onnxruntime.dll` and `onnxruntime_providers_shared.dll` and has no DirectML/CUDA/Vulkan provider. Availability is probed (`provider_built` / `provider_registers`). DirectML is in sustained engineering; Windows ML (`Microsoft.Windows.AI.MachineLearning`) is the follow-up backend — same adapter, new EP. |
| Transformers/Diffusers | `runtime-python` + `python/worker.py` | **Optional.** User installs into `%LOCALAPPDATA%\PocketAI Server\runtimes\python\venv` from Engine → Runtimes. Two profiles: CPU (`requirements-cpu.txt`) and NVIDIA CUDA (`requirements-cuda.txt`, `torch==2.7.1+cu126`). **DirectML is not implemented for Python and is not exposed.** Requirements are pinned but not hash-locked (generate a hashed lock before release). See PYTHON_RUNTIME.md. `python -I`, scrubbed env, offline flags, Job Object kill-on-close, JSON-lines IPC, per-call timeouts, cancel. Never required for GGUF. |
| OpenVINO, TensorRT | — | Detected in repos, reported unsupported. |
| NPU | — | Detected via DXCore and shown; no runtime uses it yet (Windows ML EP is the intended path). |

## Adding a runtime
1. New crate implementing `RuntimeAdapter`; report only probed backends.
2. Register in `src-tauri/src/lib.rs::build_state`.
3. Add a reference model to MODEL_COMPATIBILITY.md; add the arch to its `VERIFIED_*` list only after a recorded pass.

## Cargo features (`src-tauri/Cargo.toml`)
| Feature | Meaning |
|---|---|
| `default` | `llamacpp` (Vulkan), `onnx` (DirectML), `candle` |
| `cpu` | `llamacpp-cpu`, `onnx-cpu`, `candle`: no Vulkan, no DirectML provider, no CUDA. `cargo tree` on the Windows target shows no vulkan/cuda/directml or ort-sys copy/download feature nodes. ONNX Runtime is loaded from the packaged CPU DLLs. |
| `cuda` | `llamacpp-cuda`, `onnx-cuda`, `candle-cuda` |

Backend availability is decided by probes at run time, not by compile flags alone. `backend::resolve_auto` picks a backend for the "Automatic" setting; `backend::check_explicit` refuses an explicitly chosen backend the runtime cannot honour and reports why (`unavailable_backends`).

## BackendStatus ladder
Every `RuntimeCapabilities` response now includes `backend_status: Vec<BackendStatus>`, one entry per device-backend combination. The Engine page renders a six-step ladder per backend:

| Step | Field | Meaning |
|---|---|---|
| 1 | `implemented` | Adapter code exists and feature compiled in |
| 2 | `compiled` | Build-time feature flag was enabled |
| 3 | `deps_detected` | Required DLLs/packages found and loaded at runtime |
| 4 | `initialized` | Runtime init succeeded (no error from driver/session/worker) |
| 5 | `inference_tested` | Real model ran end-to-end and produced correct output — **never set without evidence** |
| 6 | `architecture_verified` | Named model architecture is in `VERIFIED_*` list — **never set without evidence** |

`usable()` = `implemented && compiled && deps_detected && initialized`.  Steps 5 and 6 remain `false` for all backends until Windows validation.  `missing` lists exact DLL/error strings; `detail` holds diagnostic text (arch list, capability, etc.).

## Per-runtime CUDA DLLs (CUDA build)
`scripts\build-cuda.ps1` bundles all of these next to the exe; the app also searches `CUDA_PATH`/`CUDNN_PATH` (rules in [CUDA_BUILD.md](CUDA_BUILD.md)).

| Runtime | DLLs |
|---|---|
| llama.cpp | `cudart64_12`, `cublas64_12`, `cublasLt64_12` (+ driver `nvcuda.dll`) |
| Candle | `nvrtc64_120_0`, `nvrtc-builtins64_12<minor>` (must match the nvcc minor), `curand64_10`, `cublas64_12`, `cublasLt64_12` |
| ONNX Runtime | `onnxruntime_providers_cuda`, `onnxruntime_providers_shared`, `cudart64_12`, `cublas64_12`, `cublasLt64_12`, `cufft64_11`, `cudnn64_9` (+ `cudnn_graph64_9`, `cudnn_ops64_9`, other `cudnn*64_9`); `DirectML.dll` is part of the static standard/CUDA ORT artifact. **No `onnxruntime.dll`** (static) |
| Python | its own `torch==2.7.1+cu126` bundle (CUDA 12.6 runtime + cuDNN); nothing from the Rust set |

## Automatic backend and first run
A fresh install gets `auto_backend: true` with `backend: Cpu` (written only when no engine setting exists yet). *Automatic* (`backend::resolve_auto`) chooses per runtime from what that runtime really probed as usable; backend support differs by runtime (e.g. Candle has no Vulkan/DirectML, Python has no DirectML, ONNX has DirectML but CUDA only in the CUDA build). The reason is stored in `LoadConfig.auto_reason` and shown. An explicit backend a runtime cannot honour fails with that runtime's reason (`backend::check_explicit`); CPU is used only if *Allow CPU fallback* is on, and then it is labelled.

## Load report (what really happened)
`LoadReport` carries `requested_backend`, `selected_backend`, `device_name`, `fell_back_to_cpu`, `fallback_reason`, `layers_requested`, `layers_offloaded`, `gpu_offload_verified` and notes. Offload verification differs per runtime:
* **llama.cpp:** `layers_requested` is the clamped request; `gpu_offload_verified` is true only if selected-device memory grew by ≥ 64 MiB after load (a measurement, not proof of inference); `layers_offloaded` is unknown (llama.cpp does not report it).
* **Candle, ONNX, Python:** layers and offload are `None` = **could not be verified**; the UI says so rather than implying success.

## Status
The CPU Windows build, its synthetic ONNX CPU graph proof, and NSIS resource packaging have passed. No real application model has been run; app launch on a clean machine, standard DirectML, and CUDA remain unverified. The ONNX standard-build DirectML probe (`provider_registers`) is also unverified and could wrongly report DirectML unavailable.

`inference_tested` and `architecture_verified` are `false` for every backend as of this commit. Do not set them until a real model has been run on Windows and the output recorded.
