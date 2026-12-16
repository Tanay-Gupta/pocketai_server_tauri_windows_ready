# Python runtime (optional)

**Status: implemented, build-ready, unverified.** The Rust supervisor compiles on macOS and `worker.py`'s 7 protocol tests pass there without torch (Python 3.14). No Python install on Windows, no torch download, no CUDA run and no model has been exercised. `VERIFIED` is empty. The `#[cfg(windows)]` Job-Object code in `crates/runtime-python` has **not** been cross-compiled.

The Python runtime is optional and isolated: PocketAI creates its own venv under `%LOCALAPPDATA%\PocketAI Server\runtimes\python\venv` from a Python 3.10–3.12 you point it at (Engine → Runtimes → Install). GGUF, Candle and ONNX never need it.

## Profiles

| Profile | Torch | Needs | Notes |
|---|---|---|---|
| **CPU** (default) | `torch==2.7.1` from the PyTorch **cpu** index | nothing | Never uses a GPU. |
| **NVIDIA CUDA** | `torch==2.7.1+cu126` from `https://download.pytorch.org/whl/cu126` (win_amd64 wheels for cp310, cp311, cp312 were confirmed to exist on that index by listing it; nothing was downloaded or installed) | NVIDIA driver **≥ 560.76**, GPU with compute capability **5.0–9.0** | ~2.5 GB download. Bundles its own CUDA 12.6 runtime + cuDNN; no CUDA Toolkit is needed. **Separate from the Rust CUDA DLLs** (`build-cuda.ps1` does not touch Python). |
| ~~DirectML~~ | — | — | **Unsupported — not exposed.** See below. |

* The CUDA option in Engine is enabled only when the probe found a working NVIDIA driver and device (`cuInit` OK, ≥ 1 device).
* **Blackwell / RTX 50 (sm_120) is not covered by `torch==2.7.1+cu126`.** `cu126` covers sm_50–sm_90 (Maxwell through Hopper). Blackwell (sm_120) needs a torch built for CUDA 12.8+. Such a GPU will show `torch.cuda.is_available()` false or a kernel-image error; the worker reports `cuda_error` and the app surfaces it via `BackendStatus.missing`. Supporting Blackwell requires a new requirements file and re-validation; do not silently extend coverage.
* The CPU and CUDA profiles are separate requirement files (`requirements-cpu.txt`, `requirements-cuda.txt`): only the torch line and index differ; every other pin is identical. Choosing a different profile than the installed one **recreates the venv**.
* Python is accepted at **3.10–3.12 only**.

### CUDA self-test
Before reporting `cuda: true`, the worker runs a real GPU kernel: a 64×64 matrix multiply on the GPU, compared against the CPU result with `torch.allclose`. Only if this passes does the worker set `cuda: true` in its `hello` response. The Rust adapter uses this result — not `torch.cuda.is_available()` alone — as `deps_detected` and `initialized` in the CUDA `BackendStatus`. `cuda_error` from the worker becomes `BackendStatus.missing`; `cuda_arch_list` and `cuda_capability` go into `BackendStatus.detail`. If the GPU compute capability is outside the arch list, a warning is logged.

### What install does
1. Creates the venv, installs the pinned requirements (`--index-url` is the PyTorch index for the chosen profile; PyPI is the extra index).
2. **Validates** by importing the packages in the new venv. For the CUDA profile it requires `torch.version.cuda` to be set (a CPU-only wheel installed by mistake fails the install). If the CUDA self-test fails or no GPU is present it succeeds with a logged **warning** (driver/GPU problem); it does not fail the install, and the CUDA backend then reports itself unavailable with the worker's `cuda_error`.
3. Writes `installed.json` `{requirements, torch, torch_cuda_build, validated}`; the runtime counts as installed only if this validation passed.

Requirements are exact pins but **not hash-locked yet**; generate hashes (`uv pip compile … --generate-hashes`) and install with `--require-hashes` before a public release.

### Load behaviour
`load()` asks the worker for the requested device and compares it with the device torch actually used. A mismatch is an error unless **Allow CPU fallback** is on, in which case `fell_back_to_cpu` and a note are set in the load report. `hello` returns `torch_cuda_build` and `cuda_capability` for diagnostics (`scripts\diagnose.ps1` prints the same).

## DirectML is unsupported
Stock PyTorch has no DirectML device. `torch-directml` is a separate, older-torch package and is **not implemented** in this worker. Therefore: there is no DirectML install profile (`python_runtime_install` rejects `directml` with an explanatory error), the UI has no such option, and the runtime lists DirectML under "unavailable backends" with that reason. (ONNX Runtime *does* have its own DirectML provider; that is separate.)

## Tasks and formats (all unverified)

| Format | Tasks | CPU profile | CUDA profile |
|---|---|---|---|
| SafeTensors | text generation, vision-language, embedding, reranking, speech-to-text, text-to-speech | Implemented, unverified | Implemented, unverified |
| Diffusers | image generation (SD, SDXL, FLUX…) | Implemented, unverified (very slow) | Implemented, unverified; CPU-offload option |
| PyTorch pickle | any, after explicit consent (`weights_only`) | Implemented, needs trust | same |

Architecture support is whatever the pinned `transformers 4.53.2` / `diffusers 0.34.0` implement; load errors are shown verbatim. Models with custom Python code need the user to review and trust the exact code hash.

## Security notes
Worker runs `python -I` with a scrubbed environment and offline flags, inside a Windows Job Object (kill-on-close); IPC is JSON-lines over stdio; per-call timeouts and cancellation. Package downloads use HTTPS only.

## Tests
`python crates/runtime-python/python/test_worker.py` — protocol tests that do not need torch (hello incl. CUDA fields, unknown method, code-hash/trust, pickle detection, bad JSON). **7 tests passed on macOS (Python 3.14, no torch); not run on Windows.** No torch-dependent test exists; the CUDA self-test, model load, and generation require torch and cannot run without it.
