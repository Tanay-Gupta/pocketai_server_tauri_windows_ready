# Model compatibility

**Status legend.** *Verified* = a named real model ran end-to-end on Windows with the listed runtime/backend and the result is recorded below. *Implemented, unverified* = adapter code exists, the router offers it as **Experimental**, no real-model run recorded yet. *Not supported* = router refuses.

**As of this commit no combination is Verified.** macOS test counts: Rust workspace crates core 98 / api 4 / controller 5, `pocketai-server` lib 17; frontend 25; Python worker-protocol 7. All on macOS; no model was run and no Windows or GPU run has happened. `inference_tested` and `architecture_verified` are false for every backend, and no GPU (including the RTX 3050 test PC) is listed as verified. The `VERIFIED_*` lists in each adapter are deliberately empty; fill them only after a real model has been run on Windows and the result recorded in `docs/WINDOWS_VALIDATION_CHECKLIST.md`.

| Format | Task | Runtime | CPU | CUDA | Vulkan | Other | Status |
|---|---|---|---|---|---|---|---|
| GGUF | Text generation | llama.cpp | impl. | CUDA edition (unverified) | impl. | — | Implemented, unverified (Flutter build ran these on CPU/Vulkan) |
| GGUF | Embedding | llama.cpp | impl. | CUDA edition (unverified) | impl. | — | Implemented, unverified |
| GGUF | Vision (mmproj) | llama.cpp | — | — | — | — | Not supported (loads text-only, labelled) |
| SafeTensors | Text gen (llama, qwen2, mistral) | Candle | impl. | CUDA edition (unverified) | ✗ | — | Implemented, unverified |
| SafeTensors | Other archs / VLM / Whisper / TTS / embeddings | Transformers (optional) | impl. | CUDA profile (unverified) | ✗ | DirectML: not supported for Python | Implemented, unverified |
| ONNX | Embedding (bert family) | ONNX Runtime | impl. | CUDA edition (unverified) | ✗ | DirectML impl. | Implemented, unverified |
| ONNX | Reranking (cross-encoder) | ONNX Runtime | impl. | CUDA edition (unverified) | ✗ | DirectML impl. | Implemented, unverified |
| ONNX | Image classification (vit, convnext, resnet…) | ONNX Runtime | impl. | CUDA edition (unverified) | ✗ | DirectML impl. | Implemented, unverified |
| ONNX | Encoder/decoder splits, detection, segmentation, OCR, audio | — | — | — | — | — | Not supported |
| Diffusers | Image generation (SD, SDXL, FLUX) | Transformers/Diffusers (optional) | impl. | CUDA profile (unverified) | ✗ | CPU offload | Implemented, unverified |
| PyTorch pickle | any | Transformers (optional) | after consent, `weights_only` | | | | Implemented, needs trust |
| OpenVINO IR / TensorRT / Core ML | — | — | — | — | — | — | Detected, not supported |
| mistral.rs | — | — | — | — | — | — | Evaluated, not integrated (see INFERENCE_RUNTIMES.md) |

## Reference models for verification
| Combination | Model |
|---|---|
| GGUF text | `bartowski/SmolLM2-135M-Instruct-GGUF` Q4_K_M (catalogue), `Qwen/Qwen2.5-0.5B-Instruct-GGUF` |
| GGUF embed | `nomic-ai/nomic-embed-text-v1.5-GGUF` |
| Candle | `Qwen/Qwen2.5-0.5B-Instruct`, `HuggingFaceTB/SmolLM2-135M-Instruct` (llama) |
| ONNX embed | `Xenova/all-MiniLM-L6-v2` (onnx/model.onnx) |
| ONNX rerank | `Xenova/ms-marco-MiniLM-L-6-v2` |
| ONNX classify | `Xenova/vit-base-patch16-224` |
| Diffusers | `stabilityai/sd-turbo` |
| STT | `openai/whisper-tiny` |
