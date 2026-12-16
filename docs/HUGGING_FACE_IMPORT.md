# Hugging Face import

Accepted: `owner/repo`, `owner/repo@rev`, `https://huggingface.co/owner/repo[/tree|blob|resolve/<rev>/<path>]`. Rejected with a specific message: http, other hosts (incl. look-alikes), user-info, ports, datasets, Spaces, traversal.

## Pipeline (`analysis::analyze_repository`)
1. `GET /api/models/{repo}[/revision/{rev}]?blobs=true` → commit SHA (pinned), file list, sizes, LFS SHA-256, gated/private, pipeline_tag, library.
2. Fetch `config.json` / `model_index.json` (≤8 MiB, validated redirects).
3. Range-read the first 12 MiB of up to 6 GGUF groups and parse the header (architecture, context, layers, heads, quant, chat template, pooling, projector).
4. `build_variants` — one installable choice per GGUF quant/shard group (+ best mmproj), SafeTensors snapshot (shards + index + tokenizer/processor), each ONNX graph (+ external data), Diffusers pipeline (default / fp16, per component), PyTorch pickle only when no SafeTensors exists.
5. Task from metadata only: GGUF header → `architectures`/`model_type`/sub-configs → sentence-transformers modules → `pipeline_tag`. **Never the repo name.**
6. Blockers: missing shards, no config, no tokenizer, VLM without processor, multi-graph ONNX, missing component weights.
7. Each variant is routed and planned against this PC; UI shows runtime, reasons, fit, RAM/VRAM.

## Download
Only the variant's files. URL = `/resolve/<commit-sha>/<path>`. Integrity = publisher LFS SHA-256 → `PublisherVerified`; small non-LFS files with no publisher hash → `LocallyHashed` (never labelled verified). Token sent only to `huggingface.co`, never to CDN hops; never logged.

## Custom code & pickle
`.py` files listed; `auto_map` models are `NeedsTrust`. Trust stores the SHA-256 of all `.py` files; the worker re-hashes before enabling `trust_remote_code` and refuses on mismatch. Pickle needs explicit consent and loads with `weights_only=True` inside the isolated worker only.
