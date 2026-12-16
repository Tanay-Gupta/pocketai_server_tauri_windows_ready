"""PocketAI Server — optional Transformers / Diffusers worker.

Runs as an isolated child process (``python -I -u worker.py``) supervised by
the Rust app. Protocol: one JSON object per line on stdin/stdout.

  request : {"id": "r1", "method": "load", "params": {...}}
  response: {"id": "r1", "result": {...}}  or  {"id": "r1", "error": {"kind": ..., "message": ...}}
  stream  : {"id": "r1", "event": "token", "text": "..."}   (before the response)
            {"id": "r1", "event": "progress", "step": 3, "total": 30}

Security rules enforced here (and again by the supervisor):
  * trust_remote_code is always False unless the supervisor passes an
    approved code hash that matches the files on disk.
  * Pickle checkpoints are refused unless allow_pickle is True, and even then
    torch.load runs with weights_only=True (transformers >= 4.50 default).
  * The worker never touches the network: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE
    are set by the supervisor and re-asserted below.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
import threading
import time
import traceback

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PROTOCOL_VERSION = 1
_out_lock = threading.Lock()
_cancelled: set[str] = set()
_state: dict = {"model": None, "task": None, "device": "cpu", "processor": None, "tokenizer": None}


def is_cancelled(rid: str) -> bool:
    return rid in _cancelled or "*" in _cancelled


def clear_cancel(rid: str) -> bool:
    was = is_cancelled(rid)
    _cancelled.discard(rid)
    _cancelled.discard("*")
    return was


class WorkerError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def emit(obj: dict) -> None:
    line = json.dumps(obj, ensure_ascii=False)
    with _out_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def log(msg: str) -> None:
    sys.stderr.write(f"[worker] {msg}\n")
    sys.stderr.flush()


# --------------------------------------------------------------------- helpers

def _torch():
    try:
        import torch  # noqa: WPS433
    except Exception as e:  # pragma: no cover - depends on env
        raise WorkerError("runtime_missing", f"PyTorch is not installed in the managed runtime: {e}")
    return torch


def code_hash(model_dir: str) -> str:
    """SHA-256 over every .py file (sorted relative paths + contents)."""
    h = hashlib.sha256()
    for root, _, files in os.walk(model_dir):
        for name in sorted(files):
            if name.endswith(".py"):
                p = os.path.join(root, name)
                rel = os.path.relpath(p, model_dir).replace(os.sep, "/")
                h.update(rel.encode())
                with open(p, "rb") as f:
                    h.update(f.read())
    return h.hexdigest()


def has_pickle_weights(model_dir: str) -> bool:
    for root, _, files in os.walk(model_dir):
        for n in files:
            if n.endswith((".bin", ".pt", ".pth", ".ckpt")) and not n.startswith("openvino"):
                return True
    return False


def resolve_trust(p: dict) -> bool:
    approved = p.get("approved_code_hash")
    if not approved:
        return False
    actual = code_hash(p["model_dir"])
    if actual != approved:
        raise WorkerError("trust_mismatch", "Custom code changed since it was approved. Review it again.")
    return True


def pick_device(torch, requested: str) -> str:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise WorkerError("backend_unavailable", "CUDA was requested but torch.cuda.is_available() is False.")
        return "cuda"
    if requested not in ("cpu", None, ""):
        # Only "cpu" and "cuda" are implemented. DirectML is deliberately not offered.
        raise WorkerError("backend_unavailable", f"Python device '{requested}' is not supported (use cpu or cuda).")
    return "cpu"


def pick_dtype(torch, device: str, precision: str | None):
    if precision == "float32" or device == "cpu":
        return torch.float32
    if precision == "float16":
        return torch.float16
    return torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16


# --------------------------------------------------------------------- methods

def cuda_self_test(torch) -> str | None:
    """Run a real kernel on the GPU and compare with the CPU result.

    ``torch.cuda.is_available()`` only says the driver answered. A wheel that
    was not built for this GPU's architecture reports True and then fails with
    "no kernel image is available" on the first kernel launch, so run one.
    Returns None on success, otherwise a short human-readable reason.
    """
    try:
        g = torch.Generator().manual_seed(7)
        a = torch.randn(64, 64, generator=g)
        b = torch.randn(64, 64, generator=g)
        want = a @ b
        got = (a.to("cuda") @ b.to("cuda"))
        torch.cuda.synchronize()
        if got.device.type != "cuda":
            return "result tensor is not on the CUDA device"
        if not torch.allclose(got.cpu(), want, atol=1e-3, rtol=1e-3):
            return "GPU matmul result differs from the CPU reference"
        return None
    except Exception as e:  # noqa: BLE001 - any failure means CUDA is not usable
        return f"{type(e).__name__}: {e}"


def m_hello(_id: str, p: dict) -> dict:
    info = {"protocol": PROTOCOL_VERSION, "python": sys.version.split()[0], "packages": {}, "cuda": False, "cuda_device": None, "torch_cuda_build": None, "cuda_capability": None, "cuda_arch_list": None, "cuda_self_test": None, "cuda_error": None}
    for pkg in ("torch", "transformers", "diffusers", "accelerate", "safetensors"):
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "?")
        except Exception:
            info["packages"][pkg] = None
    if info["packages"].get("torch"):
        import torch
        # torch.version.cuda is None for CPU-only wheels: that is the signal that the
        # CUDA profile was not installed, as opposed to "installed but no usable GPU".
        info["torch_cuda_build"] = getattr(torch.version, "cuda", None)
        available = bool(torch.cuda.is_available())
        if available:
            info["cuda_device"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            info["cuda_capability"] = f"{major}.{minor}"
            try:
                info["cuda_arch_list"] = list(torch.cuda.get_arch_list())
            except Exception:  # pragma: no cover
                pass
            err = cuda_self_test(torch)
            info["cuda_self_test"] = err is None
            info["cuda_error"] = err
        # "cuda" now means: a real kernel ran on the GPU, not merely "driver answered".
        info["cuda"] = available and info["cuda_self_test"] is True
    return info


def m_load(_id: str, p: dict) -> dict:
    torch = _torch()
    model_dir, task = p["model_dir"], p["task"]
    trust = resolve_trust(p)
    if has_pickle_weights(model_dir) and not p.get("allow_pickle", False):
        if not any(n.endswith(".safetensors") for _, _, fs in os.walk(model_dir) for n in fs):
            raise WorkerError("needs_trust", "This model only has pickle weights. Allow pickle loading explicitly to continue.")
    device = pick_device(torch, p.get("device", "cpu"))
    dtype = pick_dtype(torch, device, p.get("precision"))
    t0 = time.time()
    _unload()
    common = dict(trust_remote_code=trust, local_files_only=True)
    if task in ("text_generation", "vision_language"):
        import transformers as tf
        if task == "vision_language":
            model = tf.AutoModelForImageTextToText.from_pretrained(model_dir, torch_dtype=dtype, use_safetensors=None, **common)
            proc = tf.AutoProcessor.from_pretrained(model_dir, **common)
            _state.update(processor=proc, tokenizer=getattr(proc, "tokenizer", None))
        else:
            model = tf.AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, use_safetensors=None, **common)
            _state.update(tokenizer=tf.AutoTokenizer.from_pretrained(model_dir, **common))
        model.to(device).eval()
    elif task in ("embedding", "reranking"):
        import transformers as tf
        cls = tf.AutoModelForSequenceClassification if task == "reranking" else tf.AutoModel
        model = cls.from_pretrained(model_dir, torch_dtype=dtype, **common).to(device).eval()
        _state.update(tokenizer=tf.AutoTokenizer.from_pretrained(model_dir, **common))
    elif task == "speech_to_text":
        import transformers as tf
        model = tf.AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, torch_dtype=dtype, **common).to(device).eval()
        _state.update(processor=tf.AutoProcessor.from_pretrained(model_dir, **common))
    elif task == "text_to_speech":
        import transformers as tf
        pipe = tf.pipeline("text-to-speech", model=model_dir, device=device, torch_dtype=dtype, **common)
        model = pipe
    elif task == "image_generation":
        try:
            import diffusers
        except Exception as e:
            raise WorkerError("runtime_missing", f"diffusers is not installed: {e}")
        pipe = diffusers.DiffusionPipeline.from_pretrained(model_dir, torch_dtype=dtype, use_safetensors=True, local_files_only=True)
        if p.get("cpu_offload") and device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(device)
        if hasattr(pipe, "safety_checker") and pipe.safety_checker is None:
            log("pipeline has no safety checker")
        model = pipe
    else:
        raise WorkerError("unsupported", f"task '{task}' is not implemented by the Transformers runtime")
    actual = _actual_device(model) if not (p.get("cpu_offload") and device == "cuda") else None
    if actual is not None and actual != device:
        _unload()
        raise WorkerError("backend_mismatch", f"Requested device '{device}' but the model is on '{actual}'.")
    _state.update(model=model, task=task, device=device)
    return {"device": actual or device, "dtype": str(dtype).replace("torch.", ""), "load_ms": int((time.time() - t0) * 1000), "trusted_code": trust}


def _actual_device(model) -> str | None:
    """Device type the loaded weights really live on (None if it cannot be read)."""
    try:
        d = getattr(model, "device", None)
        if d is None:
            d = next(model.parameters()).device
        return getattr(d, "type", None) or str(d).split(":")[0]
    except Exception:
        return None


def _unload() -> None:
    _state.update(model=None, processor=None, tokenizer=None, task=None)
    try:
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _need(task_set: tuple[str, ...]):
    if _state["model"] is None or _state["task"] not in task_set:
        raise WorkerError("not_loaded", f"no model loaded for {task_set}")
    return _state["model"]


def m_generate(rid: str, p: dict) -> dict:
    torch = _torch()
    model = _need(("text_generation", "vision_language"))
    from transformers import TextIteratorStreamer
    msgs = p["messages"]
    if _state["task"] == "vision_language":
        proc = _state["processor"]
        images = []
        chat = []
        from PIL import Image
        for m in msgs:
            parts = []
            for part in m["content"]:
                if part["type"] == "text":
                    parts.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image":
                    images.append(Image.open(io.BytesIO(base64.b64decode(part["b64"]))).convert("RGB"))
                    parts.append({"type": "image"})
            chat.append({"role": m["role"], "content": parts})
        prompt = proc.apply_chat_template(chat, add_generation_prompt=True)
        inputs = proc(text=prompt, images=images or None, return_tensors="pt").to(_state["device"])
        tok = proc.tokenizer
    else:
        tok = _state["tokenizer"]
        chat = [{"role": m["role"], "content": "".join(x.get("text", "") for x in m["content"])} for m in msgs]
        if not getattr(tok, "chat_template", None):
            raise WorkerError("invalid_request", "This model has no chat template.")
        ids = tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        inputs = {k: v.to(_state["device"]) for k, v in ids.items()}
    n_prompt = int(inputs["input_ids"].shape[-1])
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    temp = p.get("temperature", 0.7) or 0.0
    kwargs = dict(**inputs, streamer=streamer, max_new_tokens=int(p.get("max_tokens") or 512), do_sample=temp > 0)
    if temp > 0:
        kwargs.update(temperature=float(temp), top_p=float(p.get("top_p") or 0.95))
    if p.get("seed") is not None:
        torch.manual_seed(int(p["seed"]))

    from transformers import StoppingCriteria, StoppingCriteriaList

    class Cancel(StoppingCriteria):
        def __call__(self, *_a, **_k):
            return is_cancelled(rid)

    kwargs["stopping_criteria"] = StoppingCriteriaList([Cancel()])
    result: dict = {}

    def run():
        try:
            with torch.inference_mode():
                out = model.generate(**kwargs)
            result["n"] = int(out.shape[-1]) - n_prompt
        except Exception as e:  # surfaced below
            result["err"] = e

    t = threading.Thread(target=run, daemon=True)
    t0 = time.time()
    t.start()
    for piece in streamer:
        if piece:
            emit({"id": rid, "event": "token", "text": piece})
    t.join()
    if "err" in result:
        raise result["err"]
    cancelled = clear_cancel(rid)
    n = result.get("n", 0)
    finish = "cancelled" if cancelled else ("length" if n >= kwargs["max_new_tokens"] else "stop")
    return {"finish_reason": finish, "prompt_tokens": n_prompt, "completion_tokens": n, "millis": int((time.time() - t0) * 1000)}


def m_embed(_rid: str, p: dict) -> dict:
    torch = _torch()
    model = _need(("embedding",))
    tok = _state["tokenizer"]
    enc = tok(p["inputs"], padding=True, truncation=True, return_tensors="pt").to(_state["device"])
    with torch.inference_mode():
        out = model(**enc).last_hidden_state
    mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
    vec = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
    if p.get("normalize", True):
        vec = torch.nn.functional.normalize(vec, dim=-1)
    return {"vectors": vec.float().cpu().tolist(), "prompt_tokens": int(enc["attention_mask"].sum())}


def m_rerank(_rid: str, p: dict) -> dict:
    torch = _torch()
    model = _need(("reranking",))
    tok = _state["tokenizer"]
    pairs = [[p["query"], d] for d in p["documents"]]
    enc = tok(pairs, padding=True, truncation=True, return_tensors="pt").to(_state["device"])
    with torch.inference_mode():
        logits = model(**enc).logits.view(-1).float().cpu().tolist()
    return {"scores": logits}


def m_transcribe(_rid: str, p: dict) -> dict:
    torch = _torch()
    model = _need(("speech_to_text",))
    proc = _state["processor"]
    import numpy as np
    import soundfile as sf
    audio, sr = sf.read(io.BytesIO(base64.b64decode(p["audio_b64"])), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    target = proc.feature_extractor.sampling_rate
    if sr != target:
        idx = np.linspace(0, len(audio) - 1, int(len(audio) * target / sr))
        audio = np.interp(idx, np.arange(len(audio)), audio).astype("float32")
    feats = proc(audio, sampling_rate=target, return_tensors="pt").input_features.to(_state["device"], dtype=model.dtype)
    gen = {}
    if p.get("language"):
        gen["language"] = p["language"]
    with torch.inference_mode():
        ids = model.generate(feats, **gen)
    text = proc.batch_decode(ids, skip_special_tokens=True)[0]
    return {"text": text.strip(), "duration_seconds": len(audio) / target}


def m_speak(_rid: str, p: dict) -> dict:
    pipe = _need(("text_to_speech",))
    out = pipe(p["input"])
    import numpy as np
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.asarray(out["audio"]).squeeze(), int(out["sampling_rate"]), format="WAV")
    return {"wav_b64": base64.b64encode(buf.getvalue()).decode(), "sample_rate": int(out["sampling_rate"])}


def m_generate_image(rid: str, p: dict) -> dict:
    torch = _torch()
    pipe = _need(("image_generation",))
    seed = int(p["seed"]) if p.get("seed") is not None else int.from_bytes(os.urandom(4), "little")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    steps = int(p.get("steps", 30))

    def cb(_pipe, step, _t, kw):
        emit({"id": rid, "event": "progress", "step": step + 1, "total": steps})
        if is_cancelled(rid):
            _pipe._interrupt = True
        return kw

    if p.get("scheduler"):
        import diffusers
        sched_cls = getattr(diffusers, p["scheduler"], None)
        if sched_cls is None or not p["scheduler"].endswith("Scheduler"):
            raise WorkerError("invalid_request", f"unknown scheduler {p['scheduler']}")
        pipe.scheduler = sched_cls.from_config(pipe.scheduler.config)
    kwargs = dict(prompt=p["prompt"], width=int(p.get("width", 1024)), height=int(p.get("height", 1024)), num_inference_steps=steps,
                  guidance_scale=float(p.get("guidance_scale", 5.0)), generator=gen, num_images_per_prompt=int(p.get("count", 1)),
                  callback_on_step_end=cb)
    if p.get("negative_prompt"):
        kwargs["negative_prompt"] = p["negative_prompt"]
    with torch.inference_mode():
        images = pipe(**kwargs).images
    if clear_cancel(rid):
        raise WorkerError("cancelled", "cancelled")
    out = []
    for im in images:
        b = io.BytesIO()
        im.save(b, format="PNG")
        out.append({"png_b64": base64.b64encode(b.getvalue()).decode(), "seed": seed})
    return {"images": out}


def m_cancel(_rid: str, p: dict) -> dict:
    _cancelled.add(p["target"])
    return {"ok": True}


def m_unload(_rid: str, _p: dict) -> dict:
    _unload()
    return {"ok": True}


def m_code_hash(_rid: str, p: dict) -> dict:
    return {"sha256": code_hash(p["model_dir"])}


METHODS = {
    "hello": m_hello, "load": m_load, "generate": m_generate, "embed": m_embed, "rerank": m_rerank,
    "transcribe": m_transcribe, "speak": m_speak, "generate_image": m_generate_image,
    "cancel": m_cancel, "unload": m_unload, "code_hash": m_code_hash,
}
# Methods that must not block the reader (so cancel can arrive mid-run).
LONG = {"generate", "generate_image", "transcribe", "speak", "load", "embed", "rerank"}
_busy = threading.Lock()


def handle(req: dict) -> None:
    rid = str(req.get("id", ""))
    method = req.get("method")
    try:
        fn = METHODS.get(method)
        if fn is None:
            raise WorkerError("unknown_method", f"unknown method {method!r}")
        if method in LONG:
            with _busy:
                res = fn(rid, req.get("params") or {})
        else:
            res = fn(rid, req.get("params") or {})
        emit({"id": rid, "result": res})
    except WorkerError as e:
        emit({"id": rid, "error": {"kind": e.kind, "message": str(e)}})
    except MemoryError as e:
        emit({"id": rid, "error": {"kind": "out_of_memory", "message": str(e)}})
    except Exception as e:  # noqa: BLE001
        kind = "out_of_memory" if "out of memory" in str(e).lower() else "failure"
        log(traceback.format_exc())
        emit({"id": rid, "error": {"kind": kind, "message": f"{type(e).__name__}: {e}"}})


def main() -> None:
    emit({"id": "", "event": "ready", "protocol": PROTOCOL_VERSION})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            emit({"id": "", "error": {"kind": "bad_json", "message": "invalid JSON"}})
            continue
        if req.get("method") == "shutdown":
            emit({"id": str(req.get("id", "")), "result": {"ok": True}})
            break
        if req.get("method") in LONG:
            threading.Thread(target=handle, args=(req,), daemon=True).start()
        else:
            handle(req)
    _unload()


if __name__ == "__main__":
    main()
