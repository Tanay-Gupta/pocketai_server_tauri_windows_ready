//! Optional managed Transformers / Diffusers runtime.
//!
//! * Lives in `%LOCALAPPDATA%\PocketAI Server\runtimes\python\venv`, created
//!   only when the user clicks **Install** (Engine → Runtimes). The base app
//!   never needs Python.
//! * The worker runs as `python -I -u worker.py` (isolated mode: no
//!   PYTHONPATH, no user site-packages) with a scrubbed environment,
//!   `HF_HUB_OFFLINE=1`, inside a Windows Job Object with
//!   `KILL_ON_JOB_CLOSE`, so it can never outlive the app.
//! * JSON-lines IPC; every request has a timeout; crashes surface as errors
//!   and the worker is restarted on the next load.
//! * `trust_remote_code` is only enabled with a user-approved hash of the
//!   model's `.py` files; pickle weights need explicit consent.

use async_trait::async_trait;
use base64::Engine as _;
use pocketai_core::hardware::HardwareProfile;
use pocketai_core::model::*;
use pocketai_core::runtime::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio_util::sync::CancellationToken;

pub const WORKER_PY: &str = include_str!("../python/worker.py");
pub const REQUIREMENTS_CPU: &str = include_str!("../python/requirements-cpu.txt");
pub const REQUIREMENTS_CUDA: &str = include_str!("../python/requirements-cuda.txt");

/// Install profile of the managed venv. DirectML is deliberately absent: stock
/// PyTorch has no DirectML device and `torch-directml` is not wired into the
/// worker, so offering it would be a false claim (docs/PYTHON_RUNTIME.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PythonProfile { Cpu, Cuda }

impl PythonProfile {
    pub fn as_str(self) -> &'static str { match self { Self::Cpu => "cpu", Self::Cuda => "cuda" } }
    pub fn requirements(self) -> &'static str { match self { Self::Cpu => REQUIREMENTS_CPU, Self::Cuda => REQUIREMENTS_CUDA } }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "directml" => Err("The DirectML profile is not available: PyTorch has no DirectML backend and torch-directml is not implemented in this application.".into()),
            o => Err(format!("Unknown Python runtime profile '{o}' (expected cpu or cuda).")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PythonRuntimePaths {
    pub root: PathBuf,
}

impl PythonRuntimePaths {
    pub fn venv_python(&self) -> PathBuf {
        if cfg!(windows) { self.root.join("venv").join("Scripts").join("python.exe") } else { self.root.join("venv").join("bin").join("python") }
    }
    pub fn worker(&self) -> PathBuf { self.root.join("worker.py") }
    pub fn installed(&self) -> bool { self.venv_python().is_file() && self.root.join("installed.json").is_file() }
    /// Profile recorded by the last successful install (`installed.json`).
    pub fn installed_profile(&self) -> Option<PythonProfile> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(self.root.join("installed.json")).ok()?).ok()?;
        PythonProfile::parse(v["requirements"].as_str()?).ok()
    }
}

type Pending = HashMap<String, (oneshot::Sender<Result<Value, RuntimeError>>, Option<mpsc::Sender<Value>>)>;

struct Proc {
    child: Child,
    stdin: ChildStdin,
    pending: Arc<std::sync::Mutex<Pending>>,
    #[cfg(windows)]
    _job: JobHandle,
}

pub struct PythonAdapter {
    paths: PythonRuntimePaths,
    proc: Arc<Mutex<Option<Proc>>>,
    next_id: AtomicU64,
    hello: std::sync::Mutex<Option<Value>>,
}

fn kind_to_err(kind: &str, msg: String) -> RuntimeError {
    match kind {
        "out_of_memory" => RuntimeError::OutOfMemory(msg),
        "backend_unavailable" => RuntimeError::BackendUnavailable { requested: ExecutionBackend::Cuda, reason: msg },
        "cancelled" => RuntimeError::Cancelled,
        "invalid_request" | "needs_trust" | "trust_mismatch" => RuntimeError::InvalidRequest(msg),
        "runtime_missing" => RuntimeError::Unavailable(msg),
        "unsupported" => RuntimeError::Incompatible(msg),
        _ => RuntimeError::Failure(msg),
    }
}

impl PythonAdapter {
    pub fn new(paths: PythonRuntimePaths) -> Self {
        Self { paths, proc: Arc::new(Mutex::new(None)), next_id: AtomicU64::new(1), hello: std::sync::Mutex::new(None) }
    }

    /// Why CUDA is not usable, from what the worker actually reported.
    fn cuda_issue(&self, hello: Option<&Value>) -> String {
        let Some(h) = hello else { return "The Python worker has not reported its CUDA status yet.".into() };
        if h["packages"]["torch"].is_null() { return "PyTorch is not importable in the managed environment; reinstall the runtime.".into(); }
        // If the worker reported an explicit error from the kernel self-test, surface it.
        if let Some(err) = h["cuda_error"].as_str() {
            return format!("CUDA self-test failed: {err}. The GPU kernel image may not support this architecture.");
        }
        match h["torch_cuda_build"].as_str() {
            None => "The installed PyTorch is a CPU-only build. Reinstall the runtime with the CUDA profile (Engine → Runtimes).".into(),
            Some(v) => format!("PyTorch (CUDA {v} build) is installed but torch.cuda.is_available() is False: no usable NVIDIA GPU or the NVIDIA driver is older than CUDA {v} requires."),
        }
    }

    /// Build a `BackendStatus` for the CUDA backend from the cached `hello` response.
    fn cuda_backend_status(&self, hello: Option<&Value>) -> BackendStatus {
        let mut s = BackendStatus::new(ExecutionBackend::Cuda);
        s.implemented = true;
        // compiled = true: the Python runtime always ships with CUDA profile support
        // (the profile is an install-time choice, not a compile-time one).
        s.compiled = true;

        let Some(h) = hello else {
            s.detail = Some("The Python worker has not been started yet.".into());
            return s;
        };

        if h["packages"]["torch"].is_null() {
            s.detail = Some("PyTorch is not importable in the managed environment.".into());
            return s;
        }

        // deps_detected = torch was built with CUDA (non-null torch_cuda_build).
        s.deps_detected = h["torch_cuda_build"].as_str().is_some();
        if !s.deps_detected {
            s.detail = Some("The installed PyTorch is a CPU-only build; reinstall with the CUDA profile.".into());
            return s;
        }

        // initialized = the worker's real kernel self-test passed.
        let cuda_ok = h["cuda"].as_bool().unwrap_or(false);
        s.initialized = cuda_ok;

        // Surface error details.
        let cuda_error = h["cuda_error"].as_str().map(str::to_string);
        let cuda_arch_list = h["cuda_arch_list"].as_array().map(|a| {
            a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(", ")
        });
        let cuda_capability = h["cuda_capability"].as_str().map(str::to_string);

        if let Some(err) = &cuda_error { s.missing.push(format!("cuda_error: {err}")); }
        if let Some(arch) = &cuda_arch_list { s.missing.push(format!("cuda_arch_list: [{arch}]")); }
        if let Some(cap) = &cuda_capability { s.missing.push(format!("cuda_capability: sm_{}", cap.replace('.', ""))); }

        // Warn if the GPU compute capability is outside the arch list.
        if let (Some(cap), Some(arches)) = (&cuda_capability, &cuda_arch_list) {
            let sm = format!("sm_{}", cap.replace('.', ""));
            if !arches.contains(&sm.as_str()) {
                tracing::warn!(
                    "Python CUDA: GPU compute capability {} (sm_{}) is not in the torch arch list [{}]; inference may fail with 'no kernel image available'.",
                    cap, cap.replace('.', ""), arches
                );
            }
        }

        if cuda_ok {
            let detail = match (cuda_capability.as_deref(), cuda_arch_list.as_deref()) {
                (Some(cap), Some(arches)) => format!("CUDA self-test passed on sm_{} device (arch list: [{}])", cap.replace('.', ""), arches),
                (Some(cap), None) => format!("CUDA self-test passed on sm_{} device", cap.replace('.', "")),
                _ => "CUDA kernel self-test passed".into(),
            };
            s.detail = Some(detail);
        } else {
            s.detail = Some(self.cuda_issue(Some(h)));
        }
        s
    }

    async fn ensure(&self) -> RtResult<()> {
        let mut g = self.proc.lock().await;
        if let Some(p) = g.as_mut() {
            if p.child.try_wait().ok().flatten().is_none() { return Ok(()); }
            tracing::warn!("python worker exited; restarting");
        }
        if !self.paths.installed() { return Err(RuntimeError::Unavailable("The optional Transformers runtime is not installed.".into())); }
        std::fs::write(self.paths.worker(), WORKER_PY).map_err(|e| RuntimeError::Failure(e.to_string()))?;
        let mut cmd = Command::new(self.paths.venv_python());
        cmd.arg("-I").arg("-u").arg(self.paths.worker())
            .env_clear()
            .envs(minimal_env())
            .env("HF_HUB_OFFLINE", "1").env("TRANSFORMERS_OFFLINE", "1").env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("PYTHONNOUSERSITE", "1").env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        { cmd.creation_flags(0x0800_0000); } // CREATE_NO_WINDOW
        let mut child = cmd.spawn().map_err(|e| RuntimeError::Unavailable(format!("could not start Python worker: {e}")))?;
        #[cfg(windows)]
        let job = JobHandle::assign(&child).map_err(|e| RuntimeError::Failure(format!("job object: {e}")))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let pending: Arc<std::sync::Mutex<Pending>> = Default::default();
        let (ready_tx, ready_rx) = oneshot::channel::<()>();
        let pend = pending.clone();
        tokio::spawn(async move {
            let mut ready = Some(ready_tx);
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
                let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                if v.get("event").and_then(|e| e.as_str()) == Some("ready") { if let Some(r) = ready.take() { let _ = r.send(()); } continue; }
                if v.get("event").is_some() {
                    let tx = pend.lock().unwrap().get(&id).and_then(|p| p.1.clone());
                    if let Some(tx) = tx { let _ = tx.send(v).await; }
                    continue;
                }
                if let Some((done, _)) = pend.lock().unwrap().remove(&id) {
                    let r = match (v.get("result"), v.get("error")) {
                        (Some(r), _) => Ok(r.clone()),
                        (_, Some(e)) => Err(kind_to_err(e.get("kind").and_then(|k| k.as_str()).unwrap_or(""), e.get("message").and_then(|m| m.as_str()).unwrap_or("").to_string())),
                        _ => Err(RuntimeError::Failure("malformed worker response".into())),
                    };
                    let _ = done.send(r);
                }
            }
            // Worker gone: fail everything in flight.
            for (_, (done, _)) in pend.lock().unwrap().drain() { let _ = done.send(Err(RuntimeError::Failure("Python worker exited".into()))); }
        });
        tokio::spawn(async move {
            let mut l = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = l.next_line().await { tracing::info!(target: "python_worker", "{line}"); }
        });
        tokio::time::timeout(Duration::from_secs(60), ready_rx).await
            .map_err(|_| RuntimeError::Failure("Python worker did not start within 60 s".into()))?
            .map_err(|_| RuntimeError::Failure("Python worker exited during start-up".into()))?;
        *g = Some(Proc { child, stdin, pending, #[cfg(windows)] _job: job });
        Ok(())
    }

    async fn request(&self, method: &str, params: Value, events: Option<mpsc::Sender<Value>>, timeout: Duration) -> RtResult<Value> {
        self.ensure().await?;
        let id = format!("r{}", self.next_id.fetch_add(1, Ordering::Relaxed));
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.proc.lock().await;
            let p = g.as_mut().ok_or_else(|| RuntimeError::Failure("worker not running".into()))?;
            p.pending.lock().unwrap().insert(id.clone(), (tx, events));
            let line = json!({"id": id, "method": method, "params": params}).to_string() + "\n";
            p.stdin.write_all(line.as_bytes()).await.map_err(|e| RuntimeError::Failure(e.to_string()))?;
            p.stdin.flush().await.map_err(|e| RuntimeError::Failure(e.to_string()))?;
        }
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(r)) => r,
            Ok(Err(_)) => Err(RuntimeError::Failure("worker dropped the request".into())),
            Err(_) => { let _ = self.cancel_request(&id).await; Err(RuntimeError::Failure(format!("{method} timed out"))) }
        }
    }

    async fn cancel_request(&self, id: &str) -> RtResult<()> {
        let mut g = self.proc.lock().await;
        if let Some(p) = g.as_mut() {
            let line = json!({"id": "c", "method": "cancel", "params": {"target": id}}).to_string() + "\n";
            let _ = p.stdin.write_all(line.as_bytes()).await;
        }
        Ok(())
    }

    /// Forget the cached `hello` and stop the worker so a reinstall is re-probed.
    pub async fn reset(&self) { *self.hello.lock().unwrap() = None; self.shutdown().await; }

    /// Versions + CUDA availability, cached after first successful call.
    pub async fn hello(&self) -> RtResult<Value> {
        if let Some(h) = self.hello.lock().unwrap().clone() { return Ok(h); }
        let v = self.request("hello", json!({}), None, Duration::from_secs(60)).await?;
        *self.hello.lock().unwrap() = Some(v.clone());
        Ok(v)
    }

    pub async fn code_hash(&self, dir: &Path) -> RtResult<String> {
        let v = self.request("code_hash", json!({"model_dir": dir}), None, Duration::from_secs(30)).await?;
        Ok(v["sha256"].as_str().unwrap_or_default().to_string())
    }
}

fn minimal_env() -> Vec<(String, String)> {
    ["SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "CUDA_PATH", "LOCALAPPDATA", "USERPROFILE", "HOME"]
        .iter().filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), v))).collect()
}

fn task_name(t: ModelTask) -> Option<&'static str> {
    Some(match t {
        ModelTask::TextGeneration => "text_generation",
        ModelTask::VisionLanguage => "vision_language",
        ModelTask::Embedding => "embedding",
        ModelTask::Reranking => "reranking",
        ModelTask::SpeechToText => "speech_to_text",
        ModelTask::TextToSpeech => "text_to_speech",
        ModelTask::ImageGeneration => "image_generation",
        _ => return None,
    })
}

/// (task, model_type) pairs verified with a real model. Empty until the
/// Windows validation suite records passes.
pub const VERIFIED: &[(&str, &str)] = &[];

#[async_trait]
impl RuntimeAdapter for PythonAdapter {
    fn id(&self) -> RuntimeId { RuntimeId::PythonTransformers }
    fn capabilities(&self) -> RuntimeCapabilities {
        if !self.paths.installed() {
            let mut c = RuntimeCapabilities::unavailable(RuntimeId::PythonTransformers, "Optional runtime not installed (Engine → Runtimes → Install).");
            // Declared surface so the router can say "needs runtime".
            c.supported_formats = vec![ModelFormat::SafeTensors, ModelFormat::PyTorch, ModelFormat::Diffusers];
            c.supported_tasks = vec![ModelTask::TextGeneration, ModelTask::VisionLanguage, ModelTask::Embedding, ModelTask::Reranking, ModelTask::SpeechToText, ModelTask::TextToSpeech, ModelTask::ImageGeneration];
            c.supported_architectures = vec!["*".into()];
            c.unavailable_backends = vec![BackendIssue { backend: ExecutionBackend::Cuda, reason: "Optional runtime not installed.".into() }];
            return c;
        }
        let hello = self.hello.lock().unwrap().clone();
        let cuda = hello.as_ref().and_then(|h| h.get("cuda")).and_then(|v| v.as_bool()).unwrap_or(false);
        let mut backends = vec![ExecutionBackend::Cpu];
        if cuda { backends.push(ExecutionBackend::Cuda); }
        let mut unavailable_backends = vec![
            BackendIssue { backend: ExecutionBackend::DirectMl, reason: "Not implemented: PyTorch has no DirectML device and torch-directml is not part of this runtime.".into() },
            BackendIssue { backend: ExecutionBackend::Vulkan, reason: "PyTorch has no Vulkan backend.".into() },
        ];
        if !cuda { unavailable_backends.push(BackendIssue { backend: ExecutionBackend::Cuda, reason: self.cuda_issue(hello.as_ref()) }); }

        // Build per-backend verification ladders.
        let mut cpu_st = BackendStatus::new(ExecutionBackend::Cpu);
        (cpu_st.implemented, cpu_st.compiled, cpu_st.deps_detected, cpu_st.initialized) = (true, true, true, true);
        cpu_st.detail = Some("CPU is always available in the Python runtime.".into());
        let cuda_st = self.cuda_backend_status(hello.as_ref());
        let backend_status = vec![
            cpu_st,
            cuda_st,
            BackendStatus::not_implemented(ExecutionBackend::DirectMl, "PyTorch has no DirectML device; torch-directml is not part of this runtime"),
            BackendStatus::not_implemented(ExecutionBackend::Vulkan, "PyTorch has no Vulkan backend"),
        ];

        RuntimeCapabilities {
            runtime: RuntimeId::PythonTransformers,
            runtime_version: hello.as_ref().map(|h| format!("transformers {} / torch {} / diffusers {}", h["packages"]["transformers"], h["packages"]["torch"], h["packages"]["diffusers"])).unwrap_or_else(|| "not started".into()),
            available: true,
            unavailable_reason: None,
            supported_tasks: vec![ModelTask::TextGeneration, ModelTask::VisionLanguage, ModelTask::Embedding, ModelTask::Reranking, ModelTask::SpeechToText, ModelTask::TextToSpeech, ModelTask::ImageGeneration],
            supported_formats: vec![ModelFormat::SafeTensors, ModelFormat::PyTorch, ModelFormat::Diffusers],
            supported_architectures: vec!["*".into()],
            supported_backends: backends,
            unavailable_backends,
            backend_status,
            supported_quantizations: vec!["bf16".into(), "fp16".into(), "fp32".into()],
            required_native_dependencies: vec!["Managed Python venv with pinned torch/transformers/diffusers".into()],
            supports_streaming: true,
            supports_cancellation: true,
            supports_quantization: false,
            known_limitations: vec![
                "Architecture support is whatever the pinned transformers/diffusers version implements; load errors are reported verbatim.".into(),
                "CUDA needs the CUDA install profile (Engine → Runtimes); the CPU profile never uses a GPU.".into(),
                "DirectML is not supported by this runtime.".into(),
                "torch==2.7.1+cu126 covers sm_50–sm_90 (Maxwell through Hopper). Blackwell (sm_120, RTX 50 series) is NOT covered; a newer CUDA build is required.".into(),
            ],
        }
    }

    fn assess(&self, d: &ModelDescriptor, _: &HardwareProfile) -> Assessment {
        let mut reasons = vec![];
        let mut status = CompatibilityStatus::Experimental;
        if d.architecture.requires_custom_code && d.trusted_custom_code_hash.is_none() {
            status = CompatibilityStatus::NeedsTrust;
            reasons.push("Model ships custom Python code; review and trust it to run.".into());
        }
        if d.format == ModelFormat::PyTorch && d.trusted_custom_code_hash.is_none() {
            status = CompatibilityStatus::NeedsTrust;
            reasons.push("Pickle weights require explicit consent.".into());
        }
        let arch = d.architecture.model_type.clone().unwrap_or_default();
        let tasks: Vec<ModelTask> = d.tasks.iter().copied().filter(|t| task_name(*t).is_some()).collect();
        if status == CompatibilityStatus::Experimental && tasks.iter().all(|t| VERIFIED.contains(&(task_name(*t).unwrap(), arch.as_str()))) && !tasks.is_empty() {
            status = CompatibilityStatus::Ready;
        } else if status == CompatibilityStatus::Experimental {
            reasons.push(format!("{arch} via Transformers has not been verified on this build yet."));
        }
        Assessment { runtime: RuntimeId::PythonTransformers, status, tasks, reasons, backends: self.capabilities().supported_backends }
    }

    async fn load(&self, d: &ModelDescriptor, cfg: &LoadConfig) -> RtResult<Box<dyn LoadedModel>> {
        let _ = self.hello().await?;
        let task = d.tasks.iter().copied().find(|t| *t == ModelTask::VisionLanguage).or_else(|| d.tasks.iter().copied().find(|t| task_name(*t).is_some()))
            .ok_or_else(|| RuntimeError::Incompatible("no task this runtime implements".into()))?;
        let caps = self.capabilities();
        let mut fallback_note = None;
        let backend_req = match pocketai_core::backend::check_explicit(&caps, cfg.backend) {
            Ok(()) => cfg.backend,
            Err(reason) if cfg.allow_cpu_fallback => { fallback_note = Some(format!("CPU fallback: {reason}")); ExecutionBackend::Cpu }
            Err(reason) => return Err(RuntimeError::BackendUnavailable { requested: cfg.backend, reason }),
        };
        let device = if backend_req == ExecutionBackend::Cuda { "cuda" } else { "cpu" };
        let t0 = std::time::Instant::now();
        let r = self.request("load", json!({
            "model_dir": d.install_dir, "task": task_name(task), "device": device, "precision": cfg.precision,
            "cpu_offload": cfg.cpu_offload, "approved_code_hash": d.trusted_custom_code_hash,
            "allow_pickle": d.format == ModelFormat::PyTorch && d.trusted_custom_code_hash.is_some(),
        }), None, Duration::from_secs(1800)).await.map_err(|e| match e {
            RuntimeError::BackendUnavailable { reason, .. } => RuntimeError::BackendUnavailable { requested: cfg.backend, reason },
            o => o,
        })?;
        // Report what the worker actually used, not what was requested.
        let backend = match r["device"].as_str() { Some("cuda") => ExecutionBackend::Cuda, _ => ExecutionBackend::Cpu };
        if backend != backend_req {
            return Err(RuntimeError::Failure(format!("Requested device '{device}' but the worker loaded the model on '{}'.", r["device"].as_str().unwrap_or("?"))));
        }
        let mut notes = vec![format!("dtype {}", r["dtype"].as_str().unwrap_or("?"))];
        if let Some(a) = &cfg.auto_reason { notes.push(a.clone()); }
        if let Some(f) = &fallback_note { notes.push(f.clone()); }
        let report = LoadReport {
            runtime: RuntimeId::PythonTransformers, runtime_version: caps.runtime_version, requested_backend: cfg.backend, selected_backend: backend,
            device_name: self.hello.lock().unwrap().as_ref().and_then(|h| h["cuda_device"].as_str().map(str::to_string)).filter(|_| backend == ExecutionBackend::Cuda).unwrap_or_else(|| backend.label().into()),
            fell_back_to_cpu: fallback_note.is_some(),
            fallback_reason: fallback_note.as_ref().map(|n| n.trim_start_matches("CPU fallback: ").to_string()),
            // The worker reports only the device it loaded onto, not layer placement.
            layers_requested: None, layers_offloaded: None, gpu_offload_verified: None,
            gpu_layers: None, context_length: cfg.context_length, load_millis: t0.elapsed().as_millis() as u64,
            ignored_settings: vec!["gpu_layers".into(), "kv_cache_type".into()],
            notes,
        };
        let tasks = if task == ModelTask::VisionLanguage { vec![ModelTask::TextGeneration, ModelTask::VisionLanguage] } else { vec![task] };
        Ok(Box::new(PyModel { id: d.id.clone(), report, tasks, rt: self.clone_handle(), ctx: cfg.context_length.unwrap_or(4096) }))
    }

    async fn shutdown(&self) {
        let mut g = self.proc.lock().await;
        if let Some(mut p) = g.take() {
            let _ = p.stdin.write_all(b"{\"id\":\"x\",\"method\":\"shutdown\"}\n").await;
            if tokio::time::timeout(Duration::from_secs(5), p.child.wait()).await.is_err() { let _ = p.child.kill().await; }
        }
    }
}

impl PythonAdapter {
    fn clone_handle(&self) -> Arc<PythonAdapterHandle> {
        Arc::new(PythonAdapterHandle { inner: PythonAdapter { paths: self.paths.clone(), proc: self.proc.clone(), next_id: AtomicU64::new(self.next_id.fetch_add(1_000_000, Ordering::Relaxed)), hello: std::sync::Mutex::new(self.hello.lock().unwrap().clone()) } })
    }
}

pub struct PythonAdapterHandle { inner: PythonAdapter }

struct PyModel { id: String, report: LoadReport, tasks: Vec<ModelTask>, rt: Arc<PythonAdapterHandle>, ctx: u32 }

fn b64(b: &[u8]) -> String { base64::engine::general_purpose::STANDARD.encode(b) }
fn unb64(s: &str) -> RtResult<Vec<u8>> { base64::engine::general_purpose::STANDARD.decode(s).map_err(|e| RuntimeError::Failure(e.to_string())) }

#[async_trait]
impl TextGeneration for PyModel {
    fn context_length(&self) -> u32 { self.ctx }
    fn input_modalities(&self) -> Vec<Modality> { if self.tasks.contains(&ModelTask::VisionLanguage) { vec![Modality::Text, Modality::Image] } else { vec![Modality::Text] } }
    async fn count_prompt_tokens(&self, m: &[ChatMessage]) -> RtResult<u32> { Ok(m.iter().map(|x| x.plain_text().len() as u32 / 4).sum()) }
    async fn generate(&self, req: GenerationRequest, sink: mpsc::Sender<GenerationEvent>, cancel: CancellationToken) -> RtResult<()> {
        let msgs: Vec<Value> = req.messages.iter().map(|m| json!({
            "role": match m.role { ChatRole::System => "system", ChatRole::User => "user", ChatRole::Assistant => "assistant", ChatRole::Tool => "tool" },
            "content": m.content.iter().map(|p| match p { ContentPart::Text { text } => json!({"type":"text","text":text}), ContentPart::Image { bytes } => json!({"type":"image","b64": b64(bytes)}), ContentPart::Audio { .. } => json!({"type":"text","text":""}) }).collect::<Vec<_>>()
        })).collect();
        let (etx, mut erx) = mpsc::channel::<Value>(64);
        let fwd_sink = sink.clone();
        let fwd = tokio::spawn(async move { while let Some(e) = erx.recv().await { if let Some(t) = e["text"].as_str() { let _ = fwd_sink.send(GenerationEvent::Token { text: t.to_string() }).await; } } });
        let rt = self.rt.clone();
        let fut = rt.inner.request("generate", json!({"messages": msgs, "max_tokens": req.max_tokens, "temperature": req.temperature, "top_p": req.top_p, "seed": req.seed}), Some(etx), Duration::from_secs(3600));
        tokio::pin!(fut);
        let cancel_once = async { cancel.cancelled().await };
        tokio::pin!(cancel_once);
        let mut sent_cancel = false;
        let r = loop {
            tokio::select! {
                r = &mut fut => break r,
                _ = &mut cancel_once, if !sent_cancel => {
                    sent_cancel = true;
                    // The id is not known here; cancel the in-flight generate by
                    // broadcasting to all — the worker runs one long task at a time.
                    let _ = rt.inner.request("cancel", json!({"target": "*"}), None, Duration::from_secs(5)).await;
                }
            }
        }?;
        let _ = fwd.await;
        let finish = match r["finish_reason"].as_str() { Some("length") => FinishReason::Length, Some("cancelled") => FinishReason::Cancelled, _ => FinishReason::Stop };
        let _ = sink.send(GenerationEvent::Done { finish_reason: finish, prompt_tokens: r["prompt_tokens"].as_u64().unwrap_or(0) as u32, completion_tokens: r["completion_tokens"].as_u64().unwrap_or(0) as u32, millis: r["millis"].as_u64().unwrap_or(0) }).await;
        Ok(())
    }
}

#[async_trait]
impl Embedding for PyModel {
    fn dimensions(&self) -> usize { 0 }
    async fn embed(&self, inputs: Vec<String>) -> RtResult<EmbeddingOutput> {
        let r = self.rt.inner.request("embed", json!({"inputs": inputs, "normalize": true}), None, Duration::from_secs(600)).await?;
        let vectors: Vec<Vec<f32>> = serde_json::from_value(r["vectors"].clone()).map_err(|e| RuntimeError::Failure(e.to_string()))?;
        Ok(EmbeddingOutput { dimensions: vectors.first().map(|v| v.len()).unwrap_or(0), vectors, normalized: true, prompt_tokens: r["prompt_tokens"].as_u64().unwrap_or(0) as u32 })
    }
}

#[async_trait]
impl Reranker for PyModel {
    async fn rerank(&self, query: String, documents: Vec<String>) -> RtResult<Vec<RerankScore>> {
        let r = self.rt.inner.request("rerank", json!({"query": query, "documents": documents}), None, Duration::from_secs(600)).await?;
        let scores: Vec<f32> = serde_json::from_value(r["scores"].clone()).map_err(|e| RuntimeError::Failure(e.to_string()))?;
        let mut v: Vec<RerankScore> = scores.into_iter().enumerate().map(|(index, score)| RerankScore { index, score }).collect();
        v.sort_by(|a, b| b.score.total_cmp(&a.score));
        Ok(v)
    }
}

#[async_trait]
impl SpeechToText for PyModel {
    async fn transcribe(&self, req: TranscriptionRequest, _c: CancellationToken) -> RtResult<Transcription> {
        let r = self.rt.inner.request("transcribe", json!({"audio_b64": b64(&req.audio), "language": req.language}), None, Duration::from_secs(1800)).await?;
        Ok(Transcription { text: r["text"].as_str().unwrap_or("").to_string(), language: req.language, duration_seconds: r["duration_seconds"].as_f64().map(|d| d as f32) })
    }
}

#[async_trait]
impl TextToSpeech for PyModel {
    async fn synthesize(&self, req: SpeechRequest, _c: CancellationToken) -> RtResult<SpeechAudio> {
        let r = self.rt.inner.request("speak", json!({"input": req.input, "voice": req.voice}), None, Duration::from_secs(600)).await?;
        Ok(SpeechAudio { wav_bytes: unb64(r["wav_b64"].as_str().unwrap_or(""))?, sample_rate: r["sample_rate"].as_u64().unwrap_or(0) as u32 })
    }
}

#[async_trait]
impl ImageGeneration for PyModel {
    async fn generate_images(&self, req: ImageGenerationRequest, progress: mpsc::Sender<(u32, u32)>, cancel: CancellationToken) -> RtResult<Vec<GeneratedImage>> {
        let (etx, mut erx) = mpsc::channel::<Value>(64);
        let fwd = tokio::spawn(async move { while let Some(e) = erx.recv().await { let _ = progress.send((e["step"].as_u64().unwrap_or(0) as u32, e["total"].as_u64().unwrap_or(0) as u32)).await; } });
        let rt = self.rt.clone();
        let params = json!({"prompt": req.prompt, "negative_prompt": req.negative_prompt, "width": req.width, "height": req.height, "steps": req.steps, "guidance_scale": req.guidance_scale, "seed": req.seed, "scheduler": req.scheduler, "count": req.count});
        let fut = rt.inner.request("generate_image", params, Some(etx), Duration::from_secs(3600));
        tokio::pin!(fut);
        let r = tokio::select! {
            r = &mut fut => r,
            _ = cancel.cancelled() => { let _ = rt.inner.request("cancel", json!({"target": "*"}), None, Duration::from_secs(5)).await; fut.await }
        }?;
        let _ = fwd.await;
        r["images"].as_array().unwrap_or(&vec![]).iter().map(|i| Ok(GeneratedImage { png_bytes: unb64(i["png_b64"].as_str().unwrap_or(""))?, seed: i["seed"].as_u64().unwrap_or(0) })).collect()
    }
}

#[async_trait]
impl LoadedModel for PyModel {
    fn model_id(&self) -> &str { &self.id }
    fn report(&self) -> &LoadReport { &self.report }
    fn tasks(&self) -> Vec<ModelTask> { self.tasks.clone() }
    fn as_text_generation(&self) -> Option<&dyn TextGeneration> { self.tasks.contains(&ModelTask::TextGeneration).then_some(self as &dyn TextGeneration) }
    fn as_embedding(&self) -> Option<&dyn Embedding> { self.tasks.contains(&ModelTask::Embedding).then_some(self as &dyn Embedding) }
    fn as_reranker(&self) -> Option<&dyn Reranker> { self.tasks.contains(&ModelTask::Reranking).then_some(self as &dyn Reranker) }
    fn as_speech_to_text(&self) -> Option<&dyn SpeechToText> { self.tasks.contains(&ModelTask::SpeechToText).then_some(self as &dyn SpeechToText) }
    fn as_text_to_speech(&self) -> Option<&dyn TextToSpeech> { self.tasks.contains(&ModelTask::TextToSpeech).then_some(self as &dyn TextToSpeech) }
    fn as_image_generation(&self) -> Option<&dyn ImageGeneration> { self.tasks.contains(&ModelTask::ImageGeneration).then_some(self as &dyn ImageGeneration) }
    async fn unload(&self) -> RtResult<()> { self.rt.inner.request("unload", json!({}), None, Duration::from_secs(60)).await.map(|_| ()) }
}

// ------------------------------------------------------------------ install

// Validation script run once after pip install. Imports the installed packages
// and reports versions + CUDA availability. Runs the same kernel self-test as
// the worker so the install step honestly records whether GPU inference will
// actually work, not just whether the driver answered.
const VALIDATE_PY: &str = "import json,sys\n\
r={'python':sys.version.split()[0]}\n\
import torch,transformers,diffusers,accelerate,safetensors\n\
r['torch']=torch.__version__\n\
r['transformers']=transformers.__version__\n\
r['diffusers']=diffusers.__version__\n\
r['torch_cuda_build']=getattr(torch.version,'cuda',None)\n\
r['cuda_available']=bool(torch.cuda.is_available())\n\
r['cuda_device']=torch.cuda.get_device_name(0) if r['cuda_available'] else None\n\
r['cuda_self_test']=None\n\
r['cuda_error']=None\n\
if r['cuda_available']:\n\
  try:\n\
    import torch as _t\n\
    _g=_t.Generator().manual_seed(7)\n\
    _a=_t.randn(64,64,generator=_g)\n\
    _b=_t.randn(64,64,generator=_g)\n\
    _want=_a@_b\n\
    _got=(_a.to('cuda')@_b.to('cuda'))\n\
    _t.cuda.synchronize()\n\
    if _t.allclose(_got.cpu(),_want,atol=1e-3,rtol=1e-3):\n\
      r['cuda_self_test']=True\n\
    else:\n\
      r['cuda_self_test']=False\n\
      r['cuda_error']='GPU matmul result differs from CPU reference'\n\
  except Exception as _e:\n\
    r['cuda_self_test']=False\n\
    r['cuda_error']=f'{type(_e).__name__}: {_e}'\n\
print('POCKETAI_VALIDATE '+json.dumps(r))\n";

/// Creates the managed venv from a user-selected base interpreter (3.10–3.12)
/// and installs the pinned requirements for `profile`. Streams pip output
/// lines to `log`. Installed packages are imported afterwards; the profile is
/// only recorded in `installed.json` if that validation passes.
///
/// Switching profiles recreates the venv: pip treats `torch==2.7.1` as already
/// satisfied by `2.7.1+cu126` (and vice versa), so an in-place switch would
/// silently keep the wrong build.
pub async fn install(paths: &PythonRuntimePaths, base_python: &Path, profile: PythonProfile, log: mpsc::Sender<String>, cancel: CancellationToken) -> anyhow::Result<()> {
    std::fs::create_dir_all(&paths.root)?;
    let ver = Command::new(base_python).args(["-c", "import sys;print('%d.%d'%sys.version_info[:2])"]).output().await
        .map_err(|e| anyhow::anyhow!("could not run {}: {e}", base_python.display()))?;
    let v = String::from_utf8_lossy(&ver.stdout).trim().to_string();
    anyhow::ensure!(["3.10", "3.11", "3.12"].contains(&v.as_str()), "Python {v} is not supported; use 3.10–3.12 (64-bit).");
    if profile == PythonProfile::Cuda {
        anyhow::ensure!(cfg!(windows) || cfg!(target_os = "linux"), "The CUDA profile is only available on Windows and Linux.");
    }
    if paths.installed_profile().is_some_and(|p| p != profile) || (paths.root.join("venv").exists() && !paths.installed()) {
        let _ = log.send(format!("Recreating the managed environment for the {} profile…", profile.as_str())).await;
        let _ = std::fs::remove_file(paths.root.join("installed.json"));
        std::fs::remove_dir_all(paths.root.join("venv")).map_err(|e| anyhow::anyhow!("could not remove the old environment: {e}"))?;
    }
    std::fs::write(paths.root.join("requirements.txt"), profile.requirements())?;
    let venv = paths.root.join("venv").to_string_lossy().to_string();
    let reqs = paths.root.join("requirements.txt").to_string_lossy().to_string();
    let steps: Vec<(PathBuf, Vec<String>)> = vec![
        (base_python.to_path_buf(), vec!["-m".into(), "venv".into(), venv]),
        (paths.venv_python(), vec!["-m".into(), "pip".into(), "install".into(), "--upgrade".into(), "pip==25.1.1".into()]),
        (paths.venv_python(), vec!["-m".into(), "pip".into(), "install".into(), "--no-input".into(), "-r".into(), reqs]),
    ];
    for (exe, args) in steps {
        let mut c = Command::new(&exe);
        c.args(&args).env("PIP_DISABLE_PIP_VERSION_CHECK", "1").stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
        #[cfg(windows)]
        { c.creation_flags(0x0800_0000); }
        let mut child = c.spawn().map_err(|e| anyhow::anyhow!("could not start {}: {e}", exe.display()))?;
        let out = child.stdout.take().unwrap();
        let err = child.stderr.take().unwrap();
        let (l2, l3) = (log.clone(), log.clone());
        tokio::spawn(async move { let mut l = BufReader::new(out).lines(); while let Ok(Some(x)) = l.next_line().await { let _ = l2.send(x).await; } });
        tokio::spawn(async move { let mut l = BufReader::new(err).lines(); while let Ok(Some(x)) = l.next_line().await { let _ = l3.send(x).await; } });
        let st = tokio::select! { s = child.wait() => s?, _ = cancel.cancelled() => { let _ = child.kill().await; anyhow::bail!("cancelled") } };
        anyhow::ensure!(st.success(), "`{} {}` failed (exit {}). See the log above; common causes: no network, a blocked PyTorch index (download.pytorch.org), or no wheel for this Python version.", exe.display(), args.join(" "), st.code().map(|c| c.to_string()).unwrap_or_else(|| "signal".into()));
    }
    // Validate by importing what was installed, with the same isolation flags as the worker.
    let mut vc = Command::new(paths.venv_python());
    vc.args(["-I", "-c", VALIDATE_PY]).env("PYTHONNOUSERSITE", "1").kill_on_drop(true);
    #[cfg(windows)]
    { vc.creation_flags(0x0800_0000); }
    let out = vc.output().await.map_err(|e| anyhow::anyhow!("could not run the installed Python: {e}"))?;
    anyhow::ensure!(out.status.success(), "The packages installed but could not be imported:\n{}", String::from_utf8_lossy(&out.stderr).lines().rev().take(8).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n"));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let info: Value = stdout.lines().find_map(|l| l.strip_prefix("POCKETAI_VALIDATE ")).and_then(|j| serde_json::from_str(j).ok())
        .ok_or_else(|| anyhow::anyhow!("The validation script produced no result."))?;
    if profile == PythonProfile::Cuda {
        let build = info["torch_cuda_build"].as_str();
        anyhow::ensure!(build.is_some(), "The CUDA profile installed a CPU-only PyTorch ({}). Check that download.pytorch.org/whl/cu126 is reachable and that Python is 64-bit 3.10–3.12.", info["torch"]);
        if info["cuda_available"] == true {
            // Report self-test result honestly: driver availability alone is not enough.
            match info["cuda_self_test"].as_bool() {
                Some(true) => {
                    let _ = log.send(format!(
                        "CUDA self-test passed: PyTorch CUDA {} sees {}. GPU inference is ready.",
                        build.unwrap_or("?"), info["cuda_device"].as_str().unwrap_or("?")
                    )).await;
                }
                Some(false) => {
                    let err = info["cuda_error"].as_str().unwrap_or("unknown error");
                    let _ = log.send(format!(
                        "WARNING: PyTorch CUDA {} sees {} but the GPU kernel self-test FAILED: {}. \
                         The runtime will install but GPU inference may not work on this machine. \
                         See docs/CUDA_BUILD.md for the sm_50-sm_90 coverage limit.",
                        build.unwrap_or("?"), info["cuda_device"].as_str().unwrap_or("?"), err
                    )).await;
                }
                None => {
                    // No GPU present — self-test was not run. This is not an error.
                    let _ = log.send(format!(
                        "CUDA check: PyTorch CUDA {} installed but no GPU was detected; self-test skipped. \
                         The runtime will work on CPU until a compatible NVIDIA GPU is available.",
                        build.unwrap_or("?")
                    )).await;
                }
            }
        } else {
            let _ = log.send(format!("WARNING: PyTorch CUDA {} is installed but torch.cuda.is_available() is False. The runtime will work on the CPU only until a compatible NVIDIA driver/GPU is available.", build.unwrap_or("?"))).await;
        }
    }
    std::fs::write(paths.root.join("installed.json"), json!({"requirements": profile.as_str(), "python": v, "torch": info["torch"], "torch_cuda_build": info["torch_cuda_build"], "validated": true}).to_string())?;
    Ok(())
}

// ------------------------------------------------------------------ Windows job object

#[cfg(windows)]
struct JobHandle(windows_sys::Win32::Foundation::HANDLE);
#[cfg(windows)]
unsafe impl Send for JobHandle {}
#[cfg(windows)]
unsafe impl Sync for JobHandle {}
#[cfg(windows)]
impl JobHandle {
    fn assign(child: &Child) -> std::io::Result<Self> {
        use windows_sys::Win32::System::JobObjects::*;
        use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE};
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() { return Err(std::io::Error::last_os_error()); }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info as *const _ as *const _, std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32);
            let pid = child.id().ok_or_else(|| std::io::Error::other("child has no pid"))?;
            let h = OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid);
            if h.is_null() || AssignProcessToJobObject(job, h) == 0 { return Err(std::io::Error::last_os_error()); }
            windows_sys::Win32::Foundation::CloseHandle(h);
            Ok(Self(job))
        }
    }
}
#[cfg(windows)]
impl Drop for JobHandle {
    fn drop(&mut self) { unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0); } }
}
