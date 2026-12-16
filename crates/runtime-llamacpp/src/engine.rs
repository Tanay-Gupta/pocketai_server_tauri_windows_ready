//! The only file that touches `llama-cpp-2` APIs. When bumping the crate,
//! fix compile errors here; nothing else depends on its types.

use async_trait::async_trait;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use pocketai_core::model::*;
use pocketai_core::runtime::*;
use std::num::NonZeroU32;
use std::sync::mpsc as smpsc;
use std::sync::OnceLock;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();

fn backend() -> Result<&'static LlamaBackend, RuntimeError> {
    BACKEND
        .get_or_init(|| {
            llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
            LlamaBackend::init().map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| RuntimeError::Unavailable(format!("llama.cpp backend init failed: {e}")))
}

pub struct Device {
    /// ggml device index (what `LlamaModelParams::with_devices` takes).
    pub index: usize,
    pub backend: ExecutionBackend,
    pub name: String,
    pub free: u64,
    pub total: u64,
}

pub fn version() -> String {
    format!("llama-cpp-2 {}", env!("CARGO_PKG_VERSION"))
}

pub fn devices() -> Vec<Device> {
    if backend().is_err() { return vec![]; }
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter_map(|d| {
            let b = d.backend.to_ascii_lowercase();
            let backend = if b.contains("vulkan") { ExecutionBackend::Vulkan } else if b.contains("cuda") { ExecutionBackend::Cuda } else if b.contains("cpu") { ExecutionBackend::Cpu } else { return None };
            Some(Device { index: d.index, backend, name: format!("{} ({})", d.description, d.name), free: d.memory_free as u64, total: d.memory_total as u64 })
        })
        .collect()
}

enum Cmd {
    Generate { req: GenerationRequest, sink: mpsc::Sender<GenerationEvent>, cancel: CancellationToken, reply: oneshot::Sender<RtResult<()>> },
    CountTokens { messages: Vec<ChatMessage>, reply: oneshot::Sender<RtResult<u32>> },
    Embed { inputs: Vec<String>, reply: oneshot::Sender<RtResult<EmbeddingOutput>> },
    Shutdown,
}

pub struct LlamaModelHandle {
    id: String,
    tx: smpsc::Sender<Cmd>,
    thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    report: LoadReport,
    tasks: Vec<ModelTask>,
    ctx_len: u32,
    dims: usize,
}

struct Loaded {
    report: LoadReport,
    ctx_len: u32,
    dims: usize,
}

impl LlamaModelHandle {
    pub async fn spawn(d: ModelDescriptor, cfg: LoadConfig, available: Vec<ExecutionBackend>) -> RtResult<Self> {
        let (tx, rx) = smpsc::channel::<Cmd>();
        let (ready_tx, ready_rx) = oneshot::channel::<RtResult<Loaded>>();
        let desc = d.clone();
        let embedding_mode = d.tasks.iter().any(|t| matches!(t, ModelTask::Embedding | ModelTask::Reranking)) && !d.tasks.contains(&ModelTask::TextGeneration);
        let thread = std::thread::Builder::new()
            .name(format!("llama:{}", d.id))
            .stack_size(8 << 20)
            .spawn(move || worker(desc, cfg, available, embedding_mode, rx, ready_tx))
            .map_err(|e| RuntimeError::Failure(e.to_string()))?;
        let loaded = ready_rx.await.map_err(|_| RuntimeError::Failure("llama.cpp worker exited during load".into()))??;
        let tasks = d.tasks.iter().copied().filter(|t| if embedding_mode { matches!(t, ModelTask::Embedding | ModelTask::Reranking) } else { *t == ModelTask::TextGeneration }).collect();
        Ok(Self { id: d.id, tx, thread: std::sync::Mutex::new(Some(thread)), report: loaded.report, tasks, ctx_len: loaded.ctx_len, dims: loaded.dims })
    }

    async fn call<T>(&self, f: impl FnOnce(oneshot::Sender<RtResult<T>>) -> Cmd) -> RtResult<T> {
        let (rtx, rrx) = oneshot::channel();
        self.tx.send(f(rtx)).map_err(|_| RuntimeError::Failure("model worker is not running".into()))?;
        rrx.await.map_err(|_| RuntimeError::Failure("model worker stopped".into()))?
    }
}

fn resolve_paths(d: &ModelDescriptor) -> RtResult<std::path::PathBuf> {
    let first = d.files.iter().filter(|f| matches!(f.role, FileRole::Weights | FileRole::WeightsShard)).min_by(|a, b| a.path.cmp(&b.path))
        .ok_or_else(|| RuntimeError::Incompatible("no GGUF weights".into()))?;
    let p = std::path::Path::new(&d.install_dir).join(&first.path);
    if !p.is_file() { return Err(RuntimeError::Failure(format!("model file is missing: {}", p.display()))); }
    Ok(p)
}

fn kv_type(k: KvCacheType) -> llama_cpp_2::context::params::KvCacheType {
    use llama_cpp_2::context::params::KvCacheType as K;
    match k { KvCacheType::F16 => K::F16, KvCacheType::Q8_0 => K::Q8_0, KvCacheType::Q4_0 => K::Q4_0 }
}

fn worker(d: ModelDescriptor, cfg: LoadConfig, available: Vec<ExecutionBackend>, embedding: bool, rx: smpsc::Receiver<Cmd>, ready: oneshot::Sender<RtResult<Loaded>>) {
    let t0 = Instant::now();
    let backend = match backend() { Ok(b) => b, Err(e) => { let _ = ready.send(Err(e)); return; } };
    let path = match resolve_paths(&d) { Ok(p) => p, Err(e) => { let _ = ready.send(Err(e)); return; } };

    let mut notes = vec![];
    let (selected, fell_back) = if available.contains(&cfg.backend) { (cfg.backend, false) } else { (ExecutionBackend::Cpu, true) };
    let fallback_reason = fell_back.then(|| format!("{} is not available in this build or on this machine", cfg.backend.label()));
    if fell_back { notes.push(format!("{} is not available; running on CPU because CPU fallback is enabled.", cfg.backend.label())); }
    let gpu_layers = if selected == ExecutionBackend::Cpu { 0 } else { cfg.gpu_layers.unwrap_or(u32::MAX >> 1) };

    let mut mp = LlamaModelParams::default().with_n_gpu_layers(gpu_layers);
    if !cfg.use_mmap { mp = mp.with_use_mmap(false); }

    // A build can contain several GPU backends (e.g. CUDA + Vulkan). llama.cpp
    // would otherwise spread layers over *all* of them, so pin the model to
    // the devices of the backend the user (or Automatic) selected.
    let gpu_devices: Vec<Device> = if selected == ExecutionBackend::Cpu { vec![] } else { devices().into_iter().filter(|x| x.backend == selected).collect() };
    if selected != ExecutionBackend::Cpu {
        if gpu_devices.is_empty() {
            let _ = ready.send(Err(RuntimeError::BackendUnavailable { requested: selected, reason: format!("llama.cpp enumerated no {} device", selected.label()) }));
            return;
        }
        let idx: Vec<usize> = gpu_devices.iter().map(|x| x.index).collect();
        mp = match mp.with_devices(&idx) {
            Ok(m) => m,
            Err(e) => { let _ = ready.send(Err(RuntimeError::Failure(format!("could not select {} devices: {e}", selected.label())))); return; }
        };
    }
    let free_before: u64 = gpu_devices.iter().map(|x| x.free).sum();

    let model = match LlamaModel::load_from_file(backend, &path, &mp) {
        Ok(m) => m,
        Err(e) => {
            let msg = e.to_string();
            let low = msg.to_ascii_lowercase();
            let err = if selected != ExecutionBackend::Cpu && (low.contains("alloc") || low.contains("out of memory") || low.contains("memory")) {
                RuntimeError::OutOfMemory(format!("{} ran out of device memory loading this model ({msg}). Lower GPU layers or context length, or pick a smaller quantization.", selected.label()))
            } else if low.contains("alloc") || low.contains("memory") {
                RuntimeError::OutOfMemory(msg)
            } else {
                RuntimeError::Failure(format!("llama.cpp could not load this GGUF on {}: {msg}", selected.label()))
            };
            let _ = ready.send(Err(err));
            return;
        }
    };
    let train_ctx = model.n_ctx_train();
    let ctx_len = cfg.context_length.unwrap_or(8192).min(train_ctx.max(512));
    let threads = cfg.threads.map(|t| t as i32).unwrap_or_else(|| std::thread::available_parallelism().map(|n| (n.get() as i32 / 2).max(1)).unwrap_or(4));
    // Quantized KV needs flash attention; with FA off force f16 (Flutter rule).
    let kv = if cfg.flash_attention { cfg.kv_cache_type } else { KvCacheType::F16 };
    let mut cp = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(ctx_len))
        .with_n_batch(ctx_len.min(2048))
        .with_n_ubatch(512)
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_type_k(kv_type(kv))
        .with_type_v(kv_type(kv));
    if embedding { cp = cp.with_embeddings(true).with_n_ubatch(ctx_len.min(2048)); }
    let mut ctx = match model.new_context(backend, cp) {
        Ok(c) => c,
        Err(e) => { let _ = ready.send(Err(RuntimeError::OutOfMemory(format!("could not allocate a {ctx_len}-token context: {e}")))); return; }
    };
    let device_name = if selected == ExecutionBackend::Cpu { "CPU".to_string() } else { gpu_devices.iter().map(|x| x.name.clone()).collect::<Vec<_>>().join(" + ") };
    // Offload check: the free memory of the selected devices must have dropped.
    // This is a measurement, not the requested layer count.
    let mut gpu_offload_verified: Option<bool> = None;
    if selected != ExecutionBackend::Cpu {
        let after: u64 = devices().into_iter().filter(|x| x.backend == selected).map(|x| x.free).sum();
        let used = free_before.saturating_sub(after);
        let layers = gpu_layers.min(model.n_layer());
        if layers > 0 { gpu_offload_verified = Some(used >= (64 << 20)); }
        if layers > 0 && used < (64 << 20) {
            notes.push(format!("Warning: {} reported no measurable device-memory increase after loading ({} layers requested). The model may not actually be on the GPU.", selected.label(), layers));
        } else if layers > 0 {
            notes.push(format!("Measured {:.0} MiB of {} device memory in use after load ({} of {} layers requested on GPU).", used as f64 / 1048576.0, selected.label(), layers, model.n_layer()));
        }
    }
    if let Some(r) = &cfg.auto_reason { notes.insert(0, r.clone()); }
    let dims = model.n_embd() as usize;
    let template = model.chat_template(None).ok();
    if template.is_none() && !embedding { notes.push("This GGUF has no chat template; ChatML is used.".into()); }
    let report = LoadReport {
        runtime: RuntimeId::LlamaCpp, runtime_version: version(), requested_backend: cfg.backend, selected_backend: selected, device_name,
        fell_back_to_cpu: fell_back, fallback_reason,
        layers_requested: Some(if selected == ExecutionBackend::Cpu { 0 } else { gpu_layers.min(model.n_layer()) }),
        // llama.cpp does not report how many layers were actually placed; only memory growth is measured.
        layers_offloaded: None, gpu_offload_verified,
        gpu_layers: Some(if selected == ExecutionBackend::Cpu { 0 } else { gpu_layers.min(model.n_layer()) }),
        context_length: Some(ctx_len), load_millis: t0.elapsed().as_millis() as u64,
        ignored_settings: [cfg.precision.as_ref().map(|_| "precision".to_string()), cfg.cpu_offload.then(|| "cpu_offload".to_string())].into_iter().flatten().collect(),
        notes,
    };
    if ready.send(Ok(Loaded { report, ctx_len, dims })).is_err() { return; }

    let render = |messages: &[ChatMessage]| -> RtResult<String> {
        let msgs: Vec<LlamaChatMessage> = messages.iter().map(|m| {
            let role = match m.role { ChatRole::System => "system", ChatRole::User => "user", ChatRole::Assistant => "assistant", ChatRole::Tool => "tool" };
            LlamaChatMessage::new(role.into(), m.plain_text()).map_err(|e| RuntimeError::InvalidRequest(e.to_string()))
        }).collect::<Result<_, _>>()?;
        if let Some(t) = &template {
            if let Ok(s) = model.apply_chat_template(t, &msgs, true) { return Ok(s); }
        }
        let mut s = String::new();
        for m in messages {
            let role = match m.role { ChatRole::System => "system", ChatRole::User => "user", ChatRole::Assistant => "assistant", ChatRole::Tool => "tool" };
            s.push_str(&format!("<|im_start|>{role}\n{}<|im_end|>\n", m.plain_text()));
        }
        s.push_str("<|im_start|>assistant\n");
        Ok(s)
    };

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Cmd::Shutdown => break,
            Cmd::CountTokens { messages, reply } => {
                let r = render(&messages).map(|p| model.vocab().tokenize(p.as_bytes(), true, true).len() as u32);
                let _ = reply.send(r);
            }
            Cmd::Generate { req, sink, cancel, reply } => {
                let r = (|| -> RtResult<()> {
                    if req.messages.iter().any(|m| m.has_images()) {
                        return Err(RuntimeError::InvalidRequest("This model is loaded without image support.".into()));
                    }
                    let started = Instant::now();
                    let prompt = render(&req.messages)?;
                    let tokens = model.vocab().tokenize(prompt.as_bytes(), true, true);
                    let n_prompt = tokens.len() as u32;
                    if n_prompt + 8 >= ctx_len {
                        return Err(RuntimeError::InvalidRequest(format!("Prompt is {n_prompt} tokens; the loaded context is {ctx_len}.")));
                    }
                    let budget = (ctx_len - n_prompt).min(req.max_tokens.unwrap_or(u32::MAX));
                    ctx.clear_kv_cache();
                    let n_batch = ctx_len.min(2048) as usize;
                    let mut batch = LlamaBatch::new(n_batch, 1);
                    for (ci, chunk) in tokens.chunks(n_batch).enumerate() {
                        batch.clear();
                        let last_chunk = (ci + 1) * n_batch >= tokens.len();
                        for (j, t) in chunk.iter().enumerate() {
                            let pos = (ci * n_batch + j) as i32;
                            batch.add(*t, pos, &[0], last_chunk && j == chunk.len() - 1).map_err(|e| RuntimeError::Failure(e.to_string()))?;
                        }
                        ctx.decode(&mut batch).map_err(|e| RuntimeError::Failure(format!("decode failed: {e}")))?;
                        if cancel.is_cancelled() { break; }
                    }
                    let mut chain = vec![];
                    let temp = req.temperature.unwrap_or(0.7);
                    if temp <= 0.0 { chain.push(LlamaSampler::greedy()); } else {
                        if let Some(k) = req.top_k { chain.push(LlamaSampler::top_k(k as i32)); }
                        chain.push(LlamaSampler::top_p(req.top_p.unwrap_or(0.95), 1));
                        chain.push(LlamaSampler::temp(temp));
                        chain.push(LlamaSampler::dist(req.seed.unwrap_or_else(rand_seed) as u32));
                    }
                    if let Some(schema) = &req.json_schema {
                        let grammar = llama_cpp_2::json_schema_to_grammar(&schema.to_string()).map_err(|e| RuntimeError::InvalidRequest(format!("unsupported JSON schema: {e}")))?;
                        let g = LlamaSampler::grammar(&model, &grammar, "root").map_err(|e| RuntimeError::InvalidRequest(e.to_string()))?;
                        chain.insert(0, g);
                    }
                    let mut sampler = LlamaSampler::chain_simple(chain);
                    let mut pos = n_prompt as i32;
                    let mut produced = 0u32;
                    let mut text = String::new();
                    let mut pending: Vec<u8> = vec![];
                    let mut finish = FinishReason::Length;
                    while produced < budget {
                        if cancel.is_cancelled() { finish = FinishReason::Cancelled; break; }
                        let tok = sampler.sample(&ctx, batch.n_tokens() - 1);
                        sampler.accept(tok);
                        if model.vocab().is_eog(tok) { finish = FinishReason::Stop; break; }
                        produced += 1;
                        let bytes = model.vocab().token_to_piece(tok, true, None);
                        pending.extend_from_slice(&bytes);
                        // Emit only complete UTF-8.
                        let valid = match std::str::from_utf8(&pending) { Ok(_) => pending.len(), Err(e) => e.valid_up_to() };
                        if valid > 0 {
                            let piece = String::from_utf8_lossy(&pending[..valid]).into_owned();
                            pending.drain(..valid);
                            text.push_str(&piece);
                            if let Some(stop) = req.stop.iter().find(|s| !s.is_empty() && text.ends_with(s.as_str())) {
                                let keep = piece.len().saturating_sub(stop.len());
                                if keep > 0 { let _ = sink.blocking_send(GenerationEvent::Token { text: piece[..keep].to_string() }); }
                                finish = FinishReason::Stop;
                                break;
                            }
                            if sink.blocking_send(GenerationEvent::Token { text: piece }).is_err() { finish = FinishReason::Cancelled; break; }
                        }
                        batch.clear();
                        batch.add(tok, pos, &[0], true).map_err(|e| RuntimeError::Failure(e.to_string()))?;
                        pos += 1;
                        ctx.decode(&mut batch).map_err(|e| RuntimeError::Failure(format!("decode failed: {e}")))?;
                    }
                    let _ = sink.blocking_send(GenerationEvent::Done { finish_reason: finish, prompt_tokens: n_prompt, completion_tokens: produced, millis: started.elapsed().as_millis() as u64 });
                    Ok(())
                })();
                let _ = reply.send(r);
            }
            Cmd::Embed { inputs, reply } => {
                let r = (|| -> RtResult<EmbeddingOutput> {
                    if !embedding { return Err(RuntimeError::InvalidRequest("The loaded model was not loaded for embeddings.".into())); }
                    let mut vectors = vec![];
                    let mut total = 0u32;
                    for input in &inputs {
                        let toks = model.vocab().tokenize(input.as_bytes(), true, true);
                        if toks.len() as u32 > ctx_len { return Err(RuntimeError::InvalidRequest(format!("Input is {} tokens; limit is {ctx_len}.", toks.len()))); }
                        total += toks.len() as u32;
                        ctx.clear_kv_cache();
                        let mut batch = LlamaBatch::new(toks.len().max(1), 1);
                        batch.add_sequence(&toks, 0, false).map_err(|e| RuntimeError::Failure(e.to_string()))?;
                        ctx.decode(&mut batch).map_err(|e| RuntimeError::Failure(e.to_string()))?;
                        let emb = ctx.embeddings_seq_ith(0).map_err(|e| RuntimeError::Failure(e.to_string()))?;
                        let norm = emb.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                        vectors.push(emb.iter().map(|x| x / norm).collect::<Vec<f32>>());
                    }
                    Ok(EmbeddingOutput { dimensions: vectors.first().map(|v| v.len()).unwrap_or(dims), vectors, normalized: true, prompt_tokens: total })
                })();
                let _ = reply.send(r);
            }
        }
    }
    drop(ctx);
    drop(model);
}

fn rand_seed() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1234)
}

#[async_trait]
impl TextGeneration for LlamaModelHandle {
    fn context_length(&self) -> u32 { self.ctx_len }
    fn input_modalities(&self) -> Vec<Modality> { vec![Modality::Text] }
    async fn count_prompt_tokens(&self, messages: &[ChatMessage]) -> RtResult<u32> {
        let messages = messages.to_vec();
        self.call(|reply| Cmd::CountTokens { messages, reply }).await
    }
    async fn generate(&self, req: GenerationRequest, sink: mpsc::Sender<GenerationEvent>, cancel: CancellationToken) -> RtResult<()> {
        self.call(|reply| Cmd::Generate { req, sink, cancel, reply }).await
    }
}

#[async_trait]
impl Embedding for LlamaModelHandle {
    fn dimensions(&self) -> usize { self.dims }
    async fn embed(&self, inputs: Vec<String>) -> RtResult<EmbeddingOutput> {
        self.call(|reply| Cmd::Embed { inputs, reply }).await
    }
}

#[async_trait]
impl LoadedModel for LlamaModelHandle {
    fn model_id(&self) -> &str { &self.id }
    fn report(&self) -> &LoadReport { &self.report }
    fn tasks(&self) -> Vec<ModelTask> { self.tasks.clone() }
    fn as_text_generation(&self) -> Option<&dyn TextGeneration> { self.tasks.contains(&ModelTask::TextGeneration).then_some(self as &dyn TextGeneration) }
    fn as_embedding(&self) -> Option<&dyn Embedding> { self.tasks.contains(&ModelTask::Embedding).then_some(self as &dyn Embedding) }
    async fn unload(&self) -> RtResult<()> {
        let _ = self.tx.send(Cmd::Shutdown);
        let h = self.thread.lock().unwrap().take();
        if let Some(h) = h { let _ = tokio::task::spawn_blocking(move || h.join()).await; }
        Ok(())
    }
}
