use async_trait::async_trait;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::{llama, mistral, qwen2};
use pocketai_core::model::*;
use pocketai_core::runtime::*;
use std::path::{Path, PathBuf};
use std::sync::mpsc as smpsc;
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

enum Net {
    Llama(llama::Llama, llama::Cache, llama::Config, DType, Device),
    Qwen2(qwen2::ModelForCausalLM),
    Mistral(mistral::Model),
}

impl Net {
    fn reset(&mut self) -> candle_core::Result<()> {
        match self {
            Net::Llama(_, cache, cfg, dt, dev) => { *cache = llama::Cache::new(true, *dt, cfg, dev)?; }
            Net::Qwen2(m) => m.clear_kv_cache(),
            Net::Mistral(m) => m.clear_kv_cache(),
        }
        Ok(())
    }
    /// Returns logits for the last position as a 1-D tensor.
    fn forward(&mut self, input: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        let l = match self {
            Net::Llama(m, cache, ..) => m.forward(input, pos, cache)?,
            Net::Qwen2(m) => m.forward(input, pos)?,
            Net::Mistral(m) => m.forward(input, pos)?,
        };
        let l = l.squeeze(0)?;
        let l = if l.rank() == 2 { l.get(l.dim(0)? - 1)? } else { l };
        l.to_dtype(DType::F32)
    }
}

enum Cmd {
    Generate { req: GenerationRequest, sink: mpsc::Sender<GenerationEvent>, cancel: CancellationToken, reply: oneshot::Sender<RtResult<()>> },
    Count { messages: Vec<ChatMessage>, reply: oneshot::Sender<RtResult<u32>> },
    Stop,
}

pub struct CandleLlm {
    id: String,
    tx: smpsc::Sender<Cmd>,
    thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    report: LoadReport,
    ctx: u32,
}

fn f(e: impl std::fmt::Display) -> RuntimeError { RuntimeError::Failure(e.to_string()) }

struct Template { src: String, bos: String, eos: String }

fn render(t: &Option<Template>, msgs: &[ChatMessage]) -> RtResult<String> {
    let role = |r: ChatRole| match r { ChatRole::System => "system", ChatRole::User => "user", ChatRole::Assistant => "assistant", ChatRole::Tool => "tool" };
    match t {
        Some(t) => {
            let mut env = minijinja::Environment::new();
            env.add_function("raise_exception", |m: String| -> Result<String, minijinja::Error> { Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, m)) });
            env.add_template("chat", &t.src).map_err(|e| RuntimeError::InvalidRequest(format!("chat template: {e}")))?;
            let messages: Vec<serde_json::Value> = msgs.iter().map(|m| serde_json::json!({"role": role(m.role), "content": m.plain_text()})).collect();
            env.get_template("chat").unwrap()
                .render(minijinja::context! { messages => messages, add_generation_prompt => true, bos_token => t.bos.clone(), eos_token => t.eos.clone() })
                .map_err(|e| RuntimeError::InvalidRequest(format!("chat template: {e}")))
        }
        None => Err(RuntimeError::InvalidRequest("This model has no chat template (tokenizer_config.json chat_template).".into())),
    }
}

fn token_str(v: Option<&serde_json::Value>) -> String {
    match v { Some(serde_json::Value::String(s)) => s.clone(), Some(serde_json::Value::Object(o)) => o.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string(), _ => String::new() }
}

impl CandleLlm {
    pub async fn spawn(d: ModelDescriptor, cfg: LoadConfig, avail: Vec<ExecutionBackend>) -> RtResult<Self> {
        let (tx, rx) = smpsc::channel();
        let (rtx, rrx) = oneshot::channel::<RtResult<(LoadReport, u32)>>();
        let id = d.id.clone();
        let th = std::thread::Builder::new().name(format!("candle:{id}")).spawn(move || worker(d, cfg, avail, rx, rtx)).map_err(f)?;
        let (report, ctx) = rrx.await.map_err(|_| f("candle worker died during load"))??;
        Ok(Self { id, tx, thread: std::sync::Mutex::new(Some(th)), report, ctx })
    }
}

fn load_net(root: &Path, arch: &str, weights: &[PathBuf], dtype: DType, dev: &Device) -> RtResult<(Net, u32)> {
    let cfg_bytes = std::fs::read(root.join("config.json")).map_err(f)?;
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(weights, dtype, dev).map_err(f)? };
    Ok(match arch {
        "llama" => {
            let c: llama::LlamaConfig = serde_json::from_slice(&cfg_bytes).map_err(f)?;
            let c = c.into_config(false);
            let ctx = c.max_position_embeddings as u32;
            let cache = llama::Cache::new(true, dtype, &c, dev).map_err(f)?;
            (Net::Llama(llama::Llama::load(vb, &c).map_err(f)?, cache, c, dtype, dev.clone()), ctx)
        }
        "qwen2" => {
            let c: qwen2::Config = serde_json::from_slice(&cfg_bytes).map_err(f)?;
            let ctx = c.max_position_embeddings as u32;
            (Net::Qwen2(qwen2::ModelForCausalLM::new(&c, vb).map_err(f)?), ctx)
        }
        "mistral" => {
            let c: mistral::Config = serde_json::from_slice(&cfg_bytes).map_err(f)?;
            let ctx = c.max_position_embeddings as u32;
            (Net::Mistral(mistral::Model::new(&c, vb).map_err(f)?), ctx)
        }
        other => return Err(RuntimeError::Incompatible(format!("Candle adapter does not implement '{other}'"))),
    })
}

#[cfg(feature = "cuda")]
fn cuda_device() -> Result<Device, String> { Device::new_cuda(0).map_err(|e| format!("Candle could not initialise CUDA device 0: {e}")) }
#[cfg(not(feature = "cuda"))]
fn cuda_device() -> Result<Device, String> { Err("this build was compiled without CUDA".into()) }

fn worker(d: ModelDescriptor, cfg: LoadConfig, avail: Vec<ExecutionBackend>, rx: smpsc::Receiver<Cmd>, ready: oneshot::Sender<RtResult<(LoadReport, u32)>>) {
    let t0 = Instant::now();
    let root = PathBuf::from(&d.install_dir);
    let (backend, fell_back) = if avail.contains(&cfg.backend) { (cfg.backend, false) } else { (ExecutionBackend::Cpu, true) };
    let dev = match backend {
        ExecutionBackend::Cuda => match cuda_device() { Ok(d) => d, Err(e) => { let _ = ready.send(Err(RuntimeError::BackendUnavailable { requested: backend, reason: e })); return; } },
        _ => Device::Cpu,
    };
    let dtype = if dev.is_cpu() { DType::F32 } else if d.architecture.torch_dtype.as_deref() == Some("float16") { DType::F16 } else { DType::BF16 };
    let weights: Vec<PathBuf> = d.files.iter().filter(|x| matches!(x.role, FileRole::Weights | FileRole::WeightsShard) && x.path.ends_with(".safetensors")).map(|x| root.join(&x.path)).collect();
    let arch = d.architecture.model_type.clone().unwrap_or_default();
    let (mut net, max_ctx) = match load_net(&root, &arch, &weights, dtype, &dev) { Ok(v) => v, Err(e) => { let _ = ready.send(Err(e)); return; } };
    let tokenizer = match tokenizers::Tokenizer::from_file(root.join("tokenizer.json")) { Ok(t) => t, Err(e) => { let _ = ready.send(Err(RuntimeError::Incompatible(e.to_string()))); return; } };
    let tc: serde_json::Value = std::fs::read(root.join("tokenizer_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let template = tc.get("chat_template").and_then(|v| v.as_str()).map(|s| s.to_string())
        .or_else(|| std::fs::read_to_string(root.join("chat_template.jinja")).ok())
        .map(|src| Template { src, bos: token_str(tc.get("bos_token")), eos: token_str(tc.get("eos_token")) });
    let gen_cfg: serde_json::Value = std::fs::read(root.join("generation_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let mut eos: Vec<u32> = match gen_cfg.get("eos_token_id") { Some(serde_json::Value::Array(a)) => a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect(), Some(v) => v.as_u64().map(|v| vec![v as u32]).unwrap_or_default(), None => vec![] };
    if let Some(t) = template.as_ref().and_then(|t| tokenizer.token_to_id(&t.eos)) { eos.push(t); }
    let ctx_len = cfg.context_length.unwrap_or(4096).min(max_ctx);
    let mut notes = vec![];
    if fell_back { notes.push(format!("{} unavailable; running on CPU because CPU fallback is enabled.", cfg.backend.label())); }
    if let Some(r) = &cfg.auto_reason { notes.insert(0, r.clone()); }
    if backend == ExecutionBackend::Cuda { notes.push(format!("Weights loaded on CUDA device 0 as {dtype:?}. GPU use was not measured; offload could not be verified.")); }
    if template.is_none() { notes.push("No chat template found; chat requests will be rejected.".into()); }
    let report = LoadReport {
        runtime: RuntimeId::Candle, runtime_version: "candle 0.9".into(), requested_backend: cfg.backend, selected_backend: backend,
        device_name: if backend == ExecutionBackend::Cuda { "CUDA device 0".into() } else { "CPU".into() }, fell_back_to_cpu: fell_back,
        fallback_reason: fell_back.then(|| format!("{} is not available in this build or on this machine", cfg.backend.label())),
        // Candle places the whole model on one device: no layer count and no placement measurement.
        layers_requested: None, layers_offloaded: None, gpu_offload_verified: None,
        gpu_layers: None, context_length: Some(ctx_len),
        load_millis: t0.elapsed().as_millis() as u64, ignored_settings: vec!["gpu_layers".into(), "kv_cache_type".into(), "flash_attention".into()], notes,
    };
    if ready.send(Ok((report, ctx_len))).is_err() { return; }

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Cmd::Stop => break,
            Cmd::Count { messages, reply } => {
                let _ = reply.send(render(&template, &messages).and_then(|p| tokenizer.encode(p, false).map(|e| e.len() as u32).map_err(|e| RuntimeError::InvalidRequest(e.to_string()))));
            }
            Cmd::Generate { req, sink, cancel, reply } => {
                let r = (|| -> RtResult<()> {
                    let started = Instant::now();
                    let prompt = render(&template, &req.messages)?;
                    let ids = tokenizer.encode(prompt, false).map_err(|e| RuntimeError::InvalidRequest(e.to_string()))?.get_ids().to_vec();
                    let n_prompt = ids.len() as u32;
                    if n_prompt + 8 >= ctx_len { return Err(RuntimeError::InvalidRequest(format!("Prompt is {n_prompt} tokens; the loaded context is {ctx_len}."))); }
                    let budget = (ctx_len - n_prompt).min(req.max_tokens.unwrap_or(u32::MAX));
                    net.reset().map_err(f)?;
                    let temp = req.temperature.unwrap_or(0.7) as f64;
                    let mut lp = LogitsProcessor::new(req.seed.unwrap_or(299792458), (temp > 0.0).then_some(temp), req.top_p.map(|p| p as f64));
                    let mut input = Tensor::new(ids.as_slice(), &dev).map_err(f)?.unsqueeze(0).map_err(f)?;
                    let mut pos = 0usize;
                    let mut produced = 0u32;
                    let mut all: Vec<u32> = vec![];
                    let mut emitted = 0usize;
                    let mut finish = FinishReason::Length;
                    while produced < budget {
                        if cancel.is_cancelled() { finish = FinishReason::Cancelled; break; }
                        let logits = net.forward(&input, pos).map_err(f)?;
                        pos += input.dim(1).map_err(f)?;
                        let tok = lp.sample(&logits).map_err(f)?;
                        if eos.contains(&tok) { finish = FinishReason::Stop; break; }
                        produced += 1;
                        all.push(tok);
                        let text = tokenizer.decode(&all, true).map_err(f)?;
                        if text.len() > emitted && !text.ends_with('\u{FFFD}') {
                            let piece = text[emitted..].to_string();
                            emitted = text.len();
                            if req.stop.iter().any(|s| !s.is_empty() && text.ends_with(s.as_str())) { finish = FinishReason::Stop; break; }
                            if sink.blocking_send(GenerationEvent::Token { text: piece }).is_err() { finish = FinishReason::Cancelled; break; }
                        }
                        input = Tensor::new(&[tok], &dev).map_err(f)?.unsqueeze(0).map_err(f)?;
                    }
                    let _ = sink.blocking_send(GenerationEvent::Done { finish_reason: finish, prompt_tokens: n_prompt, completion_tokens: produced, millis: started.elapsed().as_millis() as u64 });
                    Ok(())
                })();
                let _ = reply.send(r);
            }
        }
    }
}

impl CandleLlm {
    async fn call<T>(&self, mk: impl FnOnce(oneshot::Sender<RtResult<T>>) -> Cmd) -> RtResult<T> {
        let (t, r) = oneshot::channel();
        self.tx.send(mk(t)).map_err(|_| f("worker stopped"))?;
        r.await.map_err(|_| f("worker stopped"))?
    }
}

#[async_trait]
impl TextGeneration for CandleLlm {
    fn context_length(&self) -> u32 { self.ctx }
    fn input_modalities(&self) -> Vec<Modality> { vec![Modality::Text] }
    async fn count_prompt_tokens(&self, m: &[ChatMessage]) -> RtResult<u32> { let messages = m.to_vec(); self.call(|reply| Cmd::Count { messages, reply }).await }
    async fn generate(&self, req: GenerationRequest, sink: mpsc::Sender<GenerationEvent>, cancel: CancellationToken) -> RtResult<()> {
        self.call(|reply| Cmd::Generate { req, sink, cancel, reply }).await
    }
}

#[async_trait]
impl LoadedModel for CandleLlm {
    fn model_id(&self) -> &str { &self.id }
    fn report(&self) -> &LoadReport { &self.report }
    fn tasks(&self) -> Vec<ModelTask> { vec![ModelTask::TextGeneration] }
    fn as_text_generation(&self) -> Option<&dyn TextGeneration> { Some(self) }
    async fn unload(&self) -> RtResult<()> {
        let _ = self.tx.send(Cmd::Stop);
        let handle = self.thread.lock().unwrap().take();
        if let Some(h) = handle { let _ = tokio::task::spawn_blocking(move || h.join()).await; }
        Ok(())
    }
}
