//! Local HTTP API (port of `local_openai_http_server.dart`, extended).
//!
//! Preserved, wire-compatible:
//!   GET  /health, /                      (no auth)
//!   GET  /v1/models, /v1/models/{id}
//!   POST /v1/chat/completions            (JSON + SSE, stream_options.include_usage)
//!   POST /v1/embeddings
//! `/v1` is optional, as before. Auth: `Authorization: Bearer <key>` or
//! `x-api-key`, constant-time compared. CORS reflects the Origin when enabled.
//!
//! Added (each returns a clear error unless a loaded model implements it):
//!   POST /v1/rerank                      PocketAI shape (Cohere/Jina-style)
//!   POST /v1/audio/transcriptions        OpenAI multipart shape (json|text)
//!   POST /v1/audio/speech                OpenAI shape, returns audio/wav
//!   POST /v1/images/generations          OpenAI shape, b64_json only
//! Image parts in chat messages (`image_url` with a `data:` URL) are accepted
//! only when the resolved model's input modalities include images; remote
//! image URLs are never fetched.

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path, State};
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use futures::StreamExt;
use pocketai_core::host::ModelHost;
use pocketai_core::model::*;
use pocketai_core::runtime::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::{broadcast, mpsc};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

pub type InstalledLister = Arc<dyn Fn() -> Vec<(String, Vec<ModelTask>)> + Send + Sync>;

#[derive(Clone)]
pub struct ApiConfig {
    pub access_key: Option<String>,
    pub cors: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RequestLog {
    pub at: String,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub model: Option<String>,
    pub millis: u64,
    pub completion_tokens: Option<u32>,
    pub remote: Option<String>,
}

#[derive(Clone)]
pub struct ApiState {
    pub host: ModelHost,
    pub config: Arc<std::sync::RwLock<ApiConfig>>,
    pub installed: InstalledLister,
    pub log: broadcast::Sender<RequestLog>,
    seq: Arc<AtomicU64>,
}

/// A bound local API listener. Shutdown waits for Axum's graceful shutdown so
/// callers can safely rebind the same address immediately afterwards.
pub struct ApiServerHandle {
    pub addr: std::net::SocketAddr,
    shutdown: CancellationToken,
    task: JoinHandle<std::io::Result<()>>,
}

impl ApiServerHandle {
    pub async fn shutdown(self) -> Result<(), String> {
        self.shutdown.cancel();
        self.task.await.map_err(|e| format!("Local API task failed: {e}"))?
            .map_err(|e| format!("Local API shutdown failed: {e}"))
    }
}

impl ApiState {
    pub fn new(host: ModelHost, config: ApiConfig, installed: InstalledLister) -> Self {
        Self { host, config: Arc::new(std::sync::RwLock::new(config)), installed, log: broadcast::channel(256).0, seq: Arc::new(AtomicU64::new(0)) }
    }
}

// ------------------------------------------------------------------ errors

pub struct ApiError { status: StatusCode, code: &'static str, message: String, kind: &'static str }

impl ApiError {
    fn bad(code: &'static str, m: impl Into<String>) -> Self { Self { status: StatusCode::BAD_REQUEST, code, message: m.into(), kind: "invalid_request_error" } }
    fn not_found(m: impl Into<String>) -> Self { Self { status: StatusCode::NOT_FOUND, code: "model_not_found", message: m.into(), kind: "invalid_request_error" } }
    fn unavailable(m: impl Into<String>) -> Self { Self { status: StatusCode::SERVICE_UNAVAILABLE, code: "model_not_loaded", message: m.into(), kind: "invalid_request_error" } }
}

impl From<RuntimeError> for ApiError {
    fn from(e: RuntimeError) -> Self {
        match e {
            RuntimeError::InvalidRequest(m) => ApiError::bad("invalid_request", m),
            RuntimeError::Cancelled => ApiError { status: StatusCode::from_u16(499).unwrap(), code: "cancelled", message: "cancelled".into(), kind: "server_error" },
            RuntimeError::OutOfMemory(m) => ApiError { status: StatusCode::INSUFFICIENT_STORAGE, code: "out_of_memory", message: m, kind: "server_error" },
            other => ApiError { status: StatusCode::INTERNAL_SERVER_ERROR, code: "internal_error", message: other.to_string(), kind: "server_error" },
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(json!({"error": {"message": self.message, "type": self.kind, "code": self.code, "param": null}}))).into_response()
    }
}

// ------------------------------------------------------------------ router

pub fn router(state: ApiState) -> Router {
    let api = Router::new()
        .route("/models", get(list_models))
        .route("/models/{id}", get(get_model))
        .route("/chat/completions", post(chat))
        .route("/embeddings", post(embeddings))
        .route("/rerank", post(rerank))
        .route("/audio/transcriptions", post(transcribe))
        .route("/audio/speech", post(speech))
        .route("/images/generations", post(images));
    Router::new()
        .route("/", get(health))
        .route("/health", get(health))
        .nest("/v1", api.clone())
        .merge(api)
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().min(b.len()) { diff |= (a[i] ^ b[i]) as usize; }
    diff == 0
}

async fn guard(State(s): State<ApiState>, req: Request<Body>, next: Next) -> Response {
    let started = std::time::Instant::now();
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let origin = req.headers().get("origin").cloned();
    let cfg = s.config.read().unwrap().clone();
    let mut resp = if req.method() == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else if path == "/" || path == "/health" || authorized(&cfg, req.headers()) {
        next.run(req).await
    } else {
        ApiError { status: StatusCode::UNAUTHORIZED, code: "invalid_api_key", message: "Missing or invalid PocketAI access key. Send it as \"Authorization: Bearer <key>\".".into(), kind: "invalid_request_error" }.into_response()
    };
    if cfg.cors {
        let h = resp.headers_mut();
        h.insert("access-control-allow-origin", origin.unwrap_or(HeaderValue::from_static("*")));
        h.insert("vary", HeaderValue::from_static("Origin"));
        h.insert("access-control-allow-methods", HeaderValue::from_static("GET, POST, OPTIONS"));
        h.insert("access-control-allow-headers", HeaderValue::from_static("Authorization, Content-Type, OpenAI-Organization, OpenAI-Beta, X-Requested-With, x-api-key"));
        h.insert("access-control-max-age", HeaderValue::from_static("600"));
    }
    if path != "/health" {
        let _ = s.log.send(RequestLog { at: chrono::Utc::now().to_rfc3339(), method: method.to_string(), path, status: resp.status().as_u16(), model: None, millis: started.elapsed().as_millis() as u64, completion_tokens: None, remote: None });
    }
    resp
}

fn authorized(cfg: &ApiConfig, h: &HeaderMap) -> bool {
    let Some(key) = cfg.access_key.as_ref().filter(|k| !k.is_empty()) else { return true };
    let auth = h.get("authorization").and_then(|v| v.to_str().ok()).unwrap_or("");
    let tok = if auth.len() > 7 && auth[..7].eq_ignore_ascii_case("bearer ") { auth[7..].trim() } else { h.get("x-api-key").and_then(|v| v.to_str().ok()).unwrap_or("").trim() };
    constant_time_eq(tok.as_bytes(), key.as_bytes())
}

async fn health(State(s): State<ApiState>) -> Json<Value> {
    let models: Vec<String> = s.host.infos().await.into_iter().map(|i| i.id).collect();
    Json(json!({"status": "ok", "service": "PocketAI Server for Windows", "models": models}))
}

fn task_names(t: &[ModelTask]) -> Vec<Value> { t.iter().map(|x| serde_json::to_value(x).unwrap()).collect() }

async fn model_entries(s: &ApiState) -> Vec<Value> {
    let created = chrono::Utc::now().timestamp();
    let loaded = s.host.infos().await;
    let mut out: Vec<Value> = loaded.iter().map(|i| json!({"id": i.id, "object": "model", "created": created, "owned_by": "pocketai", "loaded": true, "context_length": i.context_length, "pocketai": {"tasks": task_names(&i.tasks), "runtime": i.runtime, "backend": i.report.selected_backend}})).collect();
    for (id, tasks) in (s.installed)() {
        if !loaded.iter().any(|l| l.id == id) {
            out.push(json!({"id": id, "object": "model", "created": created, "owned_by": "pocketai", "loaded": false, "pocketai": {"tasks": task_names(&tasks)}}));
        }
    }
    out
}

async fn list_models(State(s): State<ApiState>) -> Json<Value> { Json(json!({"object": "list", "data": model_entries(&s).await})) }

async fn get_model(State(s): State<ApiState>, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    model_entries(&s).await.into_iter().find(|m| m["id"] == id).map(Json).ok_or_else(|| ApiError::not_found(format!("The model '{id}' does not exist.")))
}

// ------------------------------------------------------------------ chat

fn role(v: &Value) -> ChatRole {
    match v.as_str() { Some("system") | Some("developer") => ChatRole::System, Some("assistant") => ChatRole::Assistant, Some("tool") => ChatRole::Tool, _ => ChatRole::User }
}

fn parse_content(v: &Value) -> Result<Vec<ContentPart>, ApiError> {
    match v {
        Value::String(s) => Ok(vec![ContentPart::Text { text: s.clone() }]),
        Value::Array(parts) => {
            let mut out = vec![];
            for p in parts {
                match p.get("type").and_then(|t| t.as_str()) {
                    Some("text") => out.push(ContentPart::Text { text: p["text"].as_str().unwrap_or("").to_string() }),
                    Some("image_url") => {
                        let url = p["image_url"]["url"].as_str().or(p["image_url"].as_str()).unwrap_or("");
                        let data = url.strip_prefix("data:").and_then(|r| r.split_once(";base64,")).map(|(_, d)| d)
                            .ok_or_else(|| ApiError::bad("unsupported_image_url", "Only data: URLs are accepted for images; remote URLs are not fetched."))?;
                        let bytes = base64::engine::general_purpose::STANDARD.decode(data).map_err(|_| ApiError::bad("invalid_image", "Image data is not valid base64."))?;
                        out.push(ContentPart::Image { bytes });
                    }
                    Some("input_audio") => {
                        let d = p["input_audio"]["data"].as_str().unwrap_or("");
                        let bytes = base64::engine::general_purpose::STANDARD.decode(d).map_err(|_| ApiError::bad("invalid_audio", "Audio data is not valid base64."))?;
                        out.push(ContentPart::Audio { bytes, format: p["input_audio"]["format"].as_str().unwrap_or("wav").into() });
                    }
                    _ => if let Some(s) = p.as_str() { out.push(ContentPart::Text { text: s.into() }) },
                }
            }
            Ok(out)
        }
        Value::Null => Ok(vec![]),
        _ => Err(ApiError::bad("invalid_messages", "Unsupported message content.")),
    }
}

pub fn parse_chat(body: &Value) -> Result<(Option<String>, GenerationRequest, bool, bool), ApiError> {
    let msgs = body["messages"].as_array().filter(|a| !a.is_empty()).ok_or_else(|| ApiError::bad("invalid_messages", "\"messages\" must be a non-empty array."))?;
    let messages: Vec<ChatMessage> = msgs.iter().map(|m| Ok(ChatMessage { role: role(&m["role"]), content: parse_content(&m["content"])? })).collect::<Result<_, ApiError>>()?;
    if messages.iter().all(|m| m.plain_text().trim().is_empty() && !m.has_images()) {
        return Err(ApiError::bad("invalid_messages", "All messages are empty."));
    }
    let n = |k: &str| body.get(k).and_then(|v| v.as_f64());
    let stop = match &body["stop"] { Value::String(s) => vec![s.clone()], Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(String::from)).collect(), _ => vec![] };
    let json_schema = match body["response_format"]["type"].as_str() {
        Some("json_schema") => Some(body["response_format"]["json_schema"]["schema"].clone()),
        Some("json_object") => Some(json!({"type": "object"})),
        _ => None,
    };
    let req = GenerationRequest {
        messages,
        max_tokens: n("max_completion_tokens").or(n("max_tokens")).map(|v| v as u32),
        temperature: n("temperature").map(|v| v as f32),
        top_p: n("top_p").map(|v| v as f32),
        top_k: n("top_k").map(|v| v as u32),
        seed: body.get("seed").and_then(|v| v.as_u64()),
        stop,
        json_schema,
    };
    Ok((body["model"].as_str().map(String::from), req, body["stream"] == true, body["stream_options"]["include_usage"] == true))
}

async fn chat(State(s): State<ApiState>, Json(body): Json<Value>) -> Result<Response, ApiError> {
    let (model, req, stream, include_usage) = parse_chat(&body)?;
    let hosted = s.host.resolve(model.as_deref(), ModelTask::TextGeneration).await.map_err(ApiError::unavailable)?;
    let tg = hosted.model.as_text_generation().ok_or_else(|| ApiError::unavailable("Model cannot generate text."))?;
    if req.messages.iter().any(|m| m.has_images()) && !tg.input_modalities().contains(&Modality::Image) {
        return Err(ApiError::bad("unsupported_input", format!("Model '{}' does not accept image input.", hosted.model.model_id())));
    }
    let id = format!("chatcmpl-{}-{}", chrono::Utc::now().timestamp_micros(), s.seq.fetch_add(1, Ordering::Relaxed));
    let created = chrono::Utc::now().timestamp();
    let model_id = hosted.model.model_id().to_string();
    let (tx, mut rx) = mpsc::channel::<GenerationEvent>(64);
    let cancel = CancellationToken::new();
    let h2 = hosted.clone();
    let c2 = cancel.clone();
    let worker = tokio::spawn(async move {
        let _permit = h2.gate.acquire().await;
        h2.requests.fetch_add(1, Ordering::Relaxed);
        let tg = h2.model.as_text_generation().unwrap();
        tg.generate(req, tx, c2).await
    });

    if !stream {
        let mut text = String::new();
        let mut done = None;
        while let Some(ev) = rx.recv().await {
            match ev { GenerationEvent::Token { text: t } => text.push_str(&t), d @ GenerationEvent::Done { .. } => done = Some(d) }
        }
        worker.await.map_err(|e| ApiError::from(RuntimeError::Failure(e.to_string())))??;
        let (fr, p, c) = match done { Some(GenerationEvent::Done { finish_reason, prompt_tokens, completion_tokens, .. }) => (finish_reason, prompt_tokens, completion_tokens), _ => (FinishReason::Stop, 0, 0) };
        hosted.tokens_out.fetch_add(c as u64, Ordering::Relaxed);
        return Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model_id, "system_fingerprint": "pocketai-windows",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "logprobs": null, "finish_reason": finish(fr)}],
            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
        })).into_response());
    }

    let guard = cancel.clone().drop_guard();
    let hosted2 = hosted.clone();
    let sse = async_stream::stream! {
        let _guard = guard; // client disconnect drops the stream → cancels generation
        let chunk = |delta: Value, fr: Option<&str>| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_id, "system_fingerprint": "pocketai-windows", "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": fr}]});
        yield Ok::<_, std::convert::Infallible>(format!("data: {}\n\n", chunk(json!({"role": "assistant", "content": ""}), None)));
        let mut usage = None;
        let mut fr = FinishReason::Stop;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text } => yield Ok(format!("data: {}\n\n", chunk(json!({"content": text}), None))),
                GenerationEvent::Done { finish_reason, prompt_tokens, completion_tokens, .. } => { fr = finish_reason; usage = Some((prompt_tokens, completion_tokens)); }
            }
        }
        match worker.await {
            Ok(Err(e)) => { yield Ok(format!("data: {}\n\n", json!({"error": {"message": e.to_string(), "type": "server_error"}}))); }
            _ => {}
        }
        yield Ok(format!("data: {}\n\n", chunk(json!({}), Some(finish(fr)))));
        if let Some((p, c)) = usage {
            hosted2.tokens_out.fetch_add(c as u64, Ordering::Relaxed);
            if include_usage {
                yield Ok(format!("data: {}\n\n", json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [], "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}})));
            }
        }
        yield Ok("data: [DONE]\n\n".to_string());
    };
    Ok(Response::builder()
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(sse.map(|r| r.map(axum::body::Bytes::from))))
        .unwrap())
}

fn finish(f: FinishReason) -> &'static str { match f { FinishReason::Stop => "stop", FinishReason::Length => "length", FinishReason::Cancelled => "stop" } }

// ------------------------------------------------------------------ embeddings / rerank

async fn embeddings(State(s): State<ApiState>, Json(body): Json<Value>) -> Result<Json<Value>, ApiError> {
    let inputs: Vec<String> = match &body["input"] {
        Value::String(x) => vec![x.clone()],
        Value::Array(a) if a.iter().all(|x| x.is_string()) && !a.is_empty() => a.iter().map(|x| x.as_str().unwrap().to_string()).collect(),
        _ => return Err(ApiError::bad("invalid_input", "\"input\" must be a string or a non-empty array of strings.")),
    };
    let hosted = s.host.resolve(body["model"].as_str(), ModelTask::Embedding).await.map_err(ApiError::unavailable)?;
    let _p = hosted.gate.acquire().await;
    let out = hosted.model.as_embedding().ok_or_else(|| ApiError::unavailable("Model cannot embed."))?.embed(inputs).await?;
    let b64 = body["encoding_format"] == "base64";
    let data: Vec<Value> = out.vectors.iter().enumerate().map(|(i, v)| {
        let emb = if b64 { json!(base64::engine::general_purpose::STANDARD.encode(v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())) } else { json!(v) };
        json!({"object": "embedding", "index": i, "embedding": emb})
    }).collect();
    Ok(Json(json!({"object": "list", "data": data, "model": hosted.model.model_id(), "usage": {"prompt_tokens": out.prompt_tokens, "total_tokens": out.prompt_tokens}})))
}

async fn rerank(State(s): State<ApiState>, Json(body): Json<Value>) -> Result<Json<Value>, ApiError> {
    let query = body["query"].as_str().filter(|q| !q.is_empty()).ok_or_else(|| ApiError::bad("invalid_query", "\"query\" is required."))?.to_string();
    let docs: Vec<String> = body["documents"].as_array().filter(|a| !a.is_empty()).ok_or_else(|| ApiError::bad("invalid_documents", "\"documents\" must be a non-empty array."))?
        .iter().map(|d| d.as_str().map(String::from).or_else(|| d["text"].as_str().map(String::from)).unwrap_or_default()).collect();
    let hosted = s.host.resolve(body["model"].as_str(), ModelTask::Reranking).await.map_err(ApiError::unavailable)?;
    let _p = hosted.gate.acquire().await;
    let mut scores = hosted.model.as_reranker().ok_or_else(|| ApiError::unavailable("Model cannot rerank."))?.rerank(query, docs.clone()).await?;
    if let Some(n) = body["top_n"].as_u64() { scores.truncate(n as usize); }
    let ret_docs = body["return_documents"] == true;
    let results: Vec<Value> = scores.iter().map(|r| {
        let mut v = json!({"index": r.index, "relevance_score": r.score});
        if ret_docs { v["document"] = json!({"text": docs[r.index]}); }
        v
    }).collect();
    Ok(Json(json!({"object": "list", "model": hosted.model.model_id(), "results": results})))
}

// ------------------------------------------------------------------ audio / images

async fn transcribe(State(s): State<ApiState>, mut mp: Multipart) -> Result<Response, ApiError> {
    let (mut file, mut fname, mut model, mut lang, mut fmt) = (None, String::new(), None, None, "json".to_string());
    while let Some(field) = mp.next_field().await.map_err(|e| ApiError::bad("invalid_multipart", e.to_string()))? {
        match field.name().unwrap_or("") {
            "file" => { fname = field.file_name().unwrap_or("audio.wav").to_string(); file = Some(field.bytes().await.map_err(|e| ApiError::bad("invalid_file", e.to_string()))?.to_vec()); }
            "model" => model = Some(field.text().await.unwrap_or_default()),
            "language" => lang = Some(field.text().await.unwrap_or_default()),
            "response_format" => fmt = field.text().await.unwrap_or_default(),
            _ => {}
        }
    }
    let audio = file.ok_or_else(|| ApiError::bad("missing_file", "Multipart field \"file\" is required."))?;
    let hosted = s.host.resolve(model.as_deref(), ModelTask::SpeechToText).await.map_err(ApiError::unavailable)?;
    let _p = hosted.gate.acquire().await;
    let t = hosted.model.as_speech_to_text().ok_or_else(|| ApiError::unavailable("Model cannot transcribe."))?
        .transcribe(TranscriptionRequest { audio, format: fname.rsplit('.').next().unwrap_or("wav").to_string(), language: lang.filter(|l| !l.is_empty()) }, CancellationToken::new()).await?;
    Ok(match fmt.as_str() {
        "text" => t.text.into_response(),
        "json" | "" => Json(json!({"text": t.text})).into_response(),
        "verbose_json" => Json(json!({"text": t.text, "language": t.language, "duration": t.duration_seconds})).into_response(),
        other => return Err(ApiError::bad("unsupported_format", format!("response_format '{other}' is not supported; use json, text or verbose_json."))),
    })
}

async fn speech(State(s): State<ApiState>, Json(body): Json<Value>) -> Result<Response, ApiError> {
    let input = body["input"].as_str().filter(|x| !x.is_empty()).ok_or_else(|| ApiError::bad("invalid_input", "\"input\" is required."))?.to_string();
    if let Some(f) = body["response_format"].as_str() { if f != "wav" { return Err(ApiError::bad("unsupported_format", "Only response_format \"wav\" is supported.")); } }
    let hosted = s.host.resolve(body["model"].as_str(), ModelTask::TextToSpeech).await.map_err(ApiError::unavailable)?;
    let _p = hosted.gate.acquire().await;
    let a = hosted.model.as_text_to_speech().ok_or_else(|| ApiError::unavailable("Model cannot synthesize speech."))?
        .synthesize(SpeechRequest { input, voice: body["voice"].as_str().map(String::from) }, CancellationToken::new()).await?;
    Ok(([("content-type", "audio/wav")], a.wav_bytes).into_response())
}

async fn images(State(s): State<ApiState>, Json(body): Json<Value>) -> Result<Json<Value>, ApiError> {
    let prompt = body["prompt"].as_str().filter(|x| !x.is_empty()).ok_or_else(|| ApiError::bad("invalid_prompt", "\"prompt\" is required."))?.to_string();
    if body["response_format"].as_str().map_or(false, |f| f != "b64_json") { return Err(ApiError::bad("unsupported_format", "Only response_format \"b64_json\" is supported (images are never hosted).")); }
    let (w, h) = match body["size"].as_str().unwrap_or("1024x1024").split_once('x') {
        Some((a, b)) => (a.parse::<u32>().map_err(|_| ApiError::bad("invalid_size", "size must be WIDTHxHEIGHT"))?, b.parse::<u32>().map_err(|_| ApiError::bad("invalid_size", "size must be WIDTHxHEIGHT"))?),
        None => return Err(ApiError::bad("invalid_size", "size must be WIDTHxHEIGHT")),
    };
    if w % 8 != 0 || h % 8 != 0 || !(256..=2048).contains(&w) || !(256..=2048).contains(&h) { return Err(ApiError::bad("invalid_size", "Width and height must be multiples of 8 between 256 and 2048.")); }
    let hosted = s.host.resolve(body["model"].as_str(), ModelTask::ImageGeneration).await.map_err(ApiError::unavailable)?;
    let _p = hosted.gate.acquire().await;
    let (ptx, mut prx) = mpsc::channel(16);
    tokio::spawn(async move { while prx.recv().await.is_some() {} });
    let imgs = hosted.model.as_image_generation().ok_or_else(|| ApiError::unavailable("Model cannot generate images."))?.generate_images(ImageGenerationRequest {
        prompt, negative_prompt: body["negative_prompt"].as_str().map(String::from), width: w, height: h,
        steps: body["steps"].as_u64().unwrap_or(30).clamp(1, 150) as u32, guidance_scale: body["guidance_scale"].as_f64().unwrap_or(5.0) as f32,
        seed: body["seed"].as_u64(), scheduler: body["scheduler"].as_str().map(String::from), count: body["n"].as_u64().unwrap_or(1).clamp(1, 4) as u32,
    }, ptx, CancellationToken::new()).await?;
    Ok(Json(json!({"created": chrono::Utc::now().timestamp(), "data": imgs.iter().map(|i| json!({"b64_json": base64::engine::general_purpose::STANDARD.encode(&i.png_bytes), "pocketai_seed": i.seed})).collect::<Vec<_>>()})))
}

/// Serve until `shutdown` is cancelled. Binds 127.0.0.1 or 0.0.0.0 (LAN).
pub async fn serve(state: ApiState, lan: bool, port: u16) -> std::io::Result<ApiServerHandle> {
    let addr: std::net::SocketAddr = if lan { ([0, 0, 0, 0], port).into() } else { ([127, 0, 0, 1], port).into() };
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let local = listener.local_addr()?;
    let app = router(state).into_make_service_with_connect_info::<std::net::SocketAddr>();
    let shutdown = CancellationToken::new();
    let signal = shutdown.clone();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).with_graceful_shutdown(async move { signal.cancelled().await }).await
    });
    Ok(ApiServerHandle { addr: local, shutdown, task })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod server_lifecycle_tests {
    use super::*;

    fn state() -> ApiState {
        ApiState::new(ModelHost::default(), ApiConfig { access_key: None, cors: true }, Arc::new(|| vec![]))
    }

    #[tokio::test]
    async fn graceful_shutdown_releases_the_port_before_returning() {
        let first = serve(state(), false, 0).await.unwrap();
        let port = first.addr.port();
        first.shutdown().await.unwrap();

        let second = serve(state(), false, port).await.unwrap();
        second.shutdown().await.unwrap();
    }
}
