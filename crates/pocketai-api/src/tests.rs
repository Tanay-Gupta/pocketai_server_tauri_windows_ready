//! HTTP contract tests. The `Scripted` model is a *protocol test double*: it
//! replays fixed tokens so the wire format can be asserted. It is never
//! registered as a runtime and is not evidence of inference support.

use super::*;
use async_trait::async_trait;
use axum::http::Request;
use http_body_util::BodyExt;
use tower::ServiceExt;

struct Scripted { report: LoadReport, tasks: Vec<ModelTask> }

#[async_trait]
impl TextGeneration for Scripted {
    fn context_length(&self) -> u32 { 4096 }
    fn input_modalities(&self) -> Vec<Modality> { vec![Modality::Text] }
    async fn count_prompt_tokens(&self, _: &[ChatMessage]) -> RtResult<u32> { Ok(3) }
    async fn generate(&self, _req: GenerationRequest, sink: mpsc::Sender<GenerationEvent>, _c: CancellationToken) -> RtResult<()> {
        for t in ["Hel", "lo"] { let _ = sink.send(GenerationEvent::Token { text: t.into() }).await; }
        let _ = sink.send(GenerationEvent::Done { finish_reason: FinishReason::Stop, prompt_tokens: 3, completion_tokens: 2, millis: 1 }).await;
        Ok(())
    }
}
#[async_trait]
impl Embedding for Scripted {
    fn dimensions(&self) -> usize { 2 }
    async fn embed(&self, i: Vec<String>) -> RtResult<EmbeddingOutput> { Ok(EmbeddingOutput { vectors: i.iter().map(|_| vec![0.6, 0.8]).collect(), dimensions: 2, normalized: true, prompt_tokens: 1 }) }
}
#[async_trait]
impl LoadedModel for Scripted {
    fn model_id(&self) -> &str { "test-model" }
    fn report(&self) -> &LoadReport { &self.report }
    fn tasks(&self) -> Vec<ModelTask> { self.tasks.clone() }
    fn as_text_generation(&self) -> Option<&dyn TextGeneration> { self.tasks.contains(&ModelTask::TextGeneration).then_some(self as &dyn TextGeneration) }
    fn as_embedding(&self) -> Option<&dyn Embedding> { self.tasks.contains(&ModelTask::Embedding).then_some(self as &dyn Embedding) }
    async fn unload(&self) -> RtResult<()> { Ok(()) }
}

fn report() -> LoadReport {
    LoadReport { runtime: RuntimeId::LlamaCpp, runtime_version: "t".into(), requested_backend: ExecutionBackend::Cpu, selected_backend: ExecutionBackend::Cpu, device_name: "cpu".into(), fell_back_to_cpu: false, fallback_reason: None, layers_requested: Some(0), layers_offloaded: None, gpu_offload_verified: None, gpu_layers: Some(0), context_length: Some(4096), load_millis: 0, ignored_settings: vec![], notes: vec![] }
}

async fn app(key: Option<&str>, tasks: Vec<ModelTask>) -> Router {
    let host = ModelHost::default();
    host.insert(Box::new(Scripted { report: report(), tasks })).await;
    router(ApiState::new(host, ApiConfig { access_key: key.map(String::from), cors: true }, Arc::new(|| vec![("other".into(), vec![ModelTask::Embedding])])))
}

async fn call(app: Router, method: &str, uri: &str, body: Option<Value>, auth: Option<&str>) -> (StatusCode, HeaderMap, String) {
    let mut b = Request::builder().method(method).uri(uri).header("content-type", "application/json").header("origin", "http://x");
    if let Some(a) = auth { b = b.header("authorization", format!("Bearer {a}")); }
    let r = app.oneshot(b.body(body.map(|v| Body::from(v.to_string())).unwrap_or(Body::empty())).unwrap()).await.unwrap();
    let (p, body) = r.into_parts();
    (p.status, p.headers, String::from_utf8(body.collect().await.unwrap().to_bytes().to_vec()).unwrap())
}

#[tokio::test]
async fn health_is_public_and_models_need_key() {
    let (s, h, b) = call(app(Some("k"), vec![ModelTask::TextGeneration]).await, "GET", "/health", None, None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(b.contains("test-model"));
    assert_eq!(h["access-control-allow-origin"], "http://x");
    let (s, _, b) = call(app(Some("k"), vec![]).await, "GET", "/v1/models", None, None).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(b.contains("invalid_api_key"));
    let (s, _, b) = call(app(Some("k"), vec![ModelTask::TextGeneration]).await, "GET", "/models", None, Some("k")).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["data"][0]["loaded"], true);
    assert_eq!(v["data"][1]["id"], "other");
    let (s, _, _) = call(app(Some("k"), vec![]).await, "GET", "/v1/models/nope", None, Some("k")).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn chat_non_stream_shape() {
    let (s, _, b) = call(app(None, vec![ModelTask::TextGeneration]).await, "POST", "/v1/chat/completions", Some(json!({"messages":[{"role":"user","content":"hi"}]})), None).await;
    assert_eq!(s, StatusCode::OK, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["content"], "Hello");
    assert_eq!(v["usage"]["total_tokens"], 5);
}

#[tokio::test]
async fn chat_stream_shape() {
    let (s, h, b) = call(app(None, vec![ModelTask::TextGeneration]).await, "POST", "/v1/chat/completions", Some(json!({"stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]})), None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(h["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let events: Vec<&str> = b.split("\n\n").filter(|e| !e.is_empty()).collect();
    assert!(events[0].contains("\"role\":\"assistant\""));
    assert!(events.iter().any(|e| e.contains("\"finish_reason\":\"stop\"")));
    assert!(events.iter().any(|e| e.contains("\"total_tokens\":5")));
    assert_eq!(*events.last().unwrap(), "data: [DONE]");
}

#[tokio::test]
async fn validation_and_task_routing() {
    let (s, _, b) = call(app(None, vec![ModelTask::TextGeneration]).await, "POST", "/v1/chat/completions", Some(json!({"messages":[]})), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(b.contains("invalid_messages"));
    let (s, _, b) = call(app(None, vec![ModelTask::TextGeneration]).await, "POST", "/v1/chat/completions", Some(json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://x/y.png"}}]}]})), None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{b}");
    let (s, _, b) = call(app(None, vec![ModelTask::TextGeneration]).await, "POST", "/v1/embeddings", Some(json!({"input":"a"})), None).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "text model must not serve embeddings: {b}");
    let (s, _, b) = call(app(None, vec![ModelTask::Embedding]).await, "POST", "/v1/embeddings", Some(json!({"input":["a","b"]})), None).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["data"][1]["index"], 1);
    let (s, _, _) = call(app(None, vec![ModelTask::Embedding]).await, "POST", "/v1/images/generations", Some(json!({"prompt":"cat"})), None).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    let (s, _, _) = call(app(None, vec![]).await, "OPTIONS", "/v1/chat/completions", None, None).await;
    assert_eq!(s, StatusCode::NO_CONTENT);
}
