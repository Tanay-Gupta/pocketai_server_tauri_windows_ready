//! Pocket AI Server controller integration.
//!
//! * `protocol` — wire format (unchanged from Flutter).
//! * `WorkerClient` — WebSocket worker: `Authorization: Bearer <device_token>`,
//!   ping every 25 s, reconnect with `min(30, 2^min(n,5))` s + ≤500 ms jitter,
//!   401/403 → `RepairRequired` (stop, no retry loop), cancellation, results.
//!
//! There is no in-app enrollment/pairing flow; the app exposes a single
//! [`SERVER_ADDRESS`]. A device token that already exists in the OS credential
//! store is used as-is; no admin secret is ever embedded in the app.

pub mod protocol;

use futures::{SinkExt, StreamExt};
use pocketai_core::budget::{calculate, Budget, TaskKind};
use pocketai_core::host::ModelHost;
use pocketai_core::model::ModelTask;
use pocketai_core::runtime::{ChatMessage, ChatRole, FinishReason, GenerationEvent, GenerationRequest};
use protocol::Incoming;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::tungstenite::{self, client::IntoClientRequest, Message};
use tokio_util::sync::CancellationToken;

/// The one server address (Base URL) the app uses for everything that talks to
/// the Pocket AI Server service. Shown in the UI exactly as written.
pub const SERVER_ADDRESS: &str = "https://api.pocketaiserver.app/v1";

/// Origin of [`SERVER_ADDRESS`] (no `/v1`), derived from it so the REST base
/// URL and the WebSocket worker (`wss://<origin>/ws/worker`) can never diverge.
pub fn server_origin() -> &'static str { SERVER_ADDRESS.trim_end_matches('/').trim_end_matches("/v1") }
pub const PING_INTERVAL: Duration = Duration::from_secs(25);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerStatus { Disconnected, Connecting, Connected, Ready, Reconnecting, RepairRequired, Error }

#[derive(Debug, Clone, Serialize)]
pub struct WorkerState {
    pub status: WorkerStatus,
    pub device_id: Option<String>,
    pub advertised_model: Option<String>,
    pub last_error: Option<String>,
    pub served: u64,
    pub reconnect_attempts: u32,
}

pub fn backoff(attempt: u32, jitter_ms: u64) -> Duration {
    let secs = 30u64.min(2u64.pow(attempt.min(5)));
    Duration::from_secs(secs) + Duration::from_millis(jitter_ms.min(499))
}

pub struct WorkerClient {
    pub state: watch::Receiver<WorkerState>,
    stop: CancellationToken,
    /// Notify the worker that the active model changed (re-send ready/not_ready).
    model_changed: mpsc::Sender<()>,
}

impl WorkerClient {
    pub fn start(base_url: String, device_token: String, host: ModelHost) -> Self {
        let (tx, rx) = watch::channel(WorkerState { status: WorkerStatus::Connecting, device_id: None, advertised_model: None, last_error: None, served: 0, reconnect_attempts: 0 });
        let stop = CancellationToken::new();
        let (mc_tx, mc_rx) = mpsc::channel(8);
        tokio::spawn(run(base_url, device_token, host, tx, stop.clone(), mc_rx));
        Self { state: rx, stop, model_changed: mc_tx }
    }
    pub fn notify_model_changed(&self) { let _ = self.model_changed.try_send(()); }
    pub fn stop(&self) { self.stop.cancel(); }
}

impl Drop for WorkerClient { fn drop(&mut self) { self.stop.cancel(); } }

/// The model the controller may route to: must be loaded and support text
/// generation (the relay protocol is chat-only). Other tasks are never
/// advertised.
async fn hostable(host: &ModelHost) -> Option<(String, u32)> {
    let m = host.resolve(None, ModelTask::TextGeneration).await.ok()?;
    let ctx = m.model.as_text_generation()?.context_length();
    Some((m.model.model_id().to_string(), ctx))
}

async fn run(base: String, token: String, host: ModelHost, state: watch::Sender<WorkerState>, stop: CancellationToken, mut model_changed: mpsc::Receiver<()>) {
    let mut attempt: u32 = 0;
    let set = |f: &dyn Fn(&mut WorkerState)| state.send_modify(|s| f(s));
    loop {
        if stop.is_cancelled() { break; }
        set(&|s| { s.status = if attempt > 0 { WorkerStatus::Reconnecting } else { WorkerStatus::Connecting }; s.reconnect_attempts = attempt; });
        let url = match protocol::ws_url(&base) { Ok(u) => u, Err(e) => { set(&|s| { s.status = WorkerStatus::Error; s.last_error = Some(e.clone()); }); return; } };
        let mut req = match url.as_str().into_client_request() { Ok(r) => r, Err(e) => { let m = e.to_string(); set(&|s| { s.status = WorkerStatus::Error; s.last_error = Some(m.clone()); }); return; } };
        req.headers_mut().insert("Authorization", format!("Bearer {token}").parse().unwrap());
        let conn = tokio::select! { _ = stop.cancelled() => break, r = tokio::time::timeout(Duration::from_secs(10), tokio_tungstenite::connect_async(req)) => r };
        let ws = match conn {
            Ok(Ok((ws, _))) => ws,
            Ok(Err(tungstenite::Error::Http(resp))) if matches!(resp.status().as_u16(), 401 | 403) => {
                set(&|s| { s.status = WorkerStatus::RepairRequired; s.last_error = Some("Authentication failed. The saved device authorization was rejected by the server.".into()); });
                return;
            }
            other => {
                let msg = match other { Ok(Err(e)) => e.to_string(), Err(_) => "connection timed out".into(), _ => unreachable!() };
                attempt += 1;
                set(&|s| { s.status = WorkerStatus::Error; s.last_error = Some(format!("Connection error: {msg}")); });
                let d = backoff(attempt, rand::random::<u64>() % 500);
                tokio::select! { _ = stop.cancelled() => break, _ = tokio::time::sleep(d) => continue }
            }
        };
        let (mut sink, mut stream) = ws.split();
        let (out_tx, mut out_rx) = mpsc::channel::<serde_json::Value>(64);
        let inflight: Arc<Mutex<HashMap<String, CancellationToken>>> = Default::default();
        let mut ping = tokio::time::interval(PING_INTERVAL);
        ping.tick().await;
        let mut connected = false;
        let closed_reason: Option<String> = loop {
            tokio::select! {
                _ = stop.cancelled() => { let _ = sink.send(Message::Text(protocol::not_ready().to_string().into())).await; let _ = sink.close().await; break None; }
                _ = ping.tick(), if connected => { if sink.send(Message::Text(protocol::ping().to_string().into())).await.is_err() { break Some("send failed".into()); } }
                Some(v) = out_rx.recv() => { if sink.send(Message::Text(v.to_string().into())).await.is_err() { break Some("send failed".into()); } }
                Some(()) = model_changed.recv(), if connected => {
                    let msg = match hostable(&host).await {
                        Some((id, ctx)) => { let id2 = id.clone(); set(&|s| { s.status = WorkerStatus::Ready; s.advertised_model = Some(id2.clone()); }); protocol::ready(&id, ctx, protocol::derive_max_output_tokens(ctx)) }
                        None => { set(&|s| { s.status = WorkerStatus::Connected; s.advertised_model = None; }); protocol::not_ready() }
                    };
                    if sink.send(Message::Text(msg.to_string().into())).await.is_err() { break Some("send failed".into()); }
                }
                frame = stream.next() => {
                    let text = match frame {
                        Some(Ok(Message::Text(t))) => t.to_string(),
                        Some(Ok(Message::Close(_))) | None => break Some("closed by server".into()),
                        Some(Ok(_)) => continue,
                        Some(Err(e)) => break Some(e.to_string()),
                    };
                    match protocol::parse(&text) {
                        Some(Incoming::Connected { device_id, .. }) => {
                            connected = true;
                            attempt = 0;
                            set(&|s| { s.status = WorkerStatus::Connected; s.device_id = Some(device_id.clone()); s.last_error = None; s.reconnect_attempts = 0; });
                            let msg = match hostable(&host).await { Some((id, ctx)) => { let id2 = id.clone(); set(&|s| { s.status = WorkerStatus::Ready; s.advertised_model = Some(id2.clone()); }); protocol::ready(&id, ctx, protocol::derive_max_output_tokens(ctx)) }, None => protocol::not_ready() };
                            let _ = out_tx.send(msg).await;
                        }
                        Some(Incoming::ReadyAck { .. }) | Some(Incoming::Pong) | Some(Incoming::Unknown(_)) | None => {}
                        Some(Incoming::CancelRequest { request_id }) => { if let Some(c) = inflight.lock().unwrap().get(&request_id) { c.cancel(); } }
                        Some(Incoming::InferenceRequest { request_id, model, messages, max_tokens, temperature, top_p }) => {
                            let (host, out, inflight, state2) = (host.clone(), out_tx.clone(), inflight.clone(), state.clone());
                            let cancel = CancellationToken::new();
                            inflight.lock().unwrap().insert(request_id.clone(), cancel.clone());
                            tokio::spawn(async move {
                                let res = serve_request(&host, &model, messages, max_tokens, temperature, top_p, cancel).await;
                                inflight.lock().unwrap().remove(&request_id);
                                let msg = match res {
                                    Ok((output, fr, p, c)) => { state2.send_modify(|s| s.served += 1); protocol::result_completed(&request_id, &output, fr, p, c) }
                                    Err(e) => protocol::result_error(&request_id, &e),
                                };
                                let _ = out.send(msg).await;
                            });
                        }
                    }
                }
            }
        };
        for (_, c) in inflight.lock().unwrap().drain() { c.cancel(); }
        match closed_reason {
            None => break,
            Some(r) => {
                attempt += 1;
                set(&|s| { s.status = WorkerStatus::Disconnected; s.last_error = Some(r.clone()); s.advertised_model = None; });
                let d = backoff(attempt, rand::random::<u64>() % 500);
                tokio::select! { _ = stop.cancelled() => break, _ = tokio::time::sleep(d) => {} }
            }
        }
    }
    state.send_modify(|s| { s.status = WorkerStatus::Disconnected; s.advertised_model = None; });
}

async fn serve_request(host: &ModelHost, model: &str, messages: Vec<protocol::WireMessage>, max_tokens: Option<u32>, temperature: Option<f64>, top_p: Option<f64>, cancel: CancellationToken) -> Result<(String, &'static str, u32, u32), String> {
    let hosted = host.resolve(Some(model).filter(|m| !m.is_empty()), ModelTask::TextGeneration).await.or(host.resolve(None, ModelTask::TextGeneration).await)?;
    let tg = hosted.model.as_text_generation().ok_or("model cannot generate text")?;
    let msgs: Vec<ChatMessage> = messages.into_iter().map(|m| ChatMessage::text(match m.role.as_str() { "system" => ChatRole::System, "assistant" => ChatRole::Assistant, _ => ChatRole::User }, m.content)).collect();
    let prompt = tg.count_prompt_tokens(&msgs).await.map_err(|e| e.to_string())?;
    let max = match calculate(tg.context_length(), prompt, max_tokens, TaskKind::Hosted) { Budget::Valid { max_output_tokens, .. } => max_output_tokens, Budget::Invalid { message, .. } => return Err(message) };
    let _permit = hosted.gate.acquire().await;
    let (tx, mut rx) = mpsc::channel(64);
    let req = GenerationRequest { messages: msgs, max_tokens: Some(max), temperature: temperature.map(|t| t as f32), top_p: top_p.map(|t| t as f32), top_k: None, seed: None, stop: vec![], json_schema: None };
    let collect = async { let mut s = String::new(); let mut done = None; while let Some(e) = rx.recv().await { match e { GenerationEvent::Token { text } => s.push_str(&text), d => done = Some(d) } } (s, done) };
    let (r, (out, done)) = tokio::join!(tg.generate(req, tx, cancel), collect);
    r.map_err(|e| e.to_string())?;
    match done {
        Some(GenerationEvent::Done { finish_reason, prompt_tokens, completion_tokens, .. }) => Ok((out, match finish_reason { FinishReason::Length => "length", FinishReason::Cancelled => "cancelled", FinishReason::Stop => "stop" }, prompt_tokens, completion_tokens)),
        _ => Err("generation ended without completion".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn server_address_is_single_source_of_truth() {
        assert_eq!(SERVER_ADDRESS, "https://api.pocketaiserver.app/v1");
        assert_eq!(server_origin(), "https://api.pocketaiserver.app");
        assert_eq!(protocol::ws_url(server_origin()).unwrap(), "wss://api.pocketaiserver.app/ws/worker");
        assert!(SERVER_ADDRESS.starts_with("https://"), "TLS only");
    }

    #[test]
    fn backoff_matches_flutter() {
        assert_eq!(backoff(1, 0), Duration::from_secs(2));
        assert_eq!(backoff(4, 0), Duration::from_secs(16));
        assert_eq!(backoff(5, 0), Duration::from_secs(30));
        assert_eq!(backoff(9, 900), Duration::from_millis(30_499));
    }
}
