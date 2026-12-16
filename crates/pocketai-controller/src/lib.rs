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
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::{JoinHandle, JoinSet};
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
pub enum WorkerStatus { Disconnected, Connecting, Connected, ReadinessPending, Ready, Reconnecting, RepairRequired, Stopping, Error }

#[derive(Debug, Clone, Serialize)]
pub struct WorkerState {
    pub status: WorkerStatus,
    pub device_id: Option<String>,
    pub advertised_model: Option<String>,
    pub last_error: Option<String>,
    pub served: u64,
    pub reconnect_attempts: u32,
}

impl Default for WorkerState {
    fn default() -> Self {
        Self { status: WorkerStatus::Disconnected, device_id: None, advertised_model: None, last_error: None, served: 0, reconnect_attempts: 0 }
    }
}

pub fn backoff(attempt: u32, jitter_ms: u64) -> Duration {
    let secs = 30u64.min(2u64.pow(attempt.min(5)));
    Duration::from_secs(secs) + Duration::from_millis(jitter_ms.min(499))
}

pub struct WorkerClient {
    pub state: watch::Receiver<WorkerState>,
    stop: CancellationToken,
    model_changed: mpsc::Sender<WorkerCommand>,
    task: Option<JoinHandle<()>>,
}

enum WorkerCommand { RefreshReadiness, MarkNotReady(oneshot::Sender<()>) }

impl WorkerClient {
    pub fn start(base_url: String, device_token: String, host: ModelHost) -> Self {
        let (tx, rx) = watch::channel(WorkerState { status: WorkerStatus::Connecting, device_id: None, advertised_model: None, last_error: None, served: 0, reconnect_attempts: 0 });
        let stop = CancellationToken::new();
        let (mc_tx, mc_rx) = mpsc::channel(8);
        let task = tokio::spawn(run(base_url, device_token, host, tx, stop.clone(), mc_rx));
        Self { state: rx, stop, model_changed: mc_tx, task: Some(task) }
    }
    pub fn notify_model_changed(&self) { let _ = self.model_changed.try_send(WorkerCommand::RefreshReadiness); }
    pub fn is_finished(&self) -> bool { self.task.as_ref().map_or(true, JoinHandle::is_finished) }
    pub async fn mark_not_ready(&self) -> Result<(), String> {
        let (tx, rx) = oneshot::channel();
        self.model_changed.send(WorkerCommand::MarkNotReady(tx)).await.map_err(|_| "Worker connection is stopping.".to_string())?;
        tokio::time::timeout(Duration::from_secs(3), rx).await
            .map_err(|_| "Timed out while marking the worker not ready.".to_string())?
            .map_err(|_| "Worker connection stopped before readiness changed.".to_string())
    }
    pub fn stop(&self) { self.stop.cancel(); }
    pub async fn shutdown(mut self) {
        self.stop.cancel();
        if let Some(mut task) = self.task.take() {
            if tokio::time::timeout(Duration::from_secs(5), &mut task).await.is_err() {
                task.abort();
                let _ = task.await;
            }
        }
    }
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

async fn run(base: String, token: String, host: ModelHost, state: watch::Sender<WorkerState>, stop: CancellationToken, mut model_changed: mpsc::Receiver<WorkerCommand>) {
    let mut attempt: u32 = 0;
    let set = |f: &dyn Fn(&mut WorkerState)| state.send_modify(|s| f(s));
    loop {
        if stop.is_cancelled() { break; }
        set(&|s| { s.status = if attempt > 0 { WorkerStatus::Reconnecting } else { WorkerStatus::Connecting }; s.reconnect_attempts = attempt; });
        let url = match protocol::ws_url(&base) { Ok(u) => u, Err(e) => { set(&|s| { s.status = WorkerStatus::Error; s.last_error = Some(e.clone()); }); return; } };
        let mut req = match url.as_str().into_client_request() { Ok(r) => r, Err(e) => { let m = e.to_string(); set(&|s| { s.status = WorkerStatus::Error; s.last_error = Some(m.clone()); }); return; } };
        let auth = match tungstenite::http::HeaderValue::from_str(&format!("Bearer {token}")) {
            Ok(v) => v,
            Err(_) => { set(&|s| { s.status = WorkerStatus::Error; s.last_error = Some("Stored device authorization is malformed. Re-provision this device.".into()); }); return; }
        };
        req.headers_mut().insert("Authorization", auth);
        let conn = tokio::select! { _ = stop.cancelled() => break, r = tokio::time::timeout(Duration::from_secs(10), tokio_tungstenite::connect_async(req)) => r };
        let ws = match conn {
            Ok(Ok((ws, _))) => ws,
            Ok(Err(tungstenite::Error::Http(resp))) if matches!(resp.status().as_u16(), 401 | 403) => {
                set(&|s| { s.status = WorkerStatus::RepairRequired; s.last_error = Some("Authentication failed. The saved device authorization was rejected by the server.".into()); });
                return;
            }
            other => {
                let msg = match other {
                    Ok(Err(tungstenite::Error::Http(resp))) => format!("Gateway rejected the connection (HTTP {}).", resp.status()),
                    Ok(Err(e)) => e.to_string().replace(&token, "[redacted]"),
                    Err(_) => "connection timed out".into(),
                    Ok(Ok(_)) => "connection failed".into(),
                };
                attempt += 1;
                set(&|s| { s.status = WorkerStatus::Error; s.last_error = Some(format!("Connection error: {msg}")); });
                let d = backoff(attempt, rand::random::<u64>() % 500);
                tokio::select! { _ = stop.cancelled() => break, _ = tokio::time::sleep(d) => continue }
            }
        };
        let (mut sink, mut stream) = ws.split();
        let (out_tx, mut out_rx) = mpsc::channel::<serde_json::Value>(64);
        let inflight: Arc<Mutex<HashMap<String, CancellationToken>>> = Default::default();
        let mut request_tasks = JoinSet::new();
        let mut ping = tokio::time::interval(PING_INTERVAL);
        ping.tick().await;
        let mut last_pong = tokio::time::Instant::now();
        let mut connected = false;
        let mut connected_device: Option<String> = None;
        // The protocol's ready_ack contains only device_id, so keep ready
        // announcements FIFO and match responses in WebSocket order.
        let mut awaiting_ready_ack: VecDeque<(String, String)> = VecDeque::new();
        let closed_reason: Option<String> = loop {
            tokio::select! {
                _ = stop.cancelled() => {
                    set(&|s| s.status = WorkerStatus::Stopping);
                    if connected { let _ = sink.send(Message::Text(protocol::not_ready().to_string().into())).await; }
                    let _ = sink.close().await;
                    break None;
                }
                _ = ping.tick(), if connected => {
                    if last_pong.elapsed() > PING_INTERVAL * 2 { break Some("Gateway heartbeat timed out.".into()); }
                    if sink.send(Message::Text(protocol::ping().to_string().into())).await.is_err() { break Some("send failed".into()); }
                }
                Some(v) = out_rx.recv() => { if sink.send(Message::Text(v.to_string().into())).await.is_err() { break Some("send failed".into()); } }
                Some(command) = model_changed.recv() => {
                    match command {
                        WorkerCommand::MarkNotReady(done) => {
                            set(&|s| { s.status = if connected { WorkerStatus::Connected } else { WorkerStatus::Connecting }; s.advertised_model = None; });
                            if connected && sink.send(Message::Text(protocol::not_ready().to_string().into())).await.is_err() { break Some("send failed".into()); }
                            let _ = done.send(());
                        }
                        WorkerCommand::RefreshReadiness if connected => {
                            if sink.send(Message::Text(protocol::not_ready().to_string().into())).await.is_err() { break Some("send failed".into()); }
                            set(&|s| { s.status = WorkerStatus::Connected; s.advertised_model = None; });
                            if let Some((id, ctx)) = hostable(&host).await {
                                let msg = protocol::ready(&id, ctx, protocol::derive_max_output_tokens(ctx));
                                if sink.send(Message::Text(msg.to_string().into())).await.is_err() { break Some("send failed".into()); }
                                if let Some(device) = connected_device.clone() { awaiting_ready_ack.push_back((device, id.clone())); }
                                set(&|s| { s.status = WorkerStatus::ReadinessPending; s.advertised_model = Some(id.clone()); });
                            }
                        }
                        WorkerCommand::RefreshReadiness => {}
                    }
                }
                Some(_) = request_tasks.join_next(), if !request_tasks.is_empty() => {}
                frame = stream.next() => {
                    let text = match frame {
                        Some(Ok(Message::Text(t))) => t.to_string(),
                        Some(Ok(Message::Close(_))) | None => break Some("closed by server".into()),
                        Some(Ok(_)) => continue,
                        Some(Err(e)) => break Some(e.to_string()),
                    };
                    match protocol::parse(&text) {
                        Some(Incoming::Connected { device_id, protocol_version }) => {
                            if device_id.trim().is_empty() || protocol_version != Some(1) {
                                break Some("Gateway sent an invalid worker handshake.".into());
                            }
                            connected = true;
                            connected_device = Some(device_id.clone());
                            attempt = 0;
                            set(&|s| { s.status = WorkerStatus::Connected; s.device_id = Some(device_id.clone()); s.last_error = None; s.reconnect_attempts = 0; });
                            if let Some((id, ctx)) = hostable(&host).await {
                                let msg = protocol::ready(&id, ctx, protocol::derive_max_output_tokens(ctx));
                                if sink.send(Message::Text(msg.to_string().into())).await.is_err() { break Some("send failed".into()); }
                                awaiting_ready_ack.push_back((device_id, id.clone()));
                                set(&|s| { s.status = WorkerStatus::ReadinessPending; s.advertised_model = Some(id.clone()); });
                            } else {
                                let _ = sink.send(Message::Text(protocol::not_ready().to_string().into())).await;
                            }
                        }
                        Some(Incoming::ReadyAck { device_id }) => {
                            if let Some((expected_device, model)) = awaiting_ready_ack.pop_front() {
                                if device_id == expected_device {
                                    let wanted = state.borrow().advertised_model.as_deref() == Some(model.as_str());
                                    if wanted {
                                        set(&|s| { s.status = WorkerStatus::Ready; s.advertised_model = Some(model.clone()); s.last_error = None; });
                                    }
                                }
                            }
                        }
                        Some(Incoming::Pong) => { last_pong = tokio::time::Instant::now(); }
                        Some(Incoming::GatewayError { code }) => {
                            if let Some((_, rejected_model)) = awaiting_ready_ack.pop_front() {
                                let current = state.borrow().advertised_model.as_deref() == Some(rejected_model.as_str());
                                if current {
                                    set(&|s| { s.status = WorkerStatus::Error; s.advertised_model = None; s.last_error = Some(format!("Gateway rejected model readiness ({code}). Retry after active requests finish.")); });
                                }
                            }
                        }
                        Some(Incoming::Unknown(_)) | None => {}
                        Some(Incoming::CancelRequest { request_id }) => { if let Some(c) = inflight.lock().unwrap().get(&request_id) { c.cancel(); } }
                        Some(Incoming::InferenceRequest { request_id, model, messages, max_tokens, temperature, top_p, invalid_fields }) => {
                            if request_id.trim().is_empty() || request_id.len() > 200 { continue; }
                            if invalid_fields || model.trim().is_empty() || messages.is_empty()
                                || messages.iter().any(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant") || m.content.trim().is_empty())
                                || max_tokens == Some(0)
                                || temperature.map_or(false, |t| !t.is_finite() || !(0.0..=2.0).contains(&t))
                                || top_p.map_or(false, |p| !p.is_finite() || p <= 0.0 || p > 1.0) {
                                let _ = out_tx.send(protocol::result_error(&request_id, "INVALID_REQUEST")).await;
                                continue;
                            }
                            if inflight.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains_key(&request_id) {
                                let _ = out_tx.send(protocol::result_error(&request_id, "DUPLICATE_REQUEST_ID")).await;
                                continue;
                            }
                            let (host, out, inflight, state2) = (host.clone(), out_tx.clone(), inflight.clone(), state.clone());
                            let cancel = CancellationToken::new();
                            inflight.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(request_id.clone(), cancel.clone());
                            request_tasks.spawn(async move {
                                let res = serve_request(&host, &model, messages, max_tokens, temperature, top_p, cancel).await;
                                inflight.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&request_id);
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
        for (_, c) in inflight.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain() { c.cancel(); }
        while request_tasks.join_next().await.is_some() {}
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
    let active = host.active_id().await.ok_or_else(|| "MODEL_NOT_READY".to_string())?;
    if active != model { return Err("MODEL_MISMATCH".into()); }
    let hosted = host.resolve(Some(model), ModelTask::TextGeneration).await.map_err(|_| "MODEL_NOT_READY".to_string())?;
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
        Some(GenerationEvent::Done { finish_reason: FinishReason::Cancelled, .. }) => Err("CANCELLED".into()),
        Some(GenerationEvent::Done { finish_reason, prompt_tokens, completion_tokens, .. }) => Ok((out, match finish_reason { FinishReason::Length => "length", FinishReason::Stop => "stop", FinishReason::Cancelled => "cancelled" }, prompt_tokens, completion_tokens)),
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
