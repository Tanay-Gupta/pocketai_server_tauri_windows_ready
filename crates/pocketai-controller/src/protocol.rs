//! Worker WebSocket protocol — byte-compatible with `worker_protocol.dart`.
//!
//! Incoming: connected, ready_ack, inference_request, cancel_request, pong.
//! Outgoing: ready, not_ready, ping, inference_result.
//! Unknown incoming types are preserved, never rejected.

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct WireMessage {
    pub role: String,
    #[serde(default)]
    pub content: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Incoming {
    Connected { device_id: String, protocol_version: Option<i64> },
    ReadyAck { device_id: String },
    InferenceRequest { request_id: String, model: String, messages: Vec<WireMessage>, max_tokens: Option<u32>, temperature: Option<f64>, top_p: Option<f64>, invalid_fields: bool },
    CancelRequest { request_id: String },
    Pong,
    GatewayError { code: String },
    Unknown(Value),
}

pub fn parse(raw: &str) -> Option<Incoming> {
    let v: Value = serde_json::from_str(raw).ok()?;
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    Some(match v.get("type").and_then(|t| t.as_str()) {
        Some("connected") => Incoming::Connected { device_id: s("device_id"), protocol_version: v.get("protocol_version").and_then(|x| x.as_i64()) },
        Some("ready_ack") => Incoming::ReadyAck { device_id: s("device_id") },
        Some("inference_request") => {
            let number = |key: &str| v.get(key).filter(|x| !x.is_null());
            let max = number("max_tokens").and_then(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()));
            let temperature = number("temperature").and_then(|x| x.as_f64());
            let top_p = number("top_p").and_then(|x| x.as_f64());
            let invalid_fields = (number("max_tokens").is_some() && max.is_none())
                || (number("temperature").is_some() && temperature.is_none())
                || (number("top_p").is_some() && top_p.is_none());
            Incoming::InferenceRequest {
                request_id: s("request_id"),
                model: s("model"),
                messages: v.get("messages").and_then(|m| m.as_array()).map(|a| a.iter().map(|m| WireMessage {
                    role: m.get("role").and_then(|r| r.as_str()).unwrap_or("").to_string(),
                    content: m.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string(),
                }).collect()).unwrap_or_default(),
                max_tokens: max,
                temperature,
                top_p,
                invalid_fields,
            }
        }
        Some("cancel_request") => Incoming::CancelRequest { request_id: s("request_id") },
        Some("pong") => Incoming::Pong,
        Some("error") => Incoming::GatewayError { code: s("code") },
        _ => Incoming::Unknown(v),
    })
}

pub fn ready(model: &str, context_window: u32, max_output_tokens: u32) -> Value {
    serde_json::json!({"type": "ready", "model": model, "capabilities": {"context_window": context_window, "max_output_tokens": max_output_tokens, "supports_auto_max_tokens": true}})
}
pub fn not_ready() -> Value { serde_json::json!({"type": "not_ready"}) }
pub fn ping() -> Value { serde_json::json!({"type": "ping"}) }

pub fn result_completed(request_id: &str, output: &str, finish_reason: &str, prompt_tokens: u32, completion_tokens: u32) -> Value {
    serde_json::json!({"type": "inference_result", "request_id": request_id, "status": "completed", "output": output, "finish_reason": finish_reason, "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}})
}
pub fn result_error(request_id: &str, error: &str) -> Value {
    serde_json::json!({"type": "inference_result", "request_id": request_id, "status": "error", "error": error})
}

pub use pocketai_core::budget::derive_max_output_tokens;

pub fn ws_url(base: &str) -> Result<String, String> {
    let b = base.trim().trim_end_matches('/');
    if let Some(r) = b.strip_prefix("https://") { Ok(format!("wss://{r}/ws/worker")) }
    else if let Some(r) = b.strip_prefix("http://") { Ok(format!("ws://{r}/ws/worker")) }
    else { Err("Base URL must start with http:// or https://".into()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_incoming() {
        assert_eq!(parse(r#"{"type":"connected","device_id":"d1","protocol_version":2}"#), Some(Incoming::Connected { device_id: "d1".into(), protocol_version: Some(2) }));
        assert_eq!(parse(r#"{"type":"ready_ack","device_id":"d1"}"#), Some(Incoming::ReadyAck { device_id: "d1".into() }));
        let r = parse(r#"{"type":"inference_request","request_id":"r","model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}],"max_tokens":5,"temperature":0.2}"#).unwrap();
        match r { Incoming::InferenceRequest { request_id, messages, max_tokens, temperature, top_p, invalid_fields, .. } => { assert_eq!(request_id, "r"); assert_eq!(messages.len(), 2); assert_eq!(max_tokens, Some(5)); assert_eq!(temperature, Some(0.2)); assert_eq!(top_p, None); assert!(!invalid_fields); } _ => panic!() }
        assert_eq!(parse(r#"{"type":"cancel_request","request_id":"r"}"#), Some(Incoming::CancelRequest { request_id: "r".into() }));
        assert_eq!(parse(r#"{"type":"pong"}"#), Some(Incoming::Pong));
        assert_eq!(parse(r#"{"type":"error","code":"WORKER_BUSY"}"#), Some(Incoming::GatewayError { code: "WORKER_BUSY".into() }));
        assert!(matches!(parse(r#"{"type":"future"}"#), Some(Incoming::Unknown(_))));
        assert_eq!(parse("not json"), None);
    }

    #[test]
    fn outgoing_shapes_match_dart() {
        assert_eq!(ready("m", 8192, 4096).to_string(), r#"{"capabilities":{"context_window":8192,"max_output_tokens":4096,"supports_auto_max_tokens":true},"model":"m","type":"ready"}"#);
        assert_eq!(not_ready()["type"], "not_ready");
        assert_eq!(ping()["type"], "ping");
        let c = result_completed("r", "hi", "stop", 3, 1);
        assert_eq!(c["usage"]["completion_tokens"], 1);
        let e = result_error("r", "boom");
        assert_eq!(e["status"], "error");
        assert!(e.get("output").is_none());
    }

    #[test]
    fn ws_urls() {
        assert_eq!(ws_url("https://api.pocketaiserver.app/").unwrap(), "wss://api.pocketaiserver.app/ws/worker");
        assert!(ws_url("ftp://x").is_err());
    }
}
