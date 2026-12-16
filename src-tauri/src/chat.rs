//! Conversation persistence on the Flutter-compatible tables (so migrated
//! history shows up unchanged) + streaming chat over a Tauri channel.

use crate::state::AppState;
use pocketai_core::budget::{calculate, Budget, TaskKind};
use pocketai_core::model::ModelTask;
use pocketai_core::runtime::*;
use pocketai_core::db::Db;
use pocketai_core::db::sql::params;
use serde::{Deserialize, Serialize};
use tauri::ipc::Channel;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Conversation { pub id: String, pub title: String, pub updated_at: i64, pub model: Option<String>, pub message_count: i64 }

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Message { pub id: String, pub role: String, pub content: String, pub status: String, pub created_at: i64, pub model: Option<String>, pub token_count: Option<i64>, pub images: Vec<String> }

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum ChatEvent {
    Started { message_id: String, model: String },
    Token { text: String },
    Done { finish_reason: String, prompt_tokens: u32, completion_tokens: u32, millis: u64, tokens_per_second: f64 },
    Error { message: String },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SendInput { pub conversation_id: String, pub text: String, #[serde(default)] pub images_b64: Vec<String>, pub model_id: Option<String>, pub temperature: Option<f32>, pub max_tokens: Option<u32>, pub system_prompt: Option<String> }

fn now_ms() -> i64 { chrono::Utc::now().timestamp_millis() }

pub fn list(db: &Db) -> anyhow::Result<Vec<Conversation>> {
    let mut st = db.conn.prepare("SELECT c.id, c.title, c.last_message_at, c.selected_model_artifact_id, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id=c.id) FROM conversations c WHERE c.is_temporary=0 ORDER BY c.last_message_at DESC LIMIT 500")?;
    let v = st.query_map([], |r| Ok(Conversation { id: r.get(0)?, title: r.get(1)?, updated_at: r.get(2)?, model: r.get(3)?, message_count: r.get(4)? }))?.filter_map(|r| r.ok()).collect();
    Ok(v)
}

pub fn messages(db: &Db, conv: &str) -> anyhow::Result<Vec<Message>> {
    let mut st = db.conn.prepare("SELECT id, role, content, status, created_at, originating_model_id, token_count, metadata_json FROM messages WHERE conversation_id=?1 ORDER BY sequence_no")?;
    let v = st.query_map([conv], |r| {
        let meta: Option<String> = r.get(7)?;
        let images = meta.and_then(|m| serde_json::from_str::<serde_json::Value>(&m).ok()).and_then(|m| m["images"].as_array().cloned()).map(|a| a.into_iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
        Ok(Message { id: r.get(0)?, role: r.get(1)?, content: r.get(2)?, status: r.get(3)?, created_at: r.get(4)?, model: r.get(5)?, token_count: r.get(6)?, images })
    })?.filter_map(|r| r.ok()).collect();
    Ok(v)
}

pub fn create(db: &Db, title: &str) -> anyhow::Result<String> {
    let id = uuid::Uuid::new_v4().to_string();
    let t = now_ms();
    db.conn.execute("INSERT INTO conversations(id,title,created_at,updated_at,last_message_at) VALUES(?1,?2,?3,?3,?3)", params![id, title, t])?;
    Ok(id)
}
pub fn rename(db: &Db, id: &str, title: &str) -> anyhow::Result<()> {
    db.conn.execute("UPDATE conversations SET title=?2, title_user_edited=1, updated_at=?3 WHERE id=?1", params![id, title, now_ms()])?;
    Ok(())
}
pub fn delete(db: &Db, id: &str) -> anyhow::Result<()> { db.conn.execute("DELETE FROM conversations WHERE id=?1", [id])?; Ok(()) }

fn insert_message(db: &Db, conv: &str, role: &str, content: &str, status: &str, model: Option<&str>, meta: Option<String>) -> anyhow::Result<String> {
    let id = uuid::Uuid::new_v4().to_string();
    let t = now_ms();
    let seq: i64 = db.conn.query_row("SELECT COALESCE(MAX(sequence_no)+1,0) FROM messages WHERE conversation_id=?1", [conv], |r| r.get(0))?;
    db.conn.execute("INSERT INTO messages(id,conversation_id,sequence_no,role,content,status,created_at,updated_at,originating_model_id,metadata_json) VALUES(?1,?2,?3,?4,?5,?6,?7,?7,?8,?9)",
        params![id, conv, seq, role, content, status, t, model, meta])?;
    db.conn.execute("UPDATE conversations SET last_message_at=?2, updated_at=?2, selected_model_artifact_id=COALESCE(?3, selected_model_artifact_id) WHERE id=?1", params![conv, t, model])?;
    Ok(id)
}

fn finish_message(db: &Db, id: &str, content: &str, status: &str, tokens: Option<u32>, err: Option<&str>) {
    let _ = db.conn.execute("UPDATE messages SET content=?2, status=?3, token_count=?4, error_text=?5, updated_at=?6 WHERE id=?1", params![id, content, status, tokens, err, now_ms()]);
}

pub async fn send(state: &AppState, input: SendInput, ch: Channel<ChatEvent>) -> Result<(), String> {
    let hosted = state.host.resolve(input.model_id.as_deref(), ModelTask::TextGeneration).await?;
    let tg = hosted.model.as_text_generation().ok_or("Model cannot chat.")?;
    let images: Vec<Vec<u8>> = input.images_b64.iter().map(|b| base64_decode(b)).collect::<Result<_, _>>()?;
    if !images.is_empty() && !tg.input_modalities().contains(&pocketai_core::model::Modality::Image) {
        return Err(format!("{} does not accept images.", hosted.model.model_id()));
    }
    let model_id = hosted.model.model_id().to_string();
    // Persist user turn, build history.
    let (history, assistant_id) = {
        let db = state.db.lock().unwrap();
        let meta = (!input.images_b64.is_empty()).then(|| serde_json::json!({"images": input.images_b64}).to_string());
        insert_message(&db, &input.conversation_id, "user", &input.text, "completed", None, meta).map_err(|e| e.to_string())?;
        let first: i64 = db.conn.query_row("SELECT COUNT(*) FROM messages WHERE conversation_id=?1", [&input.conversation_id], |r| r.get(0)).unwrap_or(0);
        if first == 1 {
            let title: String = input.text.chars().take(48).collect();
            let _ = db.conn.execute("UPDATE conversations SET title=?2 WHERE id=?1 AND title_user_edited=0", params![input.conversation_id, title]);
        }
        let msgs = messages(&db, &input.conversation_id).map_err(|e| e.to_string())?;
        let aid = insert_message(&db, &input.conversation_id, "assistant", "", "streaming", Some(&model_id), None).map_err(|e| e.to_string())?;
        (msgs, aid)
    };
    let mut chat: Vec<ChatMessage> = vec![];
    if let Some(sp) = input.system_prompt.as_ref().filter(|s| !s.trim().is_empty()) { chat.push(ChatMessage::text(ChatRole::System, sp.clone())); }
    for m in history.iter().filter(|m| m.status == "completed") {
        let role = match m.role.as_str() { "assistant" => ChatRole::Assistant, "system" => ChatRole::System, _ => ChatRole::User };
        let mut parts = vec![ContentPart::Text { text: m.content.clone() }];
        if m.id == history.last().map(|x| x.id.clone()).unwrap_or_default() { for b in &images { parts.push(ContentPart::Image { bytes: b.clone() }); } }
        chat.push(ChatMessage { role, content: parts });
    }
    // Context budget: drop oldest turns (keep system + latest) until it fits.
    let ctx = tg.context_length();
    loop {
        let p = tg.count_prompt_tokens(&chat).await.map_err(|e| e.to_string())?;
        match calculate(ctx, p, input.max_tokens, TaskKind::Chat) {
            Budget::Valid { .. } => break,
            Budget::Invalid { message, .. } => {
                let first_non_system = chat.iter().position(|m| m.role != ChatRole::System);
                match first_non_system { Some(i) if chat.len() - i > 1 => { chat.remove(i); } _ => { finish_message(&state.db.lock().unwrap(), &assistant_id, "", "failed", None, Some(&message)); return Err(message); } }
            }
        }
    }
    let _ = ch.send(ChatEvent::Started { message_id: assistant_id.clone(), model: model_id.clone() });
    let cancel = CancellationToken::new();
    state.chat_cancels.lock().unwrap().insert(input.conversation_id.clone(), cancel.clone());
    let (tx, mut rx) = mpsc::channel(64);
    let req = GenerationRequest { messages: chat, max_tokens: input.max_tokens, temperature: input.temperature, top_p: None, top_k: None, seed: None, stop: vec![], json_schema: None };
    let permit = hosted.gate.acquire().await;
    let ch2 = ch.clone();
    let pump = async move {
        let mut text = String::new();
        let mut done = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerationEvent::Token { text: t } => { text.push_str(&t); let _ = ch2.send(ChatEvent::Token { text: t }); }
                d => done = Some(d),
            }
        }
        (text, done)
    };
    let (res, (text, done)) = tokio::join!(tg.generate(req, tx, cancel), pump);
    drop(permit);
    state.chat_cancels.lock().unwrap().remove(&input.conversation_id);
    let db = state.db.lock().unwrap();
    match (res, done) {
        (Ok(()), Some(GenerationEvent::Done { finish_reason, prompt_tokens, completion_tokens, millis })) => {
            let status = if finish_reason == FinishReason::Cancelled { "cancelled" } else { "completed" };
            finish_message(&db, &assistant_id, &text, status, Some(completion_tokens), None);
            hosted.tokens_out.fetch_add(completion_tokens as u64, std::sync::atomic::Ordering::Relaxed);
            let fr = match finish_reason { FinishReason::Stop => "stop", FinishReason::Length => "length", FinishReason::Cancelled => "cancelled" };
            let _ = ch.send(ChatEvent::Done { finish_reason: fr.into(), prompt_tokens, completion_tokens, millis, tokens_per_second: if millis > 0 { completion_tokens as f64 * 1000.0 / millis as f64 } else { 0.0 } });
            Ok(())
        }
        (Err(e), _) => { finish_message(&db, &assistant_id, &text, "failed", None, Some(&e.to_string())); let _ = ch.send(ChatEvent::Error { message: e.to_string() }); Err(e.to_string()) }
        (Ok(()), _) => { finish_message(&db, &assistant_id, &text, "failed", None, Some("no completion event")); Err("generation ended unexpectedly".into()) }
    }
}

fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    let data = s.split_once(";base64,").map(|(_, d)| d).unwrap_or(s);
    base64::engine::general_purpose::STANDARD.decode(data).map_err(|_| "invalid image data".to_string())
}
