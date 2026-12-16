//! Tauri command surface. Every command returns `Result<T, String>` with a
//! user-presentable message.

use crate::chat::{self, ChatEvent, SendInput};
use crate::platform::{self, secrets};
use crate::state::*;
use pocketai_core::analysis::{InstallVariant, RepoAnalysis};
use pocketai_core::hf::{self, HubClient};
use pocketai_core::install::{InstallPlan, JobSnapshot};
use pocketai_core::model::*;
use pocketai_core::planner::{self, PlanRequest, ResourcePlan};
use pocketai_core::router::RoutingDecision;
use pocketai_core::runtime::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use tauri::ipc::Channel;
use tauri::State;
use tokio_util::sync::CancellationToken;

type R<T> = Result<T, String>;
fn e<E: std::fmt::Display>(x: E) -> String { x.to_string() }

/// Persist frontend bootstrap, render, asset, and IPC diagnostics in the app log.
#[tauri::command]
pub fn frontend_diagnostic(level: String, message: String) {
    let message: String = message.chars().take(4_000).collect();
    match level.as_str() {
        "error" => tracing::error!(target: "frontend", "{message}"),
        "warn" => tracing::warn!(target: "frontend", "{message}"),
        "debug" => tracing::debug!(target: "frontend", "{message}"),
        _ => tracing::info!(target: "frontend", "{message}"),
    }
}

// ------------------------------------------------------------------ app / hardware / runtimes

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AppInfo { version: String, data_dir: String, models_dir: String, server_address: String, build_features: Vec<&'static str>, startup_notices: Vec<String> }

#[tauri::command]
pub fn app_info(s: State<'_, AppState>) -> AppInfo {
    let mut f = vec![];
    if cfg!(feature = "llamacpp") { f.push("llama.cpp (Vulkan)"); } else if cfg!(feature = "llamacpp-cpu") { f.push("llama.cpp (CPU)"); }
    if cfg!(feature = "llamacpp-cuda") { f.push("llama.cpp CUDA"); }
    if cfg!(feature = "onnx") { f.push("ONNX Runtime + DirectML"); } else if cfg!(feature = "onnx-cpu") { f.push("ONNX Runtime (CPU)"); }
    if cfg!(feature = "onnx-cuda") { f.push("ONNX Runtime CUDA"); }
    if cfg!(feature = "candle") { f.push("Candle"); }
    if cfg!(feature = "candle-cuda") { f.push("Candle CUDA"); }
    if cfg!(feature = "internal-testing") { f.push("INTERNAL TEST ONLY — ADMIN SECRET EMBEDDED"); }
    AppInfo { version: env!("CARGO_PKG_VERSION").into(), data_dir: s.data_dir.display().to_string(), models_dir: s.store.root.display().to_string(), server_address: pocketai_controller::SERVER_ADDRESS.into(), build_features: f, startup_notices: s.startup_notices.clone() }
}

#[tauri::command]
pub fn hardware_profile(s: State<'_, AppState>, refresh: Option<bool>) -> pocketai_core::hardware::HardwareProfile {
    if refresh.unwrap_or(false) { *s.hardware.lock().unwrap() = crate::hardware::probe(&s.store.root); }
    s.hardware.lock().unwrap().clone()
}

#[tauri::command]
pub async fn runtimes(s: State<'_, AppState>) -> R<Vec<RuntimeCapabilities>> {
    if s.python_paths.installed() { let _ = s.python.hello().await; }
    Ok(s.registry.capabilities())
}

// ------------------------------------------------------------------ models

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelView { descriptor: ModelDescriptor, routing: RoutingDecision, plan: Option<ResourcePlan>, loaded: bool }

fn plan_for(s: &AppState, d: &ModelDescriptor, runtime: Option<RuntimeId>) -> Option<ResourcePlan> {
    let hw = s.hardware.lock().unwrap().clone();
    let eng = s.engine();
    // Plan against the backend this runtime will actually be given.
    let backend = s.registry.get(runtime?).map(|a| eng.effective_backend(&a.capabilities()).0).unwrap_or(eng.backend);
    let weights: u64 = d.files.iter().filter(|f| matches!(f.role, FileRole::Weights | FileRole::WeightsShard | FileRole::Projector)).filter_map(|f| f.size).sum();
    Some(match (runtime?, &d.format) {
        (RuntimeId::LlamaCpp, ModelFormat::Gguf) => planner::plan_llama(&d.architecture, weights, &hw, &PlanRequest { backend, context_length: eng.context_length, kv_cache: eng.kv_cache_type, flash_attention: eng.flash_attention, gpu_layers: eng.gpu_layer_overrides.get(&d.id).copied() }),
        _ => planner::plan_generic(&d.format, &d.tasks, &d.architecture, weights, &hw, backend, d.tasks.contains(&ModelTask::TextGeneration).then_some(eng.context_length)),
    })
}

fn view(s: &AppState, d: ModelDescriptor, loaded: &[String]) -> ModelView {
    let hw = s.hardware.lock().unwrap().clone();
    let routing = s.registry.route(&d, &hw);
    let rt = s.engine().runtime_overrides.get(&d.id).copied().or(routing.recommended);
    let plan = plan_for(s, &d, rt);
    let loaded = loaded.contains(&d.id);
    ModelView { descriptor: d, routing, plan, loaded }
}

#[tauri::command]
pub async fn models_list(s: State<'_, AppState>) -> R<Vec<ModelView>> {
    let loaded: Vec<String> = s.host.infos().await.into_iter().map(|i| i.id).collect();
    let ds = s.db.lock().unwrap().models().map_err(e)?;
    Ok(ds.into_iter().map(|d| view(&s, d, &loaded)).collect())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModelView {
    catalog: pocketai_core::catalog::CatalogModel,
    routing: RoutingDecision,
    plan: Option<ResourcePlan>,
    loaded: bool,
    installed: bool,
}

fn installed_catalog_ids(db: &std::sync::Mutex<pocketai_core::db::Db>, catalog: &pocketai_core::catalog::DefaultCatalog) -> R<HashSet<String>> {
    let db = db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut installed = HashSet::new();
    for item in &catalog.models {
        if db.model(&item.id).map_err(e)?.is_some() { installed.insert(item.id.clone()); }
    }
    Ok(installed)
}

#[tauri::command]
pub async fn catalog_models(s: State<'_, AppState>) -> R<Vec<CatalogModelView>> {
    tracing::info!("catalogue: loading bundled model catalogue");
    let catalog = pocketai_core::catalog::DefaultCatalog::parse(pocketai_core::BUNDLED_CATALOG).map_err(e)?;
    let artifact_count = catalog.models.iter().map(|model| model.artifacts.len()).sum::<usize>();
    tracing::info!(models = catalog.models.len(), artifacts = artifact_count, "catalogue: bundled JSON parsed");
    let loaded: Vec<String> = s.host.infos().await.into_iter().map(|i| i.id).collect();

    // Keep the database mutex out of `view()`: its resource planner reads the
    // same settings database through `s.engine()`. Holding this guard while
    // calling `view()` re-entered the non-reentrant std::sync::Mutex and left
    // the Tauri invoke pending forever in packaged builds.
    let installed_ids = installed_catalog_ids(s.db.as_ref(), &catalog)?;

    let mut out = Vec::with_capacity(catalog.models.len());
    for item in &catalog.models {
        let descriptor = catalog.model_descriptor(&item.id).map_err(e)?;
        let model_view = view(&s, descriptor, &loaded);
        out.push(CatalogModelView { catalog: item.clone(), routing: model_view.routing, plan: model_view.plan, loaded: model_view.loaded, installed: installed_ids.contains(&item.id) });
    }
    tracing::info!(models = out.len(), artifacts = artifact_count, "catalogue: model catalogue returned to frontend");
    Ok(out)
}

#[cfg(test)]
mod catalog_command_tests {
    use super::*;

    #[test]
    fn catalogue_database_scan_releases_mutex_before_resource_planning() {
        let db = std::sync::Mutex::new(pocketai_core::db::Db::open_in_memory().unwrap());
        let catalog = pocketai_core::catalog::DefaultCatalog::parse(pocketai_core::BUNDLED_CATALOG).unwrap();
        assert_eq!(catalog.models.len(), 19);
        assert_eq!(catalog.models.iter().map(|model| model.artifacts.len()).sum::<usize>(), 70);
        let installed = installed_catalog_ids(&db, &catalog).unwrap();
        assert!(installed.is_empty());
        assert!(db.try_lock().is_ok(), "catalogue query must release DB lock before view() reads engine settings");
    }
}

#[tauri::command]
pub async fn catalog_download(s: State<'_, AppState>, model_id: String, artifact_id: String) -> R<String> {
    let catalog = pocketai_core::catalog::DefaultCatalog::parse(pocketai_core::BUNDLED_CATALOG).map_err(e)?;
    let descriptor = catalog.model_descriptor(&model_id).map_err(e)?;
    let loaded: Vec<String> = s.host.infos().await.into_iter().map(|i| i.id).collect();
    let route = view(&s, descriptor, &loaded).routing;
    if route.recommended.is_none() { return Err(route.explanation); }
    let plan = catalog.install_plan(&model_id, &artifact_id).map_err(e)?;
    s.installs.enqueue(plan, fs4_free(&s.store.root))
}

#[tauri::command]
pub async fn model_delete(s: State<'_, AppState>, id: String) -> R<()> {
    s.host.remove(&id).await;
    s.installs.delete_model(&id).map_err(e)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadArgs { id: String, runtime: Option<RuntimeId>, make_active: Option<bool> }

#[tauri::command]
pub async fn model_load(s: State<'_, AppState>, args: LoadArgs) -> R<LoadReport> {
    let _g = s.load_lock.lock().await;
    let d = s.db.lock().unwrap().model(&args.id).map_err(e)?.ok_or("Model not found.")?;
    let hw = s.hardware.lock().unwrap().clone();
    let routing = s.registry.route(&d, &hw);
    let rid = args.runtime.or_else(|| s.engine().runtime_overrides.get(&d.id).copied()).or(routing.recommended)
        .ok_or_else(|| routing.explanation.clone())?;
    let cand = routing.candidates.iter().find(|c| c.runtime == rid).ok_or("Unknown runtime.")?;
    if !matches!(cand.status, CompatibilityStatus::Ready | CompatibilityStatus::Experimental) {
        return Err(format!("{} cannot load this model: {}", rid.label(), cand.reasons.join(" ")));
    }
    if let Some(p) = plan_for(&s, &d, Some(rid)) {
        if !p.fit.can_run() { return Err(format!("Not enough memory: needs ~{:.1} GB RAM / {:.1} GB VRAM. Lower the context length or choose a smaller quantization.", p.ram_bytes as f64 / 1e9, p.vram_bytes as f64 / 1e9)); }
    }
    if let Some(w) = s.worker.lock().await.as_ref() { w.mark_not_ready().await?; }
    let adapter = s.registry.get(rid).ok_or("Runtime not registered.")?;
    let caps = adapter.capabilities();
    let mut cfg = s.engine().load_config(&d.id, &caps);
    if let Err(why) = pocketai_core::backend::check_explicit(&caps, cfg.backend) {
        // An explicit choice is never silently replaced. Only the user's own
        // "Allow CPU fallback" setting lets the adapter run on the CPU, and the
        // LoadReport then says so.
        if !cfg.allow_cpu_fallback { return Err(format!("{why} Choose another backend in Engine, or enable CPU fallback.")); }
    }
    if rid != RuntimeId::LlamaCpp { cfg.gpu_layers = None; }
    s.host.remove(&d.id).await;
    let loaded = adapter.load(&d, &cfg).await.map_err(e)?;
    let report = loaded.report().clone();
    s.host.insert(loaded).await;
    if args.make_active.unwrap_or(true) {
        s.host.set_active(Some(d.id.clone())).await;
        let mut sh = s.shell();
        sh.last_active_artifact_id = Some(d.id.clone());
        let _ = s.set_setting("shell", &sh);
    }
    if let Some(w) = s.worker.lock().await.as_ref() { w.notify_model_changed(); }
    Ok(report)
}

#[tauri::command]
pub async fn model_unload(s: State<'_, AppState>, id: String) -> R<bool> {
    if let Some(w) = s.worker.lock().await.as_ref() { w.mark_not_ready().await?; }
    let r = s.host.remove(&id).await;
    if let Some(w) = s.worker.lock().await.as_ref() { w.notify_model_changed(); }
    Ok(r)
}

#[tauri::command]
pub async fn model_set_active(s: State<'_, AppState>, id: String) -> R<()> {
    s.host.get(&id).await.ok_or("Model is not loaded.")?;
    if let Some(w) = s.worker.lock().await.as_ref() { w.mark_not_ready().await?; }
    s.host.set_active(Some(id)).await;
    if let Some(w) = s.worker.lock().await.as_ref() { w.notify_model_changed(); }
    Ok(())
}

#[tauri::command]
pub async fn loaded_models(s: State<'_, AppState>) -> R<Value> {
    Ok(json!({"active": s.host.active_id().await, "models": s.host.infos().await}))
}

#[tauri::command]
pub fn model_trust(s: State<'_, AppState>, id: String, code_hash: String) -> R<()> {
    let db = s.db.lock().unwrap();
    let mut d = db.model(&id).map_err(e)?.ok_or("Model not found.")?;
    d.trusted_custom_code_hash = Some(code_hash);
    db.upsert_model(&d, &[]).map_err(e)
}

// ------------------------------------------------------------------ Hugging Face import

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VariantView { variant: InstallVariant, routing: RoutingDecision, plan: Option<ResourcePlan> }

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalysisView { key: String, analysis: RepoAnalysis, variants: Vec<VariantView> }

fn draft(a: &RepoAnalysis, v: &InstallVariant) -> ModelDescriptor {
    ModelDescriptor {
        id: format!("draft:{}", v.key), display_name: a.repo_id.clone(), publisher: a.publisher.clone(), repository: Some(a.repo_id.clone()), revision: a.commit_sha.clone(),
        tasks: v.tasks.clone(), format: v.format.clone(), architecture: v.architecture.clone(), files: v.files.clone(), total_size: v.download_bytes,
        install_dir: String::new(), external: false, preferred_runtime: None, integrity: IntegrityStatus::Unverified, compatibility: CompatibilityStatus::Experimental,
        input_modalities: v.input_modalities.clone(), trusted_custom_code_hash: None, installed_at: chrono::Utc::now(),
    }
}

#[tauri::command]
pub async fn hf_analyze(s: State<'_, AppState>, input: String) -> R<AnalysisView> {
    let r = hf::parse_reference(&input).map_err(e)?;
    let token = secrets::get(secrets::HF_TOKEN);
    let client = HubClient::new(token.clone());
    let http = pocketai_core::download::http_client();
    let a = pocketai_core::analysis::analyze_repository(&client, &http, token.as_deref(), &r).await.map_err(e)?;
    let hw = s.hardware.lock().unwrap().clone();
    let variants = a.variants.iter().map(|v| {
        let d = draft(&a, v);
        let routing = s.registry.route(&d, &hw);
        let plan = plan_for(&s, &d, routing.recommended);
        VariantView { variant: v.clone(), routing, plan }
    }).collect();
    let key = uuid::Uuid::new_v4().to_string();
    s.analyses.lock().unwrap().insert(key.clone(), a.clone());
    Ok(AnalysisView { key, analysis: a, variants })
}

#[tauri::command]
pub fn hf_install(s: State<'_, AppState>, key: String, variant_key: String, runtime: Option<RuntimeId>) -> R<String> {
    let a = s.analyses.lock().unwrap().get(&key).cloned().ok_or("Analysis expired; analyze the repository again.")?;
    let v = a.variants.iter().find(|v| v.key == variant_key).ok_or("Unknown variant.")?;
    let plan = InstallPlan::new(&a, v, runtime).ok_or("Repository revision could not be pinned.")?;
    let free = fs4_free(&s.store.root);
    s.installs.set_hf_token(secrets::get(secrets::HF_TOKEN));
    s.installs.enqueue(plan, free)
}

fn fs4_free(p: &std::path::Path) -> u64 { std::fs::create_dir_all(p).ok(); fs4::available_space(p).unwrap_or(0) }

#[tauri::command] pub fn downloads_list(s: State<'_, AppState>) -> Vec<JobSnapshot> { s.installs.snapshots() }
#[tauri::command] pub fn download_pause(s: State<'_, AppState>, job: String) { s.installs.pause(&job) }
#[tauri::command] pub fn download_resume(s: State<'_, AppState>, job: String) { s.installs.resume(&job) }
#[tauri::command] pub fn download_cancel(s: State<'_, AppState>, job: String) { s.installs.cancel(&job) }

#[tauri::command]
pub fn hf_token_status() -> bool { secrets::get(secrets::HF_TOKEN).is_some() }
#[tauri::command]
pub fn hf_token_set(token: Option<String>) -> R<()> {
    match token.map(|t| t.trim().to_string()).filter(|t| !t.is_empty()) {
        Some(t) => { if !t.starts_with("hf_") { return Err("Hugging Face tokens start with hf_.".into()); } secrets::set(secrets::HF_TOKEN, &t).map_err(e) }
        None => { secrets::delete(secrets::HF_TOKEN); Ok(()) }
    }
}

/// Import a local file/folder (e.g. a GGUF already on disk) by reference.
#[tauri::command]
pub fn model_import_local(s: State<'_, AppState>, path: String) -> R<String> {
    let p = std::path::PathBuf::from(&path);
    anyhow_to(|| {
        anyhow::ensure!(p.is_file() && p.extension().map_or(false, |x| x.eq_ignore_ascii_case("gguf")), "Only local .gguf files can be imported directly; use Hugging Face import for other formats.");
        let h = pocketai_core::gguf::read_metadata_file(&p)?;
        anyhow::ensure!(!h.is_projector(), "This is a multimodal projector (mmproj), not a model.");
        let size = std::fs::metadata(&p)?.len();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let id = pocketai_core::store::sanitize_id(&format!("local-{}", name.trim_end_matches(".gguf")));
        let d = ModelDescriptor {
            id: id.clone(), display_name: h.name().map(str::to_string).unwrap_or_else(|| name.clone()), publisher: None, repository: None, revision: None,
            tasks: pocketai_core::analysis::tasks_from_gguf(&h, false), format: ModelFormat::Gguf,
            architecture: ArchitectureInfo { model_type: h.architecture().map(str::to_string), context_length: h.context_length(), block_count: h.block_count().map(|v| v as u32), attention_heads: h.head_count().map(|v| v as u32), kv_heads: h.head_count_kv().map(|v| v as u32), head_dim: h.key_length().map(|v| v as u32), hidden_size: h.embedding_length().map(|v| v as u32), quantization: h.file_type().map(|f| pocketai_core::gguf::file_type_label(f).to_string()), ..Default::default() },
            files: vec![ModelFile { path: name.clone(), size: Some(size), role: FileRole::Weights, publisher_sha256: None, component: None }], total_size: size,
            install_dir: p.parent().unwrap().display().to_string(), external: true, preferred_runtime: Some(RuntimeId::LlamaCpp), integrity: IntegrityStatus::Unverified,
            compatibility: CompatibilityStatus::Experimental, input_modalities: vec![Modality::Text], trusted_custom_code_hash: None, installed_at: chrono::Utc::now(),
        };
        s.db.lock().unwrap().upsert_model(&d, &[(name, None, p.display().to_string(), Some(size))])?;
        Ok(id)
    })
}
fn anyhow_to<T>(f: impl FnOnce() -> anyhow::Result<T>) -> R<T> { f().map_err(|x| x.to_string()) }

// ------------------------------------------------------------------ settings

#[tauri::command] pub fn settings_get(s: State<'_, AppState>) -> Value { json!({"engine": s.engine(), "server": s.server_settings(), "shell": s.shell(), "launchAtStartup": platform::launch_at_startup_enabled()}) }
#[tauri::command] pub fn engine_settings_set(s: State<'_, AppState>, v: EngineSettings) -> R<()> { s.set_setting("engine", &v).map_err(e) }
#[tauri::command]
pub fn shell_settings_set(s: State<'_, AppState>, v: ShellSettings) -> R<()> {
    if v.launch_at_startup != platform::launch_at_startup_enabled() { platform::set_launch_at_startup(v.launch_at_startup).map_err(e)?; }
    s.set_setting("shell", &v).map_err(e)
}

// ------------------------------------------------------------------ local server

#[tauri::command]
pub async fn server_status(s: State<'_, AppState>) -> R<Value> {
    let st = s.server_settings();
    let running = s.server.lock().await.as_ref().map(|h| h.addr.to_string());
    let lan = platform::lan_addresses();
    let host = if st.lan_enabled { lan.first().cloned().unwrap_or_else(|| "127.0.0.1".into()) } else { "127.0.0.1".into() };
    let base = format!("http://{host}:{}/v1", st.port);
    let key = st.require_access_key.then(|| s.access_key());
    Ok(json!({"running": running.is_some(), "address": running, "settings": st, "baseUrl": base, "lanAddresses": lan, "accessKey": key, "firewallRule": platform::firewall_rule_present()}))
}

pub async fn start_server(s: &AppState) -> R<()> {
    let mut g = s.server.lock().await;
    if g.is_some() { return Ok(()); }
    let st = s.server_settings();
    s.update_api_config();
    let server = pocketai_api::serve(s.api.clone(), st.lan_enabled, st.port).await.map_err(|x| format!("Could not bind port {}: {x}", st.port))?;
    *g = Some(server);
    Ok(())
}

#[tauri::command] pub async fn server_start(s: State<'_, AppState>) -> R<()> { start_server(&s).await }
#[tauri::command]
pub async fn stop_server(s: &AppState) -> R<()> {
    if let Some(server) = s.server.lock().await.take() { server.shutdown().await?; }
    Ok(())
}
#[tauri::command] pub async fn server_stop(s: State<'_, AppState>) -> R<()> { stop_server(&s).await }

#[tauri::command]
pub async fn server_settings_set(s: State<'_, AppState>, v: ServerSettings) -> R<()> {
    v.validate().map_err(str::to_string)?;
    let old = s.server_settings();
    let bind_changed = old.requires_listener_restart(&v);
    let running = s.server.lock().await.is_some();
    s.set_setting("server", &v).map_err(e)?;
    s.update_api_config();
    // Authentication and CORS are live request policy. Rebinding for those
    // settings briefly held the old listener open and made the same-port bind
    // fail, which surfaced as an unhandled toggle rejection in the UI.
    if running && bind_changed {
        stop_server(&s).await?;
        if let Err(err) = start_server(&s).await {
            s.set_setting("server", &old).map_err(e)?;
            s.update_api_config();
            let rollback = start_server(&s).await;
            return Err(match rollback {
                Ok(()) => format!("{err} Previous local API settings were restored."),
                Err(restore) => format!("{err} Previous settings were restored, but the local API could not restart: {restore}"),
            });
        }
    }
    Ok(())
}
#[tauri::command]
pub fn access_key_rotate(s: State<'_, AppState>) -> R<String> {
    let k = secrets::new_access_key();
    secrets::set(secrets::LOCAL_ACCESS_KEY, &k).map_err(e)?;
    s.update_api_config();
    Ok(k)
}
#[tauri::command] pub fn firewall_set(s: State<'_, AppState>, enabled: bool) -> R<bool> { platform::set_firewall_rule(enabled, s.server_settings().port).map_err(e) }

#[tauri::command]
pub async fn server_log(s: State<'_, AppState>, ch: Channel<pocketai_api::RequestLog>) -> R<()> {
    let mut rx = s.api.log.subscribe();
    tokio::spawn(async move { while let Ok(l) = rx.recv().await { if ch.send(l).is_err() { break; } } });
    Ok(())
}

// ------------------------------------------------------------------ server relay (internal)
//
// There is no user-facing pairing/connection UI: the app exposes a single
// Server address (`pocketai_controller::SERVER_ADDRESS`). If this device
// already holds a device token in Windows Credential Manager (written by an
// earlier pairing), the relay worker authenticates with it exactly as before
// (`Authorization: Bearer <token>`, 401/403 => stop, no retry loop). Nothing
// here reads, shows or accepts credentials from the UI.

pub async fn start_worker(s: &AppState) -> R<()> {
    #[cfg(feature = "internal-testing")]
    let token = crate::internal_testing::device_token(&s.data_dir)?.ok_or("This device has no stored authorization. Set up the device first.")?;
    #[cfg(not(feature = "internal-testing"))]
    let token = secrets::get(secrets::DEVICE_TOKEN).ok_or("This device has no stored authorization.")?;
    let old = {
        let mut g = s.worker.lock().await;
        if let Some(w) = g.as_ref().filter(|w| !w.is_finished()) {
            if w.state.borrow().status == pocketai_controller::WorkerStatus::Error { w.notify_model_changed(); }
            return Ok(());
        }
        g.take()
    };
    if let Some(old) = old { old.shutdown().await; }
    let mut g = s.worker.lock().await;
    if g.is_some() { return Ok(()); }
    *g = Some(pocketai_controller::WorkerClient::start(pocketai_controller::server_origin().into(), token, s.host.clone()));
    Ok(())
}

pub async fn stop_worker(s: &AppState) {
    let worker = s.worker.lock().await.take();
    if let Some(worker) = worker { worker.shutdown().await; }
}

#[tauri::command]
pub async fn worker_start(s: State<'_, AppState>) -> R<()> { start_worker(&s).await }

#[tauri::command]
pub async fn worker_stop(s: State<'_, AppState>) -> R<()> { stop_worker(&s).await; Ok(()) }

#[tauri::command]
pub async fn worker_status(s: State<'_, AppState>) -> R<pocketai_controller::WorkerState> {
    Ok(s.worker.lock().await.as_ref().map(|w| w.state.borrow().clone()).unwrap_or_default())
}

#[tauri::command]
pub fn device_setup_status(s: State<'_, AppState>) -> R<Value> {
    #[cfg(feature = "internal-testing")]
    { serde_json::to_value(crate::internal_testing::status(&s.data_dir)?).map_err(e) }
    #[cfg(not(feature = "internal-testing"))]
    { let _ = s; Ok(json!({
        "deviceConfigured": secrets::get(secrets::DEVICE_TOKEN).is_some(),
        "developerApiKeyAvailable": secrets::get(secrets::CONTROLLER_API_KEY).is_some(),
        "internalTestingProvisioning": false,
        "deviceId": null,
        "provisioningPending": false
    })) }
}

/// The developer key is only returned after an explicit user action. Device
/// tokens remain native-only and are never returned to the WebView.
#[tauri::command]
pub fn developer_api_key(s: State<'_, AppState>) -> R<String> {
    #[cfg(feature = "internal-testing")]
    { crate::internal_testing::developer_api_key(&s.data_dir)?.ok_or_else(|| "No developer API key is stored. Set up this device first.".to_string()) }
    #[cfg(not(feature = "internal-testing"))]
    { let _ = s; secrets::get(secrets::CONTROLLER_API_KEY).ok_or_else(|| "No developer API key is stored. Run the administrator provisioning utility.".to_string()) }
}

#[tauri::command]
pub async fn device_setup_provision(s: State<'_, AppState>, on_progress: Channel<String>) -> R<Value> {
    #[cfg(feature = "internal-testing")]
    {
        let status = crate::internal_testing::provision(&s.data_dir, &s.host, |message| { let _ = on_progress.send(message.to_string()); }).await?;
        serde_json::to_value(status).map_err(e)
    }
    #[cfg(not(feature = "internal-testing"))]
    { let _ = (s, on_progress); Err("Automatic device provisioning is available only in the private internal-testing build.".into()) }
}

#[tauri::command]
pub fn device_setup_clear(s: State<'_, AppState>) -> R<()> {
    #[cfg(feature = "internal-testing")]
    { crate::internal_testing::clear(&s.data_dir) }
    #[cfg(not(feature = "internal-testing"))]
    { let _ = s; Err("Local testing configuration is not enabled in this build.".into()) }
}

// ------------------------------------------------------------------ chat

#[tauri::command] pub fn conversations_list(s: State<'_, AppState>) -> R<Vec<chat::Conversation>> { chat::list(&s.db.lock().unwrap()).map_err(e) }
#[tauri::command] pub fn conversation_messages(s: State<'_, AppState>, id: String) -> R<Vec<chat::Message>> { chat::messages(&s.db.lock().unwrap(), &id).map_err(e) }
#[tauri::command] pub fn conversation_create(s: State<'_, AppState>, title: Option<String>) -> R<String> { chat::create(&s.db.lock().unwrap(), title.as_deref().unwrap_or("New chat")).map_err(e) }
#[tauri::command] pub fn conversation_rename(s: State<'_, AppState>, id: String, title: String) -> R<()> { chat::rename(&s.db.lock().unwrap(), &id, &title).map_err(e) }
#[tauri::command] pub fn conversation_delete(s: State<'_, AppState>, id: String) -> R<()> { chat::delete(&s.db.lock().unwrap(), &id).map_err(e) }
#[tauri::command] pub async fn chat_send(s: State<'_, AppState>, input: SendInput, on_event: Channel<ChatEvent>) -> R<()> { chat::send(&s, input, on_event).await }
#[tauri::command] pub fn chat_cancel(s: State<'_, AppState>, conversation_id: String) { if let Some(c) = s.chat_cancels.lock().unwrap().get(&conversation_id) { c.cancel(); } }

// ------------------------------------------------------------------ playground (task-specific)

#[derive(Deserialize)]
#[serde(tag = "task", rename_all = "snake_case")]
pub enum PlaygroundInput {
    Embedding { model: Option<String>, inputs: Vec<String> },
    Reranking { model: Option<String>, query: String, documents: Vec<String> },
    ImageGeneration { model: Option<String>, prompt: String, negative_prompt: Option<String>, width: u32, height: u32, steps: u32, guidance_scale: f32, seed: Option<u64>, scheduler: Option<String> },
    SpeechToText { model: Option<String>, audio_b64: String, language: Option<String> },
    TextToSpeech { model: Option<String>, input: String },
    ImageClassification { model: Option<String>, image_b64: String },
}

fn b64d(s: &str) -> R<Vec<u8>> { use base64::Engine as _; base64::engine::general_purpose::STANDARD.decode(s.split_once(";base64,").map(|x| x.1).unwrap_or(s)).map_err(|_| "Invalid base64 data.".to_string()) }
fn b64e(b: &[u8]) -> String { use base64::Engine as _; base64::engine::general_purpose::STANDARD.encode(b) }

#[tauri::command]
pub async fn playground_run(s: State<'_, AppState>, input: PlaygroundInput, on_progress: Channel<(u32, u32)>) -> R<Value> {
    let t0 = std::time::Instant::now();
    let out = match input {
        PlaygroundInput::Embedding { model, inputs } => {
            let h = s.host.resolve(model.as_deref(), ModelTask::Embedding).await?; let _p = h.gate.acquire().await;
            let o = h.model.as_embedding().ok_or("no embeddings")?.embed(inputs).await.map_err(e)?;
            json!({"dimensions": o.dimensions, "normalized": o.normalized, "vectors": o.vectors.iter().map(|v| v.iter().take(16).collect::<Vec<_>>()).collect::<Vec<_>>(), "promptTokens": o.prompt_tokens})
        }
        PlaygroundInput::Reranking { model, query, documents } => {
            let h = s.host.resolve(model.as_deref(), ModelTask::Reranking).await?; let _p = h.gate.acquire().await;
            json!({"results": h.model.as_reranker().ok_or("no reranker")?.rerank(query, documents).await.map_err(e)?})
        }
        PlaygroundInput::ImageGeneration { model, prompt, negative_prompt, width, height, steps, guidance_scale, seed, scheduler } => {
            let h = s.host.resolve(model.as_deref(), ModelTask::ImageGeneration).await?; let _p = h.gate.acquire().await;
            let (tx, mut rx) = tokio::sync::mpsc::channel(32);
            tokio::spawn(async move { while let Some(p) = rx.recv().await { let _ = on_progress.send(p); } });
            let imgs = h.model.as_image_generation().ok_or("no image generation")?.generate_images(ImageGenerationRequest { prompt, negative_prompt, width, height, steps, guidance_scale, seed, scheduler, count: 1 }, tx, CancellationToken::new()).await.map_err(e)?;
            json!({"images": imgs.iter().map(|i| json!({"png": b64e(&i.png_bytes), "seed": i.seed})).collect::<Vec<_>>()})
        }
        PlaygroundInput::SpeechToText { model, audio_b64, language } => {
            let h = s.host.resolve(model.as_deref(), ModelTask::SpeechToText).await?; let _p = h.gate.acquire().await;
            json!(h.model.as_speech_to_text().ok_or("no STT")?.transcribe(TranscriptionRequest { audio: b64d(&audio_b64)?, format: "wav".into(), language }, CancellationToken::new()).await.map_err(e)?)
        }
        PlaygroundInput::TextToSpeech { model, input } => {
            let h = s.host.resolve(model.as_deref(), ModelTask::TextToSpeech).await?; let _p = h.gate.acquire().await;
            let a = h.model.as_text_to_speech().ok_or("no TTS")?.synthesize(SpeechRequest { input, voice: None }, CancellationToken::new()).await.map_err(e)?;
            json!({"wav": b64e(&a.wav_bytes), "sampleRate": a.sample_rate})
        }
        PlaygroundInput::ImageClassification { model, image_b64 } => {
            let h = s.host.resolve(model.as_deref(), ModelTask::ImageClassification).await?; let _p = h.gate.acquire().await;
            json!({"results": h.model.as_image_classifier().ok_or("no classifier")?.classify(b64d(&image_b64)?, 5).await.map_err(e)?})
        }
    };
    Ok(json!({"output": out, "millis": t0.elapsed().as_millis() as u64}))
}

// ------------------------------------------------------------------ optional python runtime & migration

#[tauri::command]
pub async fn python_runtime_install(s: State<'_, AppState>, base_python: String, profile: Option<String>, on_log: Channel<String>) -> R<()> {
    let profile = runtime_python::PythonProfile::parse(profile.as_deref().unwrap_or("cpu")).map_err(|m| m.to_string())?;
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    tokio::spawn(async move { while let Some(l) = rx.recv().await { let _ = on_log.send(l); } });
    s.python.reset().await;
    runtime_python::install(&s.python_paths, std::path::Path::new(&base_python), profile, tx, CancellationToken::new()).await.map_err(|x| format!("{x:#}"))
}

#[tauri::command]
pub fn migration_run(s: State<'_, AppState>) -> R<pocketai_core::migration::MigrationReport> {
    let appdata = std::env::var("APPDATA").map_err(e)?;
    let catalog: Value = serde_json::from_str(pocketai_core::BUNDLED_CATALOG).map_err(e)?;
    let mut rep = {
        let db = s.db.lock().unwrap();
        pocketai_core::migration::run(&db, &pocketai_core::migration::flutter_data_dir(std::path::Path::new(&appdata)), &s.data_dir, &catalog).map_err(e)?
    };
    // The live ModelStore is never swapped at runtime (that would race with
    // loaded models and downloads). If the imported settings point somewhere
    // else, say so; the new folder is used from the next launch.
    let configured = s.shell().models_folder;
    let default_root = s.store.root.clone();
    let wanted = pocketai_core::migration::resolve_models_root(configured.as_deref(), &default_root).path;
    rep.restart_required = wanted != s.store.root;
    Ok(rep)
}
