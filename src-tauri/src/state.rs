use crate::platform::secrets;
use pocketai_api::{ApiConfig, ApiState};
use pocketai_controller::WorkerClient;
use pocketai_core::analysis::RepoAnalysis;
use pocketai_core::db::Db;
use pocketai_core::hardware::HardwareProfile;
use pocketai_core::host::ModelHost;
use pocketai_core::install::InstallManager;
use pocketai_core::model::*;
use pocketai_core::router::RuntimeRegistry;
use pocketai_core::runtime::{KvCacheType, LoadConfig};
use pocketai_core::store::ModelStore;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineSettings {
    pub backend: ExecutionBackend,
    /// "Automatic": pick the best backend each runtime reports as usable at
    /// load time. Off for settings saved before this option existed, so
    /// upgrades keep their explicit choice. `backend` is then ignored.
    #[serde(default)]
    pub auto_backend: bool,
    pub allow_cpu_fallback: bool,
    pub context_length: u32,
    pub gpu_layer_overrides: HashMap<String, u32>,
    pub threads: Option<u32>,
    pub flash_attention: bool,
    pub kv_cache_type: KvCacheType,
    pub use_mmap: bool,
    pub precision: Option<String>,
    pub cpu_offload: bool,
    pub runtime_overrides: HashMap<String, RuntimeId>,
}
impl Default for EngineSettings {
    fn default() -> Self {
        Self { backend: ExecutionBackend::Vulkan, auto_backend: false, allow_cpu_fallback: false, context_length: 8192, gpu_layer_overrides: HashMap::new(), threads: None,
               flash_attention: true, kv_cache_type: KvCacheType::F16, use_mmap: true, precision: None, cpu_offload: false, runtime_overrides: HashMap::new() }
    }
}
impl EngineSettings {
    /// Settings for a genuinely fresh installation: Automatic backend
    /// selection. The stored `backend` is the always-safe CPU and is ignored
    /// while `auto_backend` is on; the real choice is made per runtime at load
    /// time by [`pocketai_core::backend::resolve_auto`] from what that runtime
    /// reports as compiled *and* usable. No hardware probing happens here —
    /// hardware alone says nothing about what this build can drive.
    pub fn first_run() -> Self {
        Self { backend: ExecutionBackend::Cpu, auto_backend: true, ..Self::default() }
    }

    /// Backend to use for a runtime: the explicit choice, or Automatic's pick
    /// (with the reason it gives).
    pub fn effective_backend(&self, caps: &RuntimeCapabilities) -> (ExecutionBackend, Option<String>) {
        if self.auto_backend { let c = pocketai_core::backend::resolve_auto(caps); (c.backend, Some(c.reason)) } else { (self.backend, None) }
    }

    pub fn load_config(&self, model_id: &str, caps: &RuntimeCapabilities) -> LoadConfig {
        let (backend, auto_reason) = self.effective_backend(caps);
        LoadConfig { backend, auto_reason, allow_cpu_fallback: self.allow_cpu_fallback, context_length: Some(self.context_length), gpu_layers: self.gpu_layer_overrides.get(model_id).copied(),
                     threads: self.threads, flash_attention: self.flash_attention, kv_cache_type: self.kv_cache_type, use_mmap: self.use_mmap, precision: self.precision.clone(), cpu_offload: self.cpu_offload }
    }
}

/// Same fields/defaults as Flutter `DesktopServerSettings`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ServerSettings { pub port: u16, pub lan_enabled: bool, pub cors_enabled: bool, pub require_access_key: bool, pub start_on_launch: bool }
impl Default for ServerSettings { fn default() -> Self { Self { port: 11434, lan_enabled: false, cors_enabled: true, require_access_key: true, start_on_launch: true } } }
impl ServerSettings {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.port < 1024 { return Err("Choose a port between 1024 and 65535."); }
        Ok(())
    }
    pub fn requires_listener_restart(&self, next: &Self) -> bool {
        self.port != next.port || self.lan_enabled != next.lan_enabled
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ShellSettings { pub dark_mode: bool, pub minimize_to_tray: bool, pub launch_at_startup: bool, pub models_folder: Option<String>, pub last_active_artifact_id: Option<String>, pub restore_on_launch: bool }
impl Default for ShellSettings { fn default() -> Self { Self { dark_mode: true, minimize_to_tray: true, launch_at_startup: false, models_folder: None, last_active_artifact_id: None, restore_on_launch: true } } }

/// Writes first-run engine settings, but only when no `engine` setting has
/// ever been saved. Existing installations (explicit CPU/Vulkan/CUDA choice or
/// Automatic) are never touched. Returns whether defaults were written.
pub fn ensure_first_run_engine_settings(db: &pocketai_core::db::Db) -> anyhow::Result<bool> {
    if db.setting("engine").is_some() { return Ok(false); }
    db.set_setting("engine", &serde_json::to_value(EngineSettings::first_run())?)?;
    Ok(true)
}

pub type ServerHandle = pocketai_api::ApiServerHandle;

pub struct AppState {
    pub data_dir: PathBuf,
    pub db: Arc<Mutex<Db>>,
    pub store: ModelStore,
    /// Problems found while starting up (before logging exists), shown in Settings.
    pub startup_notices: Vec<String>,
    pub registry: RuntimeRegistry,
    pub python: Arc<runtime_python::PythonAdapter>,
    pub python_paths: runtime_python::PythonRuntimePaths,
    pub host: ModelHost,
    pub installs: InstallManager,
    pub hardware: Mutex<HardwareProfile>,
    pub analyses: Mutex<HashMap<String, RepoAnalysis>>,
    pub api: ApiState,
    pub server: tokio::sync::Mutex<Option<ServerHandle>>,
    pub worker: tokio::sync::Mutex<Option<WorkerClient>>,
    pub chat_cancels: Mutex<HashMap<String, CancellationToken>>,
    pub load_lock: tokio::sync::Mutex<()>,
}

impl AppState {
    pub fn setting<T: for<'a> Deserialize<'a> + Default>(&self, key: &str) -> T {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).setting(key).and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default()
    }
    pub fn set_setting<T: Serialize>(&self, key: &str, v: &T) -> anyhow::Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_setting(key, &serde_json::to_value(v)?)?;
        Ok(())
    }
    pub fn engine(&self) -> EngineSettings { self.setting("engine") }
    pub fn server_settings(&self) -> ServerSettings { self.setting("server") }
    pub fn shell(&self) -> ShellSettings { self.setting("shell") }

    pub fn access_key(&self) -> String {
        if let Some(k) = secrets::get(secrets::LOCAL_ACCESS_KEY) { return k; }
        let k = secrets::new_access_key();
        let _ = secrets::set(secrets::LOCAL_ACCESS_KEY, &k);
        k
    }
    pub fn api_config(&self) -> ApiConfig {
        let s = self.server_settings();
        ApiConfig { access_key: s.require_access_key.then(|| self.access_key()), cors: s.cors_enabled }
    }

    pub fn update_api_config(&self) {
        *self.api.config.write().unwrap_or_else(std::sync::PoisonError::into_inner) = self.api_config();
    }
}

#[cfg(test)]
mod first_run_tests {
    use super::*;
    use ExecutionBackend::*;
    use pocketai_core::db::Db;
    use pocketai_core::model::{BackendIssue, RuntimeId};

    /// What a runtime adapter reports: `supported` = compiled AND usable on this
    /// machine; `issues` = why the others are not.
    fn caps(supported: &[ExecutionBackend], issues: &[(ExecutionBackend, &str)]) -> RuntimeCapabilities {
        let mut c = RuntimeCapabilities::unavailable(RuntimeId::LlamaCpp, "x");
        c.available = true; c.unavailable_reason = None;
        c.supported_backends = supported.to_vec();
        c.unavailable_backends = issues.iter().map(|(b, r)| BackendIssue { backend: *b, reason: r.to_string() }).collect();
        c
    }
    fn fresh() -> EngineSettings {
        let db = Db::open_in_memory().unwrap();
        assert!(ensure_first_run_engine_settings(&db).unwrap());
        serde_json::from_value(db.setting("engine").unwrap()).unwrap()
    }

    #[test]
    fn fresh_install_is_automatic_with_safe_cpu_value() {
        let e = fresh();
        assert!(e.auto_backend);
        assert_eq!(e.backend, Cpu);
        assert!(!e.allow_cpu_fallback);
    }

    #[test] // 1
    fn fresh_cpu_only_build_picks_cpu() {
        let c = caps(&[Cpu], &[(Vulkan, "not compiled into this build"), (Cuda, "not compiled into this build")]);
        assert_eq!(fresh().effective_backend(&c).0, Cpu);
    }
    #[test] // 2
    fn fresh_standard_vulkan_build_picks_vulkan() {
        let c = caps(&[Cpu, Vulkan], &[(Cuda, "not compiled into this build")]);
        assert_eq!(fresh().effective_backend(&c).0, Vulkan);
    }
    #[test] // 3
    fn fresh_cuda_build_picks_cuda_not_vulkan() {
        let c = caps(&[Cpu, Vulkan, Cuda], &[]);
        assert_eq!(fresh().effective_backend(&c).0, Cuda);
    }
    #[test] // 4
    fn nvidia_gpu_but_cuda_not_compiled_never_picks_cuda() {
        let c = caps(&[Cpu, Vulkan], &[(Cuda, "CUDA support is not compiled into this build")]);
        let (b, why) = fresh().effective_backend(&c);
        assert_eq!(b, Vulkan);
        assert!(why.unwrap().contains("not compiled"));
    }
    #[test] // 5
    fn vulkan_hardware_but_vulkan_not_compiled_picks_cpu() {
        let c = caps(&[Cpu], &[(Vulkan, "Vulkan is not compiled into this build")]);
        assert_eq!(fresh().effective_backend(&c).0, Cpu);
    }
    #[test] // 6
    fn cuda_compiled_but_runtime_unavailable_falls_to_next_usable() {
        let c = caps(&[Cpu, Vulkan], &[(Cuda, "cudart64_12.dll could not be loaded")]);
        let (b, why) = fresh().effective_backend(&c);
        assert_eq!(b, Vulkan);
        assert!(why.unwrap().contains("cudart64_12.dll"));
        let c = caps(&[Cpu], &[(Cuda, "cudart64_12.dll could not be loaded")]);
        assert_eq!(fresh().effective_backend(&c).0, Cpu);
    }
    #[test] // 7
    fn cpu_only_hardware_picks_cpu() {
        let c = caps(&[Cpu], &[(Vulkan, "no Vulkan-capable GPU found"), (Cuda, "no NVIDIA GPU found")]);
        assert_eq!(fresh().effective_backend(&c).0, Cpu);
    }
    #[test] // runtime-specific support: ONNX offers DirectML only
    fn onnx_style_runtime_uses_its_own_gpu_backend() {
        let c = caps(&[Cpu, DirectMl], &[(Cuda, "ONNX CUDA provider not usable"), (Vulkan, "not supported by ONNX Runtime")]);
        assert_eq!(fresh().effective_backend(&c).0, DirectMl);
    }

    fn seeded(e: &EngineSettings) -> Db {
        let db = Db::open_in_memory().unwrap();
        db.set_setting("engine", &serde_json::to_value(e).unwrap()).unwrap();
        db
    }
    fn reload(db: &Db) -> EngineSettings { serde_json::from_value(db.setting("engine").unwrap()).unwrap() }

    #[test] // 8
    fn existing_explicit_cpu_is_untouched() {
        let mut e = EngineSettings::default(); e.backend = Cpu; e.auto_backend = false; e.context_length = 4096;
        let db = seeded(&e);
        assert!(!ensure_first_run_engine_settings(&db).unwrap());
        let r = reload(&db);
        assert!(!r.auto_backend && r.backend == Cpu && r.context_length == 4096);
    }
    #[test] // 9
    fn existing_explicit_vulkan_is_untouched() {
        let mut e = EngineSettings::default(); e.backend = Vulkan; e.auto_backend = false;
        let db = seeded(&e);
        assert!(!ensure_first_run_engine_settings(&db).unwrap());
        let r = reload(&db);
        assert!(!r.auto_backend && r.backend == Vulkan);
    }
    #[test] // 10
    fn existing_automatic_is_untouched() {
        let mut e = EngineSettings::default(); e.backend = Vulkan; e.auto_backend = true; e.allow_cpu_fallback = true;
        let db = seeded(&e);
        assert!(!ensure_first_run_engine_settings(&db).unwrap());
        let r = reload(&db);
        assert!(r.auto_backend && r.backend == Vulkan && r.allow_cpu_fallback);
    }
    #[test]
    fn pre_auto_settings_json_keeps_explicit_choice() {
        // Settings saved before `auto_backend` existed must stay explicit.
        let db = Db::open_in_memory().unwrap();
        db.set_setting("engine", &serde_json::json!({"backend": "vulkan", "allow_cpu_fallback": false})).unwrap();
        assert!(!ensure_first_run_engine_settings(&db).unwrap());
        let r = reload(&db);
        assert!(!r.auto_backend && r.backend == Vulkan);
    }
    #[test]
    fn first_run_is_idempotent() {
        let db = Db::open_in_memory().unwrap();
        assert!(ensure_first_run_engine_settings(&db).unwrap());
        assert!(!ensure_first_run_engine_settings(&db).unwrap());
    }
    #[test]
    fn explicit_unavailable_backend_is_an_error_not_a_silent_switch() {
        let c = caps(&[Cpu, Vulkan], &[(Cuda, "cudart64_12.dll not found")]);
        let err = pocketai_core::backend::check_explicit(&c, Cuda).unwrap_err();
        assert!(err.contains("cudart64_12.dll"), "{err}");
    }

    #[test]
    fn local_access_key_toggle_persists_without_rebinding_the_listener() {
        let db = Db::open_in_memory().unwrap();
        let original = ServerSettings::default();
        db.set_setting("server", &serde_json::to_value(&original).unwrap()).unwrap();

        let mut enabled = original.clone();
        enabled.require_access_key = true;
        db.set_setting("server", &serde_json::to_value(&enabled).unwrap()).unwrap();
        let loaded: ServerSettings = serde_json::from_value(db.setting("server").unwrap()).unwrap();
        assert!(loaded.require_access_key);
        assert!(!original.requires_listener_restart(&loaded));

        let mut disabled = loaded.clone();
        disabled.require_access_key = false;
        db.set_setting("server", &serde_json::to_value(&disabled).unwrap()).unwrap();
        let loaded: ServerSettings = serde_json::from_value(db.setting("server").unwrap()).unwrap();
        assert!(!loaded.require_access_key);
        assert!(!enabled.requires_listener_restart(&loaded));
    }
}
