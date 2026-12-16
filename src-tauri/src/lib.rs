mod chat;
mod commands;
mod hardware;
mod platform;
#[cfg(any(feature = "internal-testing", test))]
pub(crate) mod internal_testing;
#[cfg(feature = "internal-testing")]
pub(crate) mod testing_secrets;
mod state;

use pocketai_core::db::Db;
use pocketai_core::host::ModelHost;
use pocketai_core::install::InstallManager;
use pocketai_core::router::RuntimeRegistry;
use pocketai_core::store::ModelStore;
use state::*;
use std::sync::{Arc, Mutex};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Manager, RunEvent, WindowEvent};
use tauri::webview::PageLoadEvent;

fn data_dirs() -> (std::path::PathBuf, std::path::PathBuf) {
    // %APPDATA%\PocketAI Server (Tauri)\ — deliberately not the Flutter
    // directory (%APPDATA%\Miraidyo\PocketAI Server), which is only read.
    let roaming = std::env::var_os("APPDATA").map(std::path::PathBuf::from).unwrap_or_else(|| std::env::temp_dir());
    let local = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from).unwrap_or_else(|| roaming.clone());
    (roaming.join("PocketAI Server (Tauri)"), local.join("PocketAI Server"))
}

fn build_state() -> anyhow::Result<AppState> {
    tracing::info!("startup: building application state");
    let (data_dir, local) = data_dirs();
    std::fs::create_dir_all(&data_dir)?;
    let db = Arc::new(Mutex::new(Db::open(&data_dir.join("pocketai.db"))?));
    tracing::info!(data_dir = %data_dir.display(), "startup: database opened");

    // Order matters: import legacy Flutter data/settings FIRST, then resolve
    // the models folder from the resulting `shell` setting, and only then
    // create the single ModelStore. Import failures never block start-up.
    let catalog: serde_json::Value = serde_json::from_str(pocketai_core::BUNDLED_CATALOG)?;
    let flutter_dir = std::env::var_os("APPDATA").map(|a| pocketai_core::migration::flutter_data_dir(std::path::Path::new(&a)));
    let resolution = pocketai_core::migration::startup(&db.lock().unwrap(), flutter_dir.as_deref(), &data_dir, &local.join("models"), &catalog);
    tracing::info!("startup: settings and model migration resolved");
    let mut startup_notices = vec![];
    if let Some(e) = &resolution.migration_error { startup_notices.push(format!("Import from the previous PocketAI app failed and was skipped: {e}")); }
    if let Some(m) = &resolution.migration {
        startup_notices.extend(m.warnings.iter().cloned());
    }
    if let Some(w) = &resolution.warning { startup_notices.push(w.clone()); }
    let store_root = resolution.models_root;
    std::fs::create_dir_all(&store_root)?;
    let store = ModelStore::new(&store_root);
    let hw = hardware::probe(&store_root);
    tracing::info!(models_dir = %store_root.display(), "startup: hardware profile ready");

    // First run only: Automatic backend selection. The runtime then picks from
    // what it reports as compiled AND usable; existing settings are untouched.
    ensure_first_run_engine_settings(&db.lock().unwrap())?;

    let python_paths = runtime_python::PythonRuntimePaths { root: local.join("runtimes").join("python") };
    let python = Arc::new(runtime_python::PythonAdapter::new(python_paths.clone()));
    let mut registry = RuntimeRegistry::new();
    registry.register(Arc::new(runtime_llamacpp::LlamaCppAdapter::new(&hw)));
    registry.register(Arc::new(runtime_onnx::OnnxAdapter::new(&hw)));
    registry.register(Arc::new(runtime_candle::CandleAdapter::new(&hw)));
    registry.register(python.clone());
    tracing::info!("startup: runtime adapters registered");

    let host = ModelHost::default();
    let db2 = db.clone();
    let installed: pocketai_api::InstalledLister = Arc::new(move || db2.lock().unwrap().models().unwrap_or_default().into_iter().map(|d| (d.id, d.tasks)).collect());
    let api = pocketai_api::ApiState::new(host.clone(), pocketai_api::ApiConfig { access_key: None, cors: true }, installed);
    let installs = InstallManager::new(store.clone(), db.clone(), 2);
    Ok(AppState {
        data_dir, db, store, startup_notices, registry, python, python_paths, host, installs, hardware: Mutex::new(hw), analyses: Default::default(), api,
        server: Default::default(), worker: Default::default(), chat_cancels: Default::default(), load_lock: Default::default(),
    })
}

fn init_logging() -> anyhow::Result<std::path::PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let log_dir = local.join("app.pocketaiserver.windows").join("logs");
    std::fs::create_dir_all(&log_dir)?;
    let appender = tracing_appender::rolling::never(&log_dir, "pocketai.log");
    tracing_subscriber::fmt().with_writer(appender).with_ansi(false)
        .with_env_filter("info,llama_cpp_2=warn")
        .try_init().map_err(|e| anyhow::anyhow!("could not initialize persistent logging: {e}"))?;
    Ok(log_dir)
}

fn show_startup_failure(message: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows::core::PCWSTR;
        use windows::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_OK};
        let body: Vec<u16> = std::ffi::OsStr::new(message).encode_wide().chain(Some(0)).collect();
        let title: Vec<u16> = std::ffi::OsStr::new("PocketAI Server startup error").encode_wide().chain(Some(0)).collect();
        unsafe { MessageBoxW(None, PCWSTR(body.as_ptr()), PCWSTR(title.as_ptr()), MB_OK | MB_ICONERROR); }
    }
    #[cfg(not(windows))]
    eprintln!("PocketAI Server startup error: {message}");
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let log_dir = init_logging().unwrap_or_else(|e| {
        eprintln!("PocketAI startup logging failed: {e}");
        std::env::temp_dir().join("PocketAI Server").join("logs")
    });
    tracing::info!(log_dir = %log_dir.display(), "startup: Rust entry point reached");
    std::panic::set_hook(Box::new(|info| {
        tracing::error!(panic = %info, "startup: Rust panic");
    }));
    let state = match build_state() {
        Ok(state) => state,
        Err(error) => {
            tracing::error!(error = %error, "startup: application state initialization failed");
            show_startup_failure(&format!("PocketAI Server could not initialize.\n\n{error}\n\nLog: {}", log_dir.join("pocketai.log").display()));
            return;
        }
    };
    let start_minimized = std::env::args().any(|a| a == platform::STARTUP_ARG);
    tracing::info!(start_minimized, "startup: configuring Tauri application");

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(w) = app.get_webview_window("main") { let _ = w.show(); let _ = w.unminimize(); let _ = w.set_focus(); }
        }))
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .on_page_load(|webview, payload| {
            let event = match payload.event() {
                PageLoadEvent::Started => "started",
                PageLoadEvent::Finished => "finished",
            };
            tracing::info!(label = %webview.label(), url = %payload.url(), event, "webview navigation");
        })
        .setup(move |app| {
            tracing::info!("startup: Tauri setup entered");
            #[cfg(feature = "onnx-cpu")]
            {
                let runtime = app.path().resolve(
                    "onnxruntime/onnxruntime.dll",
                    tauri::path::BaseDirectory::Resource,
                )?;
                tracing::info!(runtime = %runtime.display(), "startup: resolved packaged ONNX Runtime");
                hardware::register_onnxruntime_resource_dir(runtime.parent().ok_or_else(|| {
                    std::io::Error::other("ONNX Runtime resource DLL has no parent directory")
                })?)
                .map_err(std::io::Error::other)?;
                runtime_onnx::initialize_dynamic_runtime(&runtime)
                    .map_err(std::io::Error::other)?;
                tracing::info!("startup: ONNX Runtime initialized");
            }

            let show = MenuItem::with_id(app, "show", "Open PocketAI Server", true, None::<&str>)?;
            let toggle = MenuItem::with_id(app, "server", "Start / stop local API", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &toggle, &PredefinedMenuItem::separator(app)?, &quit])?;
            TrayIconBuilder::with_id("tray").icon(app.default_window_icon().unwrap().clone()).tooltip("PocketAI Server").menu(&menu).show_menu_on_left_click(false)
                .on_menu_event(|app, ev| match ev.id().as_ref() {
                    "show" => { if let Some(w) = app.get_webview_window("main") { let _ = w.show(); let _ = w.set_focus(); } }
                    "server" => { let h = app.clone(); tauri::async_runtime::spawn(async move { let s = h.state::<AppState>(); let running = s.server.lock().await.is_some(); if running { let _ = commands::stop_server(&s).await; } else { let _ = commands::start_server(&s).await; } }); }
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, ev| if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = ev {
                    if let Some(w) = tray.app_handle().get_webview_window("main") { let _ = w.show(); let _ = w.set_focus(); }
                })
                .build(app)?;

            if let Some(window) = app.get_webview_window("main") {
                #[cfg(feature = "diagnostic")]
                {
                    tracing::warn!("diagnostic build: opening WebView DevTools");
                    window.open_devtools();
                }
                if !start_minimized {
                    window.show()?;
                    tracing::info!("startup: main window shown");
                }
            } else {
                tracing::error!("startup: configured main window was not created");
            }

            // Background start-up: resume downloads, restore the model, and
            // start the optional local API. Gateway hosting is user-controlled.
            let h = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let s = h.state::<AppState>();
                s.installs.restore();
                let shell = s.shell();
                if shell.restore_on_launch {
                    if let Some(id) = shell.last_active_artifact_id.clone() {
                        if s.db.lock().unwrap().model(&id).ok().flatten().is_some() {
                            if let Err(err) = commands::model_load(s.clone(), serde_json::from_value(serde_json::json!({"id": id})).unwrap()).await {
                                tracing::warn!("model restore failed: {err}");
                            }
                        }
                    }
                }
                if s.server_settings().start_on_launch { if let Err(err) = commands::start_server(&s).await { tracing::warn!("{err}"); } }
            });
            Ok(())
        })
        .on_window_event(|w, ev| if let WindowEvent::CloseRequested { api, .. } = ev {
            let s = w.state::<AppState>();
            if s.shell().minimize_to_tray { api.prevent_close(); let _ = w.hide(); }
        })
        .invoke_handler(tauri::generate_handler![
            commands::frontend_diagnostic,
            commands::app_info, commands::hardware_profile, commands::runtimes,
            commands::models_list, commands::catalog_models, commands::catalog_download, commands::model_delete, commands::model_load, commands::model_unload, commands::model_set_active, commands::loaded_models, commands::model_trust, commands::model_import_local,
            commands::hf_analyze, commands::hf_install, commands::hf_token_status, commands::hf_token_set,
            commands::downloads_list, commands::download_pause, commands::download_resume, commands::download_cancel,
            commands::settings_get, commands::engine_settings_set, commands::shell_settings_set,
            commands::server_status, commands::server_start, commands::server_stop, commands::server_settings_set, commands::access_key_rotate, commands::firewall_set, commands::server_log,
            commands::device_setup_status, commands::device_setup_provision, commands::device_setup_clear, commands::developer_api_key, commands::worker_status, commands::worker_start, commands::worker_stop,
            commands::conversations_list, commands::conversation_messages, commands::conversation_create, commands::conversation_rename, commands::conversation_delete, commands::chat_send, commands::chat_cancel,
            commands::playground_run, commands::python_runtime_install, commands::migration_run,
        ])
        .build(tauri::generate_context!());
    let app = match app {
        Ok(app) => app,
        Err(error) => {
            tracing::error!(error = %error, "startup: Tauri application build failed");
            show_startup_failure(&format!("PocketAI Server could not create its window.\n\n{error}\n\nLog: {}", log_dir.join("pocketai.log").display()));
            return;
        }
    };

    tracing::info!("startup: entering Tauri event loop");
    app.run(|h, ev| if let RunEvent::Exit = ev {
        tracing::info!("shutdown: Tauri exit requested");
        // Clean shutdown: stop network listeners, controller, unload every
        // native model and stop the Python worker before the process exits.
        let s = h.state::<AppState>();
        tauri::async_runtime::block_on(async {
            if let Some(x) = s.server.lock().await.take() { let _ = x.shutdown().await; }
            commands::stop_worker(&s).await;
            s.host.unload_all().await;
            for a in s.registry.adapters() { a.shutdown().await; }
        });
    });
}
