// Typed bridge to the Rust backend (src-tauri/src/commands.rs).
import { Channel, invoke as tauriInvoke, type InvokeArgs } from "@tauri-apps/api/core";
import { logIpcFailure } from "./diagnostics";
import type {
  AnalysisView, ChatEvent, ChatMessageRow, Conversation, EngineSettings, HardwareProfile, HostedInfo, JobSnapshot, LoadReport,
  ModelView, RequestLog, RuntimeCapabilities, RuntimeId, ServerSettings, ShellSettings,
} from "./types";

function invoke<T>(command: string, args?: InvokeArgs): Promise<T> {
  return tauriInvoke<T>(command, args).catch((error: unknown) => {
    logIpcFailure(command, error);
    throw error;
  });
}

export interface AppInfo { version: string; dataDir: string; modelsDir: string; serverAddress: string; buildFeatures: string[]; startupNotices?: string[] }
export interface ServerStatus {
  running: boolean; address: string | null; settings: ServerSettings; baseUrl: string; lanAddresses: string[];
  accessKey: string | null; firewallRule: boolean;
}
export type WorkerStatus = "disconnected" | "connecting" | "connected" | "readiness_pending" | "ready" | "reconnecting" | "repair_required" | "stopping" | "error";
export interface WorkerState {
  status: WorkerStatus; device_id: string | null; advertised_model: string | null; last_error: string | null;
  served: number; reconnect_attempts: number;
}
export interface DeviceSetupStatus {
  deviceConfigured: boolean; developerApiKeyAvailable: boolean;
  internalTestingProvisioning?: boolean; deviceId?: string | null; provisioningPending?: boolean; setupError?: string | null;
}
export interface DefaultCatalogArtifact {
  id: string; quantization: string; format: string; filename: string;
  source: { type: string; repoId: string; revision: string; path: string };
  expectedSize: number; expectedSha256: string;
}
export interface DefaultCatalogModel {
  id: string; displayName: string; architecture: string; parameterCount: string; contextLength: number;
  category: "general" | "coding" | "reasoning"; license: string;
  resources: { blockCount?: number; attentionHeadCount?: number; kvHeadCount?: number; keyLength?: number; valueLength?: number; kvCacheType?: string };
  artifacts: DefaultCatalogArtifact[];
}
export interface DefaultCatalogItem {
  catalog: DefaultCatalogModel; routing: ModelView["routing"]; plan: ModelView["plan"];
  loaded: boolean; installed: boolean;
}
export interface SettingsBundle { engine: EngineSettings; server: ServerSettings; shell: ShellSettings; launchAtStartup: boolean }
export interface MigrationReport { source_found: boolean; conversations: number; messages: number; memories: number; models_linked: string[]; models_skipped: [string, string][]; settings_imported: string[]; already_done: boolean;
  models_dir?: string | null; models_dir_custom?: boolean; models_already_present?: string[]; warnings?: string[]; pending?: boolean; restart_required?: boolean }

export type PlaygroundInput =
  | { task: "embedding"; model?: string; inputs: string[] }
  | { task: "reranking"; model?: string; query: string; documents: string[] }
  | { task: "image_generation"; model?: string; prompt: string; negative_prompt?: string; width: number; height: number; steps: number; guidance_scale: number; seed?: number; scheduler?: string }
  | { task: "speech_to_text"; model?: string; audio_b64: string; language?: string }
  | { task: "text_to_speech"; model?: string; input: string }
  | { task: "image_classification"; model?: string; image_b64: string };

export const api = {
  appInfo: () => invoke<AppInfo>("app_info"),
  hardware: (refresh = false) => invoke<HardwareProfile>("hardware_profile", { refresh }),
  runtimes: () => invoke<RuntimeCapabilities[]>("runtimes"),

  models: () => invoke<ModelView[]>("models_list"),
  catalogModels: () => invoke<DefaultCatalogItem[]>("catalog_models"),
  catalogDownload: (modelId: string, artifactId: string) => invoke<string>("catalog_download", { modelId, artifactId }),
  deleteModel: (id: string) => invoke<void>("model_delete", { id }),
  loadModel: (id: string, runtime?: RuntimeId) => invoke<LoadReport>("model_load", { args: { id, runtime, makeActive: true } }),
  unloadModel: (id: string) => invoke<boolean>("model_unload", { id }),
  setActive: (id: string) => invoke<void>("model_set_active", { id }),
  loaded: () => invoke<{ active: string | null; models: HostedInfo[] }>("loaded_models"),
  trustModel: (id: string, codeHash: string) => invoke<void>("model_trust", { id, codeHash }),
  importLocal: (path: string) => invoke<string>("model_import_local", { path }),

  analyze: (input: string) => invoke<AnalysisView>("hf_analyze", { input }),
  install: (key: string, variantKey: string, runtime?: RuntimeId) => invoke<string>("hf_install", { key, variantKey, runtime }),
  hfTokenStatus: () => invoke<boolean>("hf_token_status"),
  hfTokenSet: (token: string | null) => invoke<void>("hf_token_set", { token }),

  downloads: () => invoke<JobSnapshot[]>("downloads_list"),
  pause: (job: string) => invoke<void>("download_pause", { job }),
  resume: (job: string) => invoke<void>("download_resume", { job }),
  cancel: (job: string) => invoke<void>("download_cancel", { job }),

  settings: () => invoke<SettingsBundle>("settings_get"),
  setEngine: (v: EngineSettings) => invoke<void>("engine_settings_set", { v }),
  setShell: (v: ShellSettings) => invoke<void>("shell_settings_set", { v }),

  serverStatus: () => invoke<ServerStatus>("server_status"),
  serverStart: () => invoke<void>("server_start"),
  serverStop: () => invoke<void>("server_stop"),
  setServer: (v: ServerSettings) => invoke<void>("server_settings_set", { v }),
  rotateKey: () => invoke<string>("access_key_rotate"),
  setFirewall: (enabled: boolean) => invoke<boolean>("firewall_set", { enabled }),
  serverLog: (onLog: (l: RequestLog) => void) => { const ch = new Channel<RequestLog>(); ch.onmessage = onLog; return invoke<void>("server_log", { ch }); },
  deviceSetupStatus: () => invoke<DeviceSetupStatus>("device_setup_status"),
  deviceSetupProvision: (onProgress: (message: string) => void) => {
    const ch = new Channel<string>(); ch.onmessage = onProgress;
    return invoke<DeviceSetupStatus>("device_setup_provision", { onProgress: ch });
  },
  deviceSetupClear: () => invoke<void>("device_setup_clear"),
  developerApiKey: () => invoke<string>("developer_api_key"),
  workerStatus: () => invoke<WorkerState>("worker_status"),
  workerStart: () => invoke<void>("worker_start"),
  workerStop: () => invoke<void>("worker_stop"),


  conversations: () => invoke<Conversation[]>("conversations_list"),
  messages: (id: string) => invoke<ChatMessageRow[]>("conversation_messages", { id }),
  createConversation: (title?: string) => invoke<string>("conversation_create", { title }),
  renameConversation: (id: string, title: string) => invoke<void>("conversation_rename", { id, title }),
  deleteConversation: (id: string) => invoke<void>("conversation_delete", { id }),
  chatSend: (input: { conversationId: string; text: string; imagesB64?: string[]; modelId?: string; temperature?: number; maxTokens?: number; systemPrompt?: string }, onEvent: (e: ChatEvent) => void) => {
    const ch = new Channel<ChatEvent>();
    ch.onmessage = onEvent;
    return invoke<void>("chat_send", { input: { imagesB64: [], ...input }, onEvent: ch });
  },
  chatCancel: (conversationId: string) => invoke<void>("chat_cancel", { conversationId }),

  playground: (input: PlaygroundInput, onProgress?: (p: [number, number]) => void) => {
    const ch = new Channel<[number, number]>();
    ch.onmessage = (p) => onProgress?.(p);
    return invoke<{ output: any; millis: number }>("playground_run", { input, onProgress: ch });
  },
  installPython: (basePython: string, profile: "cpu" | "cuda", onLog: (l: string) => void) => { const ch = new Channel<string>(); ch.onmessage = onLog; return invoke<void>("python_runtime_install", { basePython, profile, onLog: ch }); },
  migrate: () => invoke<MigrationReport>("migration_run"),
};

export function errorText(e: unknown): string {
  if (typeof e === "string") return e;
  if (e && typeof e === "object" && "message" in e) return String((e as { message: unknown }).message);
  return "Something went wrong.";
}
