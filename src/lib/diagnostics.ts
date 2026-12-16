import { invoke as tauriInvoke } from "@tauri-apps/api/core";

interface StartupEvent {
  at: string;
  level: string;
  message: string;
  details?: string;
}

declare global {
  interface Window {
    __POCKETAI_DIAGNOSTICS__?: {
      events: StartupEvent[];
      log: (level: string, message: unknown, details?: unknown) => void;
      showError: (message: unknown, details?: unknown) => void;
      setSink: (sink: (event: StartupEvent) => void) => void;
    };
  }
}

function forward(event: StartupEvent) {
  const message = JSON.stringify(event);
  void tauriInvoke("frontend_diagnostic", { level: event.level, message }).catch((error) => {
    console.error("Could not persist PocketAI frontend diagnostic", error, event);
  });
}

export function logStartup(message: string, details?: unknown, level = "info") {
  window.__POCKETAI_DIAGNOSTICS__?.log(level, message, details);
}

export function logStartupError(message: string, details?: unknown) {
  window.__POCKETAI_DIAGNOSTICS__?.showError(message, details);
}

export function connectStartupDiagnostics() {
  const diagnostics = window.__POCKETAI_DIAGNOSTICS__;
  if (!diagnostics) {
    console.error("PocketAI bootstrap diagnostics script is missing");
    return;
  }
  logStartup("frontend module entry loaded", {
    url: location.href,
    readyState: document.readyState,
    scripts: Array.from(document.scripts, (script) => script.src || "inline"),
    stylesheets: Array.from(document.styleSheets, (sheet) => sheet.href || "inline"),
    rootElementPresent: Boolean(document.getElementById("root")),
  });
}

export function logIpcFailure(command: string, error: unknown) {
  const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
  window.__POCKETAI_DIAGNOSTICS__?.log("error", `IPC ${command} rejected`, message);
}

// Connect before App and its component modules evaluate, so import-time failures
// from those modules are already forwarded to the persistent Rust log.
if (window.__POCKETAI_DIAGNOSTICS__) {
  window.__POCKETAI_DIAGNOSTICS__.setSink(forward);
  logStartup("frontend diagnostic bridge installed");
}
