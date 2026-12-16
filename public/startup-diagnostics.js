(() => {
  const events = [];
  let sink = null;
  const format = (value) => {
    if (value instanceof Error) return `${value.name}: ${value.message}\n${value.stack || ""}`;
    if (typeof value === "string") return value;
    try { return JSON.stringify(value); } catch { return String(value); }
  };
  const log = (level, message, details) => {
    const event = { at: new Date().toISOString(), level, message: format(message), details: details == null ? undefined : format(details) };
    events.push(event);
    const write = console[level] || console.log;
    write.call(console, `[PocketAI startup ${level}] ${event.message}`, event.details || "");
    if (sink) sink(event);
  };
  const showError = (message, details) => {
    log("error", message, details);
    const render = () => {
      if (document.getElementById("pocketai-startup-error")) return;
      const panel = document.createElement("main");
      panel.id = "pocketai-startup-error";
      Object.assign(panel.style, {
        position: "fixed", inset: "0", zIndex: "2147483647", overflow: "auto",
        padding: "48px", background: "#111114", color: "#f5f5f7",
        font: "14px/1.6 system-ui, sans-serif", boxSizing: "border-box",
      });
      const title = document.createElement("h1");
      title.textContent = "PocketAI Server could not start";
      title.style.cssText = "font-size:24px;margin:0 0 12px";
      const body = document.createElement("p");
      body.textContent = "Startup failed before the interface was ready. The details below are also recorded in the application log.";
      const error = document.createElement("pre");
      error.textContent = `${format(message)}${details == null ? "" : `\n\n${format(details)}`}`;
      error.style.cssText = "white-space:pre-wrap;overflow-wrap:anywhere;color:#fca5a5;background:#1c1c22;padding:16px;border-radius:8px";
      const logPath = document.createElement("p");
      logPath.textContent = "Log: %LOCALAPPDATA%\\app.pocketaiserver.windows\\logs\\pocketai.log";
      panel.append(title, body, error, logPath);
      document.body.appendChild(panel);
    };
    if (document.body) render(); else document.addEventListener("DOMContentLoaded", render, { once: true });
  };
  window.__POCKETAI_DIAGNOSTICS__ = {
    events,
    log,
    showError,
    setSink(nextSink) {
      sink = nextSink;
      for (const event of events) sink(event);
    },
  };
  log("info", "bootstrap diagnostics script executed", { readyState: document.readyState, url: location.href });

  window.addEventListener("error", (event) => {
    const target = event.target;
    if (target && target !== window) {
      const url = target.src || target.href || target.currentSrc || "unknown resource";
      const tag = (target.tagName || "resource").toLowerCase();
      log("error", `asset load failed: ${tag} ${url}`);
      if (tag === "script" || (tag === "link" && target.rel === "stylesheet")) {
        showError("A required frontend asset failed to load.", `${tag}: ${url}`);
      }
      return;
    }
    const detail = event.error?.stack || `${event.message || "JavaScript error"} at ${event.filename || "unknown file"}:${event.lineno || 0}:${event.colno || 0}`;
    showError("A frontend JavaScript error prevented startup.", detail);
  }, true);
  window.addEventListener("unhandledrejection", (event) => {
    showError("An unhandled frontend startup operation failed.", format(event.reason));
  });
  document.addEventListener("DOMContentLoaded", () => log("info", "DOM content loaded"), { once: true });
  window.addEventListener("load", () => log("info", "document load event fired"), { once: true });
})();
