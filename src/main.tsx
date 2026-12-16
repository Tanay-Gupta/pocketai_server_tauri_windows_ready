import React, { Component, type ErrorInfo, type ReactNode } from "react";
import ReactDOM from "react-dom/client";
import { connectStartupDiagnostics, logStartup, logStartupError } from "./lib/diagnostics";
import App from "./App";
import "./styles/index.css";

class StartupBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) { return { error }; }

  componentDidCatch(error: Error, info: ErrorInfo) {
    logStartup("React render failed", { error: error.stack || error.message, componentStack: info.componentStack }, "error");
  }

  render() {
    if (this.state.error) {
      return <main role="alert" style={{ position: "fixed", inset: 0, overflow: "auto", padding: 48, background: "#111114", color: "#f5f5f7", font: "14px/1.6 system-ui, sans-serif" }}>
        <h1 style={{ fontSize: 24 }}>PocketAI Server could not render</h1>
        <p>The interface encountered a startup error. Details were saved to the application log.</p>
        <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere", color: "#fca5a5" }}>{this.state.error.stack || this.state.error.message}</pre>
        <p>Log: %LOCALAPPDATA%\app.pocketaiserver.windows\logs\pocketai.log</p>
      </main>;
    }
    return this.props.children;
  }
}

connectStartupDiagnostics();
logStartup("React root initialization started");
try {
  const element = document.getElementById("root");
  if (!element) throw new Error("Required #root element is missing from index.html");
  ReactDOM.createRoot(element).render(<StartupBoundary><React.StrictMode><App /></React.StrictMode></StartupBoundary>);
  logStartup("React root render scheduled");
} catch (error) {
  logStartupError("React root initialization failed.", error);
}
