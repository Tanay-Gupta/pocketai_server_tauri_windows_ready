import { Copy, ExternalLink, Power, RefreshCw, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import { Dialog, Eyebrow, GlassPanel, PillButton, Row, Toggle, useToast } from "../components/ui";
import { api, errorText, type DeviceSetupStatus, type ServerStatus, type WorkerState } from "../lib/api";
import { DEFAULT_SERVER_ADDRESS } from "../lib/constants";
import { useApp } from "../lib/store";

function maskId(value: string | null | undefined) {
  if (!value) return null;
  return value.length < 10 ? "••••••" : `${value.slice(0, 4)}…${value.slice(-4)}`;
}

function workerMessage(configured: boolean, worker: WorkerState | null) {
  if (!configured) return { title: "Device Setup Required", detail: "An administrator needs to provision this installation.", tone: "text-muted" };
  switch (worker?.status ?? "disconnected") {
    case "connecting": return { title: "Connecting to Pocket AI", detail: "Opening the authenticated gateway connection.", tone: "text-amber" };
    case "connected": return { title: "Connected — Waiting for model", detail: "Load a text generation model to make this device available for inference.", tone: "text-amber" };
    case "readiness_pending": return { title: "Registering model readiness", detail: `Waiting for the gateway to acknowledge ${worker?.advertised_model ?? "the active model"}.`, tone: "text-amber" };
    case "ready": return { title: "Server Online", detail: `${worker?.advertised_model ?? "Model"} is ready for requests through the gateway.`, tone: "text-accent-light" };
    case "reconnecting": return { title: "Reconnecting", detail: `Connection interrupted. Retry ${worker?.reconnect_attempts ?? 0}.`, tone: "text-amber" };
    case "repair_required": return { title: "Device authentication failed", detail: "The saved device credential was rejected. Administrator provisioning is required.", tone: "text-danger" };
    case "stopping": return { title: "Stopping Server", detail: "Waiting for the worker connection to close.", tone: "text-amber" };
    case "error": return { title: "Connection Error", detail: worker?.last_error ?? "The gateway connection could not be established.", tone: "text-danger" };
    default: return { title: "Server Stopped", detail: "This device is configured and ready to connect when you start the server.", tone: "text-muted" };
  }
}

export function ServerPage({ onOpenModels }: { onOpenModels: () => void }) {
  const { loaded } = useApp();
  const toast = useToast();
  const [setup, setSetup] = useState<DeviceSetupStatus | null>(null);
  const [worker, setWorker] = useState<WorkerState | null>(null);
  const [local, setLocal] = useState<ServerStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [setupStage, setSetupStage] = useState<string | null>(null);
  const [pairingOpen, setPairingOpen] = useState(false);
  const [developerKey, setDeveloperKey] = useState<string | null>(null);
  const [showDeveloperKey, setShowDeveloperKey] = useState(false);
  // Never infer the active model from the installed-model registry or from an
  // arbitrary loaded model. The engine's explicit active ID is authoritative.
  const active = loaded.active ? loaded.models.find((m) => m.id === loaded.active) : undefined;
  const modelLabel = active?.id ?? (loaded.models.length === 0 ? "No model loaded" : "No model selected");

  async function refreshGateway() {
    const [device, state] = await Promise.all([api.deviceSetupStatus(), api.workerStatus()]);
    setSetup(device);
    setWorker(state);
  }
  async function refreshLocal() {
    try { setLocal(await api.serverStatus()); } catch { /* local API is an optional advanced service */ }
  }

  useEffect(() => {
    void refreshGateway().catch((e) => setErr(errorText(e)));
    void refreshLocal();
    const timer = setInterval(() => {
      void refreshGateway().catch((e) => setErr(errorText(e)));
      void refreshLocal();
    }, 1500);
    return () => clearInterval(timer);
  }, []);

  const configured = setup?.deviceConfigured ?? false;
  const status = workerMessage(configured, worker);
  const deviceId = maskId(worker?.device_id);
  const running = !!worker && !["disconnected", "repair_required", "error"].includes(worker.status);

  async function toggleWorker() {
    setBusy(true); setErr(null);
    try {
      if (running) await api.workerStop();
      else await api.workerStart();
      await refreshGateway();
    } catch (e) { setErr(errorText(e)); }
    finally { setBusy(false); }
  }

  async function checkSetup(): Promise<boolean> {
    setErr(null);
    try {
      await refreshGateway();
      toast("Device setup status refreshed");
      return (await api.deviceSetupStatus()).deviceConfigured;
    } catch (e) { setErr(errorText(e)); return false; }
  }

  async function getDeveloperKey() {
    if (developerKey) return developerKey;
    const key = await api.developerApiKey();
    setDeveloperKey(key);
    return key;
  }

  async function copyDeveloperKey() {
    try { await navigator.clipboard.writeText(await getDeveloperKey()); toast("Developer API key copied"); }
    catch (e) { toast(errorText(e), "bad"); }
  }

  async function copyApiConfiguration() {
    try {
      if (!active) throw new Error("Load and select a model before copying the API configuration.");
      const key = await getDeveloperKey();
      await navigator.clipboard.writeText(JSON.stringify({ baseURL: DEFAULT_SERVER_ADDRESS, apiKey: key, model: active.id }, null, 2));
      toast("API configuration copied");
    } catch (e) { toast(errorText(e), "bad"); }
  }

  async function provisionDevice() {
    setBusy(true); setErr(null); setSetupStage("Registering device...");
    try {
      await api.deviceSetupProvision(setSetupStage);
      await refreshGateway();
      setSetupStage("Device setup complete.");
      toast("Device configured");
    } catch (e) { setErr(errorText(e)); }
    finally { setBusy(false); }
  }

  async function clearTestingSetup() {
    const accepted = confirm("This clears local testing credentials only. It does not revoke the device or API key on the gateway. Ask an administrator to revoke them before re-provisioning if they may still be active.");
    if (!accepted) return;
    try {
      if (running) await api.workerStop();
      await api.deviceSetupClear();
      setDeveloperKey(null); setShowDeveloperKey(false); setSetupStage(null);
      await refreshGateway(); toast("Local testing setup cleared");
    }
    catch (e) { setErr(errorText(e)); }
  }

  async function toggleDeveloperKey() {
    if (showDeveloperKey) {
      setShowDeveloperKey(false);
      setDeveloperKey(null);
      return;
    }
    try { await getDeveloperKey(); setShowDeveloperKey(true); }
    catch (e) { toast(errorText(e), "bad"); }
  }

  async function updateLocal(next: ServerStatus["settings"]) {
    try {
      await api.setServer(next);
      await refreshLocal();
      toast("Local API setting saved");
    } catch (e) {
      toast(errorText(e), "bad");
      await refreshLocal();
    }
  }

  return (
    <div className="space-y-5">
      <section className="relative overflow-hidden rounded-[24px] border border-white/10 bg-[#050606]">
        <img src="/hero_billboard.png" alt="" className="absolute inset-0 h-full w-full object-cover object-right opacity-60" draggable={false} />
        <div className="absolute inset-0 bg-gradient-to-r from-hero via-[#060707e8] to-[#06070755]" />
        <div className="relative max-w-[760px] px-9 py-8">
          <Eyebrow>Gateway Hosting</Eyebrow>
          {setup?.internalTestingProvisioning && <div className="mt-3 inline-flex rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-amber-200">Internal testing build · private use only</div>}
          <div className="mt-4 flex items-center gap-3">
            <span className={`h-2.5 w-2.5 rounded-full ${worker?.status === "ready" ? "bg-accent-light" : worker?.status === "error" || worker?.status === "repair_required" ? "bg-danger" : "bg-white/30"}`} />
            <h1 className="text-[32px] font-semibold tracking-[-1px]">{status.title}</h1>
          </div>
          <p className={`mt-2 max-w-[620px] text-[14px] leading-6 ${err || setup?.setupError ? "text-danger" : status.tone}`}>{err ?? setupStage ?? setup?.setupError ?? status.detail}</p>
          <div className="mt-5 flex flex-wrap items-center gap-3">
            {configured && <PillButton variant="primary" busy={busy} onClick={toggleWorker} icon={<Power className="h-4 w-4" />}>
              {running ? "Stop Server" : worker?.status === "repair_required" || worker?.status === "error" ? "Retry Connection" : "Start Server"}
            </PillButton>}
            {!configured && (setup?.internalTestingProvisioning
              ? <PillButton variant="primary" busy={busy} onClick={() => void provisionDevice()} icon={<ShieldCheck className="h-4 w-4" />}>Set Up Device</PillButton>
              : <PillButton variant="primary" onClick={() => setPairingOpen(true)} icon={<ShieldCheck className="h-4 w-4" />}>Start Pairing</PillButton>)}
            {setup?.internalTestingProvisioning && (setup.provisioningPending || setup.deviceConfigured) && <PillButton variant="ghost" onClick={() => void clearTestingSetup()}>Re-provision device</PillButton>}
            <PillButton onClick={() => { void checkSetup(); }} icon={<RefreshCw className="h-4 w-4" />}>Check device setup</PillButton>
            {worker?.status === "ready" && worker.advertised_model && <span className="rounded-full border border-white/10 px-3 py-2 font-mono text-[12px] text-muted">{worker.advertised_model}</span>}
          </div>
        </div>
        <div className="relative grid gap-4 border-t border-white/10 px-9 py-5 sm:grid-cols-3">
          <div><div className="text-[11px] uppercase tracking-[0.08em] text-subtle">Device setup</div><div className="mt-1 text-[13px] font-medium">{configured ? "Device configured" : "Not configured"}</div></div>
          <div><div className="text-[11px] uppercase tracking-[0.08em] text-subtle">Model</div><div className="mt-1 truncate text-[13px] font-medium">{modelLabel}</div></div>
          <div><div className="text-[11px] uppercase tracking-[0.08em] text-subtle">Device identifier</div><div className="mt-1 font-mono text-[13px] font-medium">{deviceId ?? (setup?.deviceId ? maskId(setup.deviceId) : configured ? "Shown after connection" : "—")}</div></div>
        </div>
      </section>

      {worker?.status === "connected" && !active && (
        <GlassPanel className="p-5">
          <div className="flex items-center justify-between gap-4">
            <div><Eyebrow>Model status</Eyebrow><p className="mt-1 text-[13px] text-muted">The gateway connection is active. Load a text generation model before requests can be served.</p></div>
            <PillButton onClick={onOpenModels}>Open Models</PillButton>
          </div>
        </GlassPanel>
      )}

      <GlassPanel className="p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div><Eyebrow>Developer Access</Eyebrow><p className="mt-1 text-[13px] text-muted">Use the OpenAI-compatible gateway with the developer API key stored for this device.</p></div>
          {setup?.developerApiKeyAvailable && <div className="flex gap-2">
            <PillButton onClick={() => void toggleDeveloperKey()}>{showDeveloperKey ? "Mask key" : "Show key"}</PillButton>
            <PillButton onClick={() => void copyDeveloperKey()} icon={<Copy className="h-4 w-4" />}>Copy API Key</PillButton>
            <PillButton variant="primary" onClick={() => void copyApiConfiguration()} icon={<Copy className="h-4 w-4" />}>Copy API Configuration</PillButton>
          </div>}
        </div>
        <div className="mt-5 grid gap-4 md:grid-cols-2">
          <div><div className="text-[11px] uppercase tracking-[0.08em] text-subtle">API Base URL</div><div className="mt-1 flex items-center gap-2 font-mono text-[13px] text-ink">{DEFAULT_SERVER_ADDRESS}<button type="button" aria-label="Copy API Base URL" className="text-muted hover:text-ink" onClick={() => navigator.clipboard.writeText(DEFAULT_SERVER_ADDRESS).then(() => toast("API Base URL copied"))}><Copy className="h-3.5 w-3.5" /></button></div></div>
          <div><div className="text-[11px] uppercase tracking-[0.08em] text-subtle">Developer API key</div><div className="mt-1 font-mono text-[13px] text-ink">{setup?.developerApiKeyAvailable ? showDeveloperKey && developerKey ? developerKey : developerKey ? `pn_sk_••••••${developerKey.slice(-4)}` : "pn_sk_••••••••••••" : "Not provisioned"}</div></div>
        </div>
        {!setup?.developerApiKeyAvailable && <p className="mt-4 text-[12.5px] text-muted">{setup?.internalTestingProvisioning ? "Device setup creates and stores the testing API key automatically." : "An administrator can provision a developer key with the device setup utility. This key is separate from the device credential."}</p>}
        <div className="mt-4 flex items-center gap-2 text-[12px] text-muted"><ExternalLink className="h-3.5 w-3.5" />Non-streaming chat completions are supported by the gateway.</div>
      </GlassPanel>

      <details className="group rounded-[20px] border border-white/10 bg-white/[0.025]">
        <summary className="cursor-pointer list-none px-6 py-4 text-[13px] font-semibold text-muted marker:hidden">Advanced · Local API</summary>
        <div className="border-t border-white/10 p-6">
          <p className="mb-4 text-[12.5px] text-muted">This separate local HTTP listener serves requests from this PC or LAN. It does not control the remote gateway connection above.</p>
          {local && <>
            <Row title="Local API server" hint={local.running ? `Listening at ${local.address}` : "Stopped"}>
              <PillButton variant={local.running ? "secondary" : "primary"} onClick={async () => { try { local.running ? await api.serverStop() : await api.serverStart(); await refreshLocal(); } catch (e) { toast(errorText(e), "bad"); } }} icon={<Power className="h-4 w-4" />}>{local.running ? "Stop" : "Start"}</PillButton>
            </Row>
            <Row title="LAN access" hint={local.settings.lanEnabled ? `Reachable at ${local.lanAddresses.join(", ") || "no LAN address"}` : "Only this PC (127.0.0.1)"}>
              <Toggle label="LAN access" checked={local.settings.lanEnabled} onChange={(v) => void updateLocal({ ...local.settings, lanEnabled: v })} />
            </Row>
            <Row title="CORS" hint="Allow browser apps to call the local API">
              <Toggle label="CORS" checked={local.settings.corsEnabled} onChange={(v) => void updateLocal({ ...local.settings, corsEnabled: v })} />
            </Row>
            <Row title="Require access key" hint="Controls authentication for this local API only">
              <Toggle label="Require access key" checked={local.settings.requireAccessKey} onChange={(v) => void updateLocal({ ...local.settings, requireAccessKey: v })} />
            </Row>
            {local.accessKey && <Row title="Local access key" hint="Stored in Windows Credential Manager">
              <div className="flex gap-2"><PillButton variant="ghost" onClick={() => void navigator.clipboard.writeText(local.accessKey!).then(() => toast("Local access key copied"))} icon={<Copy className="h-3.5 w-3.5" />}>Copy</PillButton><PillButton variant="ghost" onClick={async () => { try { await api.rotateKey(); await refreshLocal(); toast("New local access key created"); } catch (e) { toast(errorText(e), "bad"); } }} icon={<RefreshCw className="h-3.5 w-3.5" />}>Rotate</PillButton></div>
            </Row>}
            {local.settings.lanEnabled && <Row title="Windows Firewall" hint={local.firewallRule ? "Inbound rule present" : "No inbound rule for the local LAN API"}>
              <PillButton onClick={async () => { try { await api.setFirewall(!local.firewallRule); await refreshLocal(); } catch (e) { toast(errorText(e), "bad"); } }} icon={<ShieldCheck className="h-4 w-4" />}>{local.firewallRule ? "Remove rule" : "Allow"}</PillButton>
            </Row>}
          </>}
        </div>
      </details>

      <Dialog open={pairingOpen} onClose={() => setPairingOpen(false)} title="Administrator-assisted device setup">
        <p className="text-[13px] leading-6 text-muted">This backend has no public self-service pairing endpoint. This screen guides a local setup only; it does not create or cancel a backend pairing session.</p>
        <ol className="mt-4 list-decimal space-y-2 pl-5 text-[13px] leading-6 text-muted">
          <li>Ask your administrator to run <code>scripts/provision-device.ps1</code> on this Windows account.</li>
          <li>The script uses the backend’s existing admin routes and stores the <code>pn_dev_</code> device credential and <code>pn_sk_</code> developer key separately in Windows Credential Manager.</li>
          <li>If the administrator already issued both credentials, the script can import them with masked prompts using <code>-ImportExisting</code>.</li>
          <li>Return here and choose <strong>Check device setup</strong>. Start Server becomes available when the native credential store detects the device token.</li>
        </ol>
        <div className="mt-5 flex justify-end gap-2"><PillButton onClick={() => setPairingOpen(false)}>Stop Pairing</PillButton><PillButton variant="primary" onClick={async () => { if (await checkSetup()) setPairingOpen(false); }}>Check setup</PillButton></div>
      </Dialog>
    </div>
  );
}
