import { Copy, Power, RefreshCw, ShieldCheck } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, errorText, type ServerStatus } from "../lib/api";
import { DEFAULT_SERVER_ADDRESS } from "../lib/constants";
import { backendLabel, runtimeLabel, taskLabel } from "../lib/format";
import { useApp } from "../lib/store";
import type { RequestLog } from "../lib/types";
import { Badge, Eyebrow, GlassPanel, PillButton, Row, Stat, Toggle, useToast } from "../components/ui";

export function ServerPage() {
  const { loaded } = useApp();
  const toast = useToast();
  const [st, setSt] = useState<ServerStatus | null>(null);
  const [address, setAddress] = useState(DEFAULT_SERVER_ADDRESS);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [log, setLog] = useState<RequestLog[]>([]);

  const reload = () => { api.serverStatus().then(setSt).catch(() => {}); };
  useEffect(() => {
    reload();
    api.appInfo().then((i) => i.serverAddress && setAddress(i.serverAddress)).catch(() => {});
    api.serverLog((l) => setLog((x) => [...x.slice(-199), l])).catch(() => {});
    const t = setInterval(reload, 2500);
    return () => clearInterval(t);
  }, []);

  const active = loaded.models.find((m) => m.id === loaded.active) ?? loaded.models[0];
  const online = !!st?.running;
  const statusColor = online ? "#6EE7A8" : "#71717A";
  const chart = useMemo(() => log.filter((l) => l.path.includes("chat")).slice(-40).map((l, i) => ({ i, ms: l.millis })), [log]);

  async function toggle() {
    setBusy(true); setErr(null);
    try { online ? await api.serverStop() : await api.serverStart(); reload(); } catch (e) { setErr(errorText(e)); } finally { setBusy(false); }
  }
  const copy = (t: string, what: string) => { navigator.clipboard.writeText(t); toast(`${what} copied`); };

  return (
    <div className="space-y-5">
      {/* Hero — port of server_page.dart billboard */}
      <section className="relative min-h-[340px] overflow-hidden rounded-[24px] border border-white/10 bg-[#050606]">
        <img src="/hero_billboard.png" alt="" className="absolute inset-0 h-full w-full object-cover object-right opacity-90" draggable={false} />
        <div className="absolute inset-0 bg-gradient-to-r from-hero via-[#060707d9] to-transparent" />
        <div className="absolute inset-0 bg-gradient-to-t from-hero to-transparent to-55%" />
        <div className="relative max-w-[680px] px-10 pb-7 pt-10">
          <div className="flex items-center gap-2.5">
            <span className="h-2 w-2 rounded-full" style={{ background: statusColor }} />
            <span className="eyebrow" style={{ color: statusColor }}>{online ? "Online" : "Offline"}</span>
            <span className="eyebrow text-[#52525B]">/</span>
            <span className="truncate text-[11px] font-medium uppercase tracking-[0.08em] text-[#A1A1AA]">
              {active ? `${runtimeLabel[active.runtime]} · ${backendLabel[active.report.selected_backend]}${active.report.fell_back_to_cpu ? " (CPU fallback)" : ""}` : "No model loaded"}
            </span>
          </div>
          <h1 className="mt-5 text-[48px] font-semibold leading-[1.06] tracking-[-1.7px] text-white">{active?.id ?? "No model loaded"}</h1>
          <p className="mt-2.5 text-[15px] leading-[1.55] text-[#A1A1AA]">
            {err ?? "OpenAI-compatible endpoint running locally on your Windows PC. No rate limits. No per-token bills."}
          </p>
          <div className="mt-5 flex flex-wrap items-center gap-3">
            <PillButton variant="primary" busy={busy} onClick={toggle} icon={<Power className="h-4 w-4" />}>{online ? "Stop Server" : "Start Server"}</PillButton>
            <PillButton onClick={() => copy(address, "Server address")} icon={<Copy className="h-4 w-4" />}><span className="font-mono text-[12.5px]">{address}</span></PillButton>
            {active && <div className="flex gap-1.5">{active.tasks.map((t) => <Badge key={t}>{taskLabel[t]}</Badge>)}</div>}
          </div>
        </div>
        <div className="relative grid grid-cols-4 gap-6 border-t border-white/10 px-10 py-5">
          <Stat label="Requests" value={active?.requests ?? 0} />
          <Stat label="Tokens out" value={(active?.tokens_out ?? 0).toLocaleString()} />
          <Stat label="Context" value={active?.context_length?.toLocaleString() ?? "—"} />
          <Stat label="Load time" value={active ? `${(active.report.load_millis / 1000).toFixed(1)} s` : "—"} sub={active?.report.device_name} />
        </div>
      </section>

      <div className="grid gap-5 lg:grid-cols-[1.25fr_1fr]">
        <GlassPanel className="p-6">
          <Eyebrow>Connection details</Eyebrow>
          <div className="mt-4">
            <label className="block text-[14px] font-semibold" htmlFor="server-address">Server address (Base URL)</label>
            <p className="mt-1 text-[12.5px] text-muted">Enter this when an app asks for a Base URL, Server URL or API URL.</p>
            <div className="relative mt-1">
              <input id="server-address" readOnly value={address} onFocus={(e) => e.currentTarget.select()} className="input w-full pr-11 font-mono text-[13px]" data-selectable />
              <button type="button" aria-label="Copy server address" title="Copy" onClick={() => copy(address, "Server address")}
                className="no-drag absolute right-1.5 top-1/2 grid h-8 w-8 -translate-y-1/2 place-items-center rounded-lg text-muted transition hover:bg-white/10 hover:text-ink">
                <Copy className="h-4 w-4" />
              </button>
            </div>
          </div>
        </GlassPanel>

        <GlassPanel className="p-6">
          <Eyebrow>Local API</Eyebrow>
          {st && (
            <div className="mt-2">
              <Row title="LAN access" hint={st.settings.lanEnabled ? `Reachable at ${st.lanAddresses.join(", ") || "no LAN address"}` : "Only this PC (127.0.0.1)"}>
                <Toggle label="LAN access" checked={st.settings.lanEnabled} onChange={async (v) => { await api.setServer({ ...st.settings, lanEnabled: v }); reload(); }} />
              </Row>
              <Row title="CORS" hint="Allow browser apps to call the API"><Toggle label="CORS" checked={st.settings.corsEnabled} onChange={async (v) => { await api.setServer({ ...st.settings, corsEnabled: v }); reload(); }} /></Row>
              <Row title="Require access key" hint="Recommended, especially with LAN on"><Toggle label="Require access key" checked={st.settings.requireAccessKey} onChange={async (v) => { await api.setServer({ ...st.settings, requireAccessKey: v }); reload(); }} /></Row>
              {st.accessKey && (
                <Row title="Local access key" hint="Used by apps on this PC or LAN that call the local API">
                  <div className="flex items-center gap-1.5">
                    <PillButton variant="ghost" onClick={() => copy(st.accessKey!, "Access key")} icon={<Copy className="h-3.5 w-3.5" />}>Copy</PillButton>
                    <PillButton variant="ghost" onClick={async () => { await api.rotateKey(); reload(); toast("New access key created"); }} icon={<RefreshCw className="h-3.5 w-3.5" />}>Rotate</PillButton>
                  </div>
                </Row>
              )}
              <Row title="Windows Firewall" hint={st.firewallRule ? "Inbound rule present (private/domain networks)" : "No inbound rule — LAN devices may be blocked"}>
                <PillButton onClick={async () => { try { await api.setFirewall(!st.firewallRule); reload(); } catch (e) { toast(errorText(e), "bad"); } }} icon={<ShieldCheck className="h-4 w-4" />}>{st.firewallRule ? "Remove rule" : "Allow"}</PillButton>
              </Row>
            </div>
          )}
        </GlassPanel>
      </div>

      <div className="grid gap-5">
        <GlassPanel className="p-6">
          <Eyebrow>Chat latency (last 40 requests)</Eyebrow>
          <div className="mt-3 h-40">
            {chart.length ? (
              <ResponsiveContainer>
                <AreaChart data={chart}>
                  <defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#6EE7A8" stopOpacity={0.35} /><stop offset="100%" stopColor="#6EE7A8" stopOpacity={0} /></linearGradient></defs>
                  <XAxis dataKey="i" hide /><YAxis width={40} tick={{ fill: "#71717A", fontSize: 11 }} unit="ms" />
                  <Tooltip contentStyle={{ background: "#1C1C1F", border: "none", borderRadius: 10, fontSize: 12 }} />
                  <Area dataKey="ms" stroke="#6EE7A8" fill="url(#g)" strokeWidth={2} isAnimationActive={false} />
                </AreaChart>
              </ResponsiveContainer>
            ) : <div className="grid h-full place-items-center text-[12.5px] text-subtle">No chat requests yet.</div>}
          </div>
          <div className="mt-3 max-h-40 space-y-1 overflow-auto font-mono text-[11.5px] text-muted" data-selectable>
            {log.slice().reverse().slice(0, 30).map((l, i) => <div key={i} className="flex gap-3"><span className="text-subtle">{l.at.slice(11, 19)}</span><span>{l.method}</span><span className="flex-1 truncate">{l.path}</span><span className={l.status < 400 ? "text-accent-light" : "text-danger"}>{l.status}</span><span>{l.millis}ms</span></div>)}
          </div>
        </GlassPanel>
      </div>
    </div>
  );
}
