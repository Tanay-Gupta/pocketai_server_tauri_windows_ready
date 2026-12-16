import { DatabaseZap, KeyRound } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge, ErrorNote, Eyebrow, GlassPanel, PillButton, Row, Toggle, useToast } from "../components/ui";
import { api, errorText, type AppInfo, type MigrationReport } from "../lib/api";
import { useApp } from "../lib/store";
import type { ShellSettings } from "../lib/types";

export function SettingsPage({ onTheme }: { onTheme: (dark: boolean) => void }) {
  const { settings, refreshSettings, refresh } = useApp();
  const toast = useToast();
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [hfSet, setHfSet] = useState(false);
  const [token, setToken] = useState("");
  const [mig, setMig] = useState<MigrationReport | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.appInfo().then(setInfo).catch(() => {}); api.hfTokenStatus().then(setHfSet).catch(() => {}); }, []);
  if (!settings) return null;
  const sh = settings.shell;
  const save = async (v: ShellSettings) => { try { await api.setShell(v); await refreshSettings(); onTheme(v.darkMode); } catch (e) { toast(errorText(e), "bad"); } };

  return (
    <div className="max-w-3xl space-y-5">
      <div><h1 className="text-[32px] font-semibold tracking-[-1px]">Settings</h1></div>
      <GlassPanel className="p-6">
        <Eyebrow>App</Eyebrow>
        <Row title="Dark appearance"><Toggle label="Dark appearance" checked={sh.darkMode} onChange={(v) => save({ ...sh, darkMode: v })} /></Row>
        <Row title="Minimize to tray on close" hint="Keeps the local API running"><Toggle label="Minimize to tray" checked={sh.minimizeToTray} onChange={(v) => save({ ...sh, minimizeToTray: v })} /></Row>
        <Row title="Launch at Windows startup" hint="Starts minimized in the tray"><Toggle label="Launch at startup" checked={settings.launchAtStartup} onChange={(v) => save({ ...sh, launchAtStartup: v })} /></Row>
        <Row title="Restore last model on launch"><Toggle label="Restore model" checked={sh.restoreOnLaunch} onChange={(v) => save({ ...sh, restoreOnLaunch: v })} /></Row>
        <Row title="Start local API on launch"><Toggle label="Start API" checked={settings.server.startOnLaunch} onChange={async (v) => { await api.setServer({ ...settings.server, startOnLaunch: v }); refreshSettings(); }} /></Row>
      </GlassPanel>

      <GlassPanel className="p-6">
        <Eyebrow>Hugging Face</Eyebrow>
        <Row title="Access token" hint={hfSet ? "Stored in Windows Credential Manager. Used only for huggingface.co requests." : "Needed for gated or private repositories."}>
          {hfSet ? <div className="flex items-center gap-2"><Badge tone="ok"><KeyRound className="h-3 w-3" /> Set</Badge><PillButton variant="ghost" onClick={async () => { await api.hfTokenSet(null); setHfSet(false); }}>Remove</PillButton></div> : (
            <div className="flex gap-2"><input aria-label="Hugging Face token" type="password" className="input w-64 font-mono" placeholder="hf_…" value={token} onChange={(e) => setToken(e.target.value)} />
              <PillButton disabled={!token} onClick={async () => { try { await api.hfTokenSet(token); setHfSet(true); setToken(""); toast("Token saved"); } catch (e) { toast(errorText(e), "bad"); } }}>Save</PillButton></div>
          )}
        </Row>
      </GlassPanel>

      <GlassPanel className="p-6">
        <Eyebrow>Import from the previous PocketAI app</Eyebrow>
        <p className="mt-2 text-[13px] text-muted">Copies your chats and memories and links already-downloaded GGUF models in place — nothing is re-downloaded and the old app's files are never modified.</p>
        <div className="mt-3"><PillButton icon={<DatabaseZap className="h-4 w-4" />} onClick={async () => { setErr(null); try { const r = await api.migrate(); setMig(r); refresh(); } catch (e) { setErr(errorText(e)); } }}>Import now</PillButton></div>
        {mig && (
          <div className="mt-3 text-[12.5px] text-muted">
            {!mig.source_found ? "No previous PocketAI data found on this PC." : mig.already_done ? "Already imported." : (
              <>Imported {mig.conversations} chats, {mig.messages} messages, {mig.memories} memories; linked {mig.models_linked.length} models
                {mig.models_dir ? <> from <span className="font-mono" data-selectable>{mig.models_dir}</span>{mig.models_dir_custom ? " (custom folder)" : ""}</> : null}.
                {(mig.models_already_present?.length ?? 0) > 0 && <div>{mig.models_already_present!.length} already registered — left unchanged.</div>}
                {mig.restart_required && <div className="text-amber">The models folder changed. Restart PocketAI Server to use it.</div>}
                {mig.pending && <div className="text-amber">Some items could not be imported yet. Fix the problem below and run the import again.</div>}
                {mig.warnings?.map((w) => <div key={w} className="text-amber">{w}</div>)}
                {mig.models_skipped.map(([id, why]) => <div key={id} className="text-amber">Skipped {id}: {why}</div>)}</>
            )}
          </div>
        )}
        {err && <div className="mt-3"><ErrorNote>{err}</ErrorNote></div>}
      </GlassPanel>

      {info && (
        <GlassPanel className="p-6 text-[12.5px] text-muted">
          <Eyebrow>About</Eyebrow>
          <div className="mt-2">PocketAI Server for Windows {info.version} · by miraiDyo</div>
          <div>Build: {info.buildFeatures.join(", ") || "no native runtimes"}</div>
          <div className="font-mono" data-selectable>Data: {info.dataDir}</div>
          <div className="font-mono" data-selectable>Models: {info.modelsDir}</div>
          {info.startupNotices?.map((n) => <div key={n} className="text-amber">{n}</div>)}
        </GlassPanel>
      )}
    </div>
  );
}
