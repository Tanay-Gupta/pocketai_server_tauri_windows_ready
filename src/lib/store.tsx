import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, type SettingsBundle } from "./api";
import type { HardwareProfile, HostedInfo, JobSnapshot, ModelView, RuntimeCapabilities } from "./types";

interface AppData {
  hardware: HardwareProfile | null;
  runtimes: RuntimeCapabilities[];
  models: ModelView[];
  loaded: { active: string | null; models: HostedInfo[] };
  downloads: JobSnapshot[];
  settings: SettingsBundle | null;
  refresh: () => Promise<void>;
  refreshSettings: () => Promise<void>;
}

const Ctx = createContext<AppData | null>(null);
export const useApp = () => { const c = useContext(Ctx); if (!c) throw new Error("AppProvider missing"); return c; };

export function AppProvider({ children }: { children: ReactNode }) {
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [runtimes, setRuntimes] = useState<RuntimeCapabilities[]>([]);
  const [models, setModels] = useState<ModelView[]>([]);
  const [loaded, setLoaded] = useState<AppData["loaded"]>({ active: null, models: [] });
  const [downloads, setDownloads] = useState<JobSnapshot[]>([]);
  const [settings, setSettings] = useState<SettingsBundle | null>(null);

  const refresh = useCallback(async () => {
    const [m, l] = await Promise.all([api.models().catch(() => []), api.loaded().catch(() => ({ active: null, models: [] }))]);
    setModels(m); setLoaded(l);
  }, []);
  const refreshSettings = useCallback(async () => { setSettings(await api.settings().catch(() => null)); }, []);

  useEffect(() => {
    api.hardware().then(setHardware).catch(() => {});
    api.runtimes().then(setRuntimes).catch(() => {});
    refresh(); refreshSettings();
    let prevActive = 0;
    const t = setInterval(async () => {
      const d = await api.downloads().catch(() => []);
      setDownloads(d);
      const active = d.filter((x) => x.state === "running" || x.state === "verifying").length;
      if (active < prevActive) refresh(); // a job finished → reload registry
      prevActive = active;
    }, 600);
    const l = setInterval(() => api.loaded().then(setLoaded).catch(() => {}), 3000);
    return () => { clearInterval(t); clearInterval(l); };
  }, [refresh, refreshSettings]);

  return <Ctx.Provider value={{ hardware, runtimes, models, loaded, downloads, settings, refresh, refreshSettings }}>{children}</Ctx.Provider>;
}
