import clsx from "clsx";
import { FolderOpen, HardDrive, Layers, Pause, Play, Plus, Trash2, X, Zap } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ImportDialog } from "../components/ImportDialog";
import { Badge, Empty, ErrorNote, Eyebrow, GlassPanel, Meter, PillButton, useToast } from "../components/ui";
import { api, errorText, type DefaultCatalogItem } from "../lib/api";
import { logStartup } from "../lib/diagnostics";
import { backendLabel, bytes, duration, fitLabel, formatLabel, runtimeLabel, statusMeta, taskLabel } from "../lib/format";
import { useApp } from "../lib/store";
import type { ModelTask, ModelView, RuntimeId } from "../lib/types";

type Filter = { task: ModelTask | "all"; format: string; runtime: RuntimeId | "all"; fit: "all" | "fits"; q: string };

export function ModelsPage({ importOpen, setImportOpen }: { importOpen: boolean; setImportOpen: (v: boolean) => void }) {
  const { models, downloads, refresh } = useApp();
  const [f, setF] = useState<Filter>({ task: "all", format: "all", runtime: "all", fit: "all", q: "" });
  const [category, setCategory] = useState<"all" | "general" | "coding" | "reasoning">("all");
  const [catalog, setCatalog] = useState<DefaultCatalogItem[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [catalogLoaded, setCatalogLoaded] = useState(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const catalogRequest = useRef(0);
  const toast = useToast();

  const loadCatalog = useCallback(async () => {
    const requestId = ++catalogRequest.current;
    let timeoutId: number | undefined;
    setCatalogLoading(true);
    setCatalogError(null);
    logStartup("default model catalogue request started");
    try {
      const timeout = new Promise<DefaultCatalogItem[]>((_, reject) => {
        timeoutId = window.setTimeout(() => reject(new Error("The model catalogue request timed out. Retry to try again.")), 15_000);
      });
      const items = await Promise.race([api.catalogModels(), timeout]);
      if (!Array.isArray(items) || items.length === 0) throw new Error("The bundled model catalogue returned no models.");
      if (requestId === catalogRequest.current) {
        setCatalog(items);
        setCatalogLoaded(true);
        logStartup("default model catalogue request completed", {
          models: items.length,
          artifacts: items.reduce((count, item) => count + item.catalog.artifacts.length, 0),
        });
      }
    } catch (error) {
      if (requestId === catalogRequest.current) {
        setCatalogError(errorText(error));
        logStartup("default model catalogue request failed", errorText(error), "error");
      }
    } finally {
      if (timeoutId !== undefined) window.clearTimeout(timeoutId);
      if (requestId === catalogRequest.current) setCatalogLoading(false);
    }
  }, []);

  useEffect(() => { void loadCatalog(); }, [loadCatalog]);

  const tasks = useMemo(() => Array.from(new Set(models.flatMap((m) => m.descriptor.tasks))), [models]);
  const formats = useMemo(() => Array.from(new Set(models.map((m) => formatLabel(m.descriptor.format)))), [models]);
  const shown = models.filter((m) => {
    const d = m.descriptor;
    if (f.task !== "all" && !d.tasks.includes(f.task)) return false;
    if (f.format !== "all" && formatLabel(d.format) !== f.format) return false;
    if (f.runtime !== "all" && m.routing.recommended !== f.runtime) return false;
    if (f.fit === "fits" && m.plan?.fit === "exceeds_memory") return false;
    if (f.q && !`${d.display_name} ${d.repository ?? ""} ${d.architecture.model_type ?? ""} ${d.architecture.quantization ?? ""}`.toLowerCase().includes(f.q.toLowerCase())) return false;
    return true;
  });
  const catalogShown = catalog.filter((entry) => {
    const d = entry.catalog;
    if (category !== "all" && d.category !== category) return false;
    if (f.q && !`${d.displayName} ${d.id} ${d.architecture} ${d.parameterCount} ${d.license}`.toLowerCase().includes(f.q.toLowerCase())) return false;
    return true;
  });
  const active = downloads.filter((d) => !["completed", "cancelled"].includes(d.state));

  async function pickLocal() {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const p = await open({ multiple: false, filters: [{ name: "GGUF model", extensions: ["gguf"] }] });
      if (typeof p === "string") { await api.importLocal(p); toast("Model added"); refresh(); }
    } catch (e) { toast(errorText(e), "bad"); }
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[32px] font-semibold tracking-[-1px]">Models</h1>
          <p className="mt-1 text-[14px] text-muted">GGUF, SafeTensors, ONNX, Diffusers and more — each matched to a runtime that can actually run it.</p>
        </div>
        <div className="flex gap-2">
          <PillButton onClick={pickLocal} icon={<FolderOpen className="h-4 w-4" />}>Add local GGUF</PillButton>
          <PillButton variant="primary" onClick={() => setImportOpen(true)} icon={<Plus className="h-4 w-4" />}>Import from Hugging Face</PillButton>
        </div>
      </div>

      {active.length > 0 && (
        <GlassPanel className="p-5">
          <Eyebrow>Downloads</Eyebrow>
          <div className="mt-3 space-y-4">
            {active.map((d) => (
              <div key={d.job_id} data-testid="download">
                <div className="flex items-center justify-between gap-3 text-[13px]">
                  <div className="min-w-0 truncate font-medium">{d.display_name}</div>
                  <div className="flex shrink-0 items-center gap-3 text-[12px] text-muted">
                    <span>{bytes(d.downloaded_bytes)} / {bytes(d.total_bytes)}</span>
                    {d.state === "running" && <span>{bytes(d.bytes_per_second)}/s · {duration(d.eta_seconds)}</span>}
                    <Badge tone={d.state === "failed" ? "bad" : d.state === "paused" ? "warn" : "neutral"}>{d.state}</Badge>
                    {d.state === "running" && <button type="button" aria-label="Pause" onClick={() => api.pause(d.job_id)} className="hover:text-ink"><Pause className="h-4 w-4" /></button>}
                    {(d.state === "paused" || d.state === "failed") && <button type="button" aria-label="Resume" onClick={() => api.resume(d.job_id)} className="hover:text-ink"><Play className="h-4 w-4" /></button>}
                    <button type="button" aria-label="Cancel" onClick={() => api.cancel(d.job_id)} className="hover:text-danger"><X className="h-4 w-4" /></button>
                  </div>
                </div>
                <div className="mt-2"><Meter value={d.downloaded_bytes} max={d.total_bytes} tone={d.state === "failed" ? "bad" : "ok"} /></div>
                <div className="mt-1 truncate text-[11.5px] text-subtle">{d.error ?? `${d.files_done}/${d.files_total} files${d.current_file ? ` · ${d.current_file}` : ""}`}</div>
              </div>
            ))}
          </div>
        </GlassPanel>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <input aria-label="Search models" className="input w-60" placeholder="Search catalogue and installed models" value={f.q} onChange={(e) => setF({ ...f, q: e.target.value })} />
        <select aria-label="Catalogue category" className="input" value={category} onChange={(e) => setCategory(e.target.value as typeof category)}>
          <option value="all">All categories</option><option value="general">General</option><option value="coding">Coding</option><option value="reasoning">Reasoning</option>
        </select>
        <select aria-label="Task filter" className="input" value={f.task} onChange={(e) => setF({ ...f, task: e.target.value as Filter["task"] })}>
          <option value="all">All tasks</option>{tasks.map((t) => <option key={t} value={t}>{taskLabel[t]}</option>)}
        </select>
        <select aria-label="Format filter" className="input" value={f.format} onChange={(e) => setF({ ...f, format: e.target.value })}>
          <option value="all">All formats</option>{formats.map((x) => <option key={x}>{x}</option>)}
        </select>
        <select aria-label="Runtime filter" className="input" value={f.runtime} onChange={(e) => setF({ ...f, runtime: e.target.value as Filter["runtime"] })}>
          <option value="all">All runtimes</option>{(Object.keys(runtimeLabel) as RuntimeId[]).map((r) => <option key={r} value={r}>{runtimeLabel[r]}</option>)}
        </select>
        <select aria-label="Hardware filter" className="input" value={f.fit} onChange={(e) => setF({ ...f, fit: e.target.value as Filter["fit"] })}>
          <option value="all">Any size</option><option value="fits">Fits this PC</option>
        </select>
      </div>

      <section className="space-y-3">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div><Eyebrow>Default Model Catalogue</Eyebrow><p className="mt-1 text-[12.5px] text-muted">{catalogLoaded ? `${catalog.length} models · ${catalog.reduce((n, x) => n + x.catalog.artifacts.length, 0)} artifacts` : catalogLoading ? "Loading model catalogue..." : "Catalogue not loaded"} · downloads use pinned revisions and SHA-256 verification.</p></div>
        </div>
        {catalogError ? <GlassPanel className="p-5" role="alert"><div className="flex flex-wrap items-center justify-between gap-3"><div><div className="font-semibold text-danger">Unable to load model catalogue</div><div className="mt-1 text-[12.5px] text-muted">{catalogError}</div></div><PillButton variant="primary" busy={catalogLoading} onClick={() => void loadCatalog()}>Retry</PillButton></div></GlassPanel>
          : catalogLoading && !catalogLoaded ? <GlassPanel className="p-5" role="status"><p className="text-[13px] text-muted">Loading model catalogue...</p></GlassPanel>
          : catalogShown.length > 0 ? <div className="grid gap-4 xl:grid-cols-2">{catalogShown.map((entry) => <CatalogCard key={entry.catalog.id} entry={entry} onChanged={() => { refresh(); void loadCatalog(); }} />)}</div>
          : catalogLoaded ? <GlassPanel><Empty icon={<Layers className="h-5 w-5" />} title="No matching catalogue models" body="Try another search or category." /></GlassPanel> : null}
      </section>

      <section className="space-y-3">
        <Eyebrow>Your installed models</Eyebrow>

      {models.length === 0 ? (
        <GlassPanel><Empty icon={<Layers className="h-5 w-5" />} title="No installed models yet" body="Download a supported model from the default catalogue above, or import a different Hugging Face repository." action={<PillButton variant="primary" onClick={() => setImportOpen(true)}>Import a model</PillButton>} /></GlassPanel>
      ) : (
        <div className="grid gap-4 xl:grid-cols-2">{shown.map((m) => <ModelCard key={m.descriptor.id} m={m} legacy={!catalog.some((item) => item.catalog.id === m.descriptor.id)} />)}</div>
      )}
      </section>
      <ImportDialog open={importOpen} onClose={() => setImportOpen(false)} onQueued={refresh} />
    </div>
  );
}

function CatalogCard({ entry, onChanged }: { entry: DefaultCatalogItem; onChanged: () => void }) {
  const toast = useToast();
  const d = entry.catalog;
  const [artifactId, setArtifactId] = useState(d.artifacts[0]?.id ?? "");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const artifact = d.artifacts.find((a) => a.id === artifactId) ?? d.artifacts[0];
  const candidate = entry.routing.candidates.find((c) => c.runtime === entry.routing.recommended) ?? entry.routing.candidates[0];
  const meta = statusMeta[candidate?.status ?? "unsupported"];
  const canRun = !!entry.routing.recommended;

  async function download() {
    if (!artifact) return;
    setBusy(true); setErr(null);
    try { await api.catalogDownload(d.id, artifact.id); toast(`Queued ${d.displayName} · ${artifact.quantization}`); onChanged(); }
    catch (e) { setErr(errorText(e)); }
    finally { setBusy(false); }
  }

  async function toggleLoad() {
    setBusy(true); setErr(null);
    try {
      if (entry.loaded) await api.unloadModel(d.id);
      else await api.loadModel(d.id);
      toast(entry.loaded ? "Model unloaded" : "Model loaded"); onChanged();
    } catch (e) { setErr(errorText(e)); }
    finally { setBusy(false); }
  }

  return (
    <GlassPanel className="p-5" data-testid="catalog-model-card">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0"><div className="flex flex-wrap items-center gap-2"><span className="truncate text-[15px] font-semibold">{d.displayName}</span>{entry.installed && <Badge tone="ok">Installed</Badge>}{entry.loaded && <Badge tone="ok"><Zap className="h-3 w-3" /> Loaded</Badge>}</div><div className="mt-1 text-[12px] text-subtle">{d.parameterCount} parameters · {d.contextLength.toLocaleString()} context · {d.license}</div></div>
        <Badge tone={canRun ? meta.tone : "bad"} title={candidate?.reasons.join(" ") ?? entry.routing.explanation}>{canRun ? meta.label : "Unsupported"}</Badge>
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5"><Badge>{d.category}</Badge><Badge>{d.architecture}</Badge><Badge>{d.artifacts.length} quantizations</Badge>{entry.plan && <Badge>{fitLabel[entry.plan.fit]}</Badge>}</div>
      <p className="mt-3 min-h-10 text-[12.5px] leading-5 text-muted">{canRun ? entry.routing.explanation : `This model cannot be loaded by the installed runtimes. ${entry.routing.explanation}`}</p>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <select aria-label={`${d.displayName} quantization`} className="input min-w-0 flex-1" value={artifact?.id ?? ""} disabled={entry.installed || busy} onChange={(e) => setArtifactId(e.target.value)}>
          {d.artifacts.map((a) => <option key={a.id} value={a.id}>{a.quantization} · {bytes(a.expectedSize)}</option>)}
        </select>
        {entry.installed ? <PillButton variant={entry.loaded ? "secondary" : "primary"} busy={busy} disabled={!entry.loaded && !canRun} onClick={toggleLoad}>{entry.loaded ? "Unload" : "Load"}</PillButton>
          : <PillButton variant="primary" busy={busy} disabled={!canRun || !artifact} onClick={download}>Download</PillButton>}
      </div>
      {entry.installed && <div className="mt-2 text-[11.5px] text-subtle">Delete this installed model below before selecting a different quantization.</div>}
      <div className="mt-2 text-[11.5px] text-subtle">{artifact?.source.repoId} · revision {artifact?.source.revision.slice(0, 8)}… · {artifact?.filename}</div>
      {err && <div className="mt-3"><ErrorNote>{err}</ErrorNote></div>}
    </GlassPanel>
  );
}

function ModelCard({ m, legacy }: { m: ModelView; legacy: boolean }) {
  const { refresh } = useApp();
  const toast = useToast();
  const d = m.descriptor;
  const [busy, setBusy] = useState<"load" | "del" | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const best = m.routing.candidates.find((c) => c.runtime === m.routing.recommended) ?? m.routing.candidates[0];
  const meta = statusMeta[best?.status ?? "unsupported"];

  async function load() {
    setBusy("load"); setErr(null);
    try {
      if (m.loaded) { await api.unloadModel(d.id); toast("Model unloaded"); }
      else { const r = await api.loadModel(d.id); toast(`Loaded on ${backendLabel[r.selected_backend]}${r.fell_back_to_cpu ? " (CPU fallback)" : ""}`); }
      refresh();
    } catch (e) { setErr(errorText(e)); } finally { setBusy(null); }
  }
  async function del() {
    if (!confirm(`Delete ${d.display_name}?${d.external ? " The file on disk is kept because it is outside PocketAI's store." : ""}`)) return;
    setBusy("del"); try { await api.deleteModel(d.id); refresh(); } catch (e) { setErr(errorText(e)); } finally { setBusy(null); }
  }

  return (
    <GlassPanel className={clsx("p-5", m.loaded && "ring-1 ring-accent-light/40")} data-testid="model-card">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2"><span className="truncate text-[15px] font-semibold">{d.display_name}</span>{legacy && <Badge tone="neutral">Legacy / imported</Badge>}{m.loaded && <Badge tone="ok"><Zap className="h-3 w-3" /> Loaded</Badge>}</div>
          <div className="mt-0.5 truncate text-[12px] text-subtle">{d.repository ?? (d.external ? "Local file" : "")}{d.revision ? ` @${d.revision.slice(0, 8)}` : ""}</div>
        </div>
        <Badge tone={meta.tone} title={best?.reasons.join(" ")}>{meta.label}</Badge>
      </div>
      <div className="mt-3 flex flex-wrap gap-1.5">
        <Badge>{formatLabel(d.format)}</Badge>
        {d.architecture.model_type && <Badge>{d.architecture.model_type}</Badge>}
        {d.architecture.quantization && <Badge>{d.architecture.quantization}</Badge>}
        {d.tasks.map((t) => <Badge key={t}>{taskLabel[t]}</Badge>)}
        <Badge><HardDrive className="h-3 w-3" /> {bytes(d.total_size)}</Badge>
        <Badge tone={d.integrity === "publisher_verified" ? "ok" : "neutral"} title={d.integrity === "locally_hashed" ? "Hashed locally; the publisher provided no checksum" : undefined}>{d.integrity.replace("_", " ")}</Badge>
      </div>
      <div className="mt-3 text-[12.5px] text-muted">
        <span className="text-ink">{m.routing.recommended ? runtimeLabel[m.routing.recommended] : "No runtime"}</span> — {m.routing.explanation}
      </div>
      {m.plan && (
        <div className="mt-2 text-[12px] text-muted">{fitLabel[m.plan.fit]} · ~{bytes(m.plan.ram_bytes)} RAM{m.plan.vram_bytes ? ` · ~${bytes(m.plan.vram_bytes)} VRAM` : ""}{m.plan.gpu_layers ? ` · ${m.plan.gpu_layers}/${m.plan.block_count} layers on GPU` : ""}</div>
      )}
      {err && <div className="mt-3"><ErrorNote>{err}</ErrorNote></div>}
      <div className="mt-4 flex gap-2">
        <PillButton variant={m.loaded ? "secondary" : "primary"} busy={busy === "load"} disabled={!m.routing.recommended && !m.loaded} onClick={load}>{m.loaded ? "Unload" : "Load"}</PillButton>
        <PillButton variant="ghost" busy={busy === "del"} onClick={del} icon={<Trash2 className="h-4 w-4" />}>Delete</PillButton>
      </div>
    </GlassPanel>
  );
}
