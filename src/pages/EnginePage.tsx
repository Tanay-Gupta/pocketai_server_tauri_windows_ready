import { CheckCircle, Circle, Cpu, Download, MonitorCog, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge, ErrorNote, Eyebrow, GlassPanel, Meter, PillButton, Row, Segmented, Toggle, useToast } from "../components/ui";
import { api, errorText } from "../lib/api";
import { backendLabel, bytes, fitLabel, formatLabel, runtimeLabel, taskLabel } from "../lib/format";
import { useApp } from "../lib/store";
import type { Backend, BackendStatus, EngineSettings, HardwareProfile, KvCacheType, RuntimeCapabilities } from "../lib/types";

const CONTEXTS = [4096, 8192, 16384, 32768, 65536, 131072];

export function EnginePage() {
  const { hardware, runtimes, settings, refreshSettings, models, loaded, refresh } = useApp();
  const toast = useToast();
  const [eng, setEng] = useState<EngineSettings | null>(null);
  useEffect(() => { if (settings) setEng(settings.engine); }, [settings]);
  if (!eng || !hardware) return <div className="text-muted">Loading…</div>;

  const available = new Set(runtimes.flatMap((r) => (r.available ? r.supported_backends : [])));
  const backends: Backend[] = ["vulkan", "cuda", "direct_ml", "cpu"];
  const unavailable = runtimes.flatMap((r) => r.unavailable_backends.map((u) => ({ key: `${r.runtime}:${u.backend}`, text: `${runtimeLabel[r.runtime]} · ${backendLabel[u.backend]}: ${u.reason}` })));
  const save = async (next: EngineSettings) => { setEng(next); try { await api.setEngine(next); await refreshSettings(); await refresh(); } catch (e) { toast(errorText(e), "bad"); } };
  const activeId = loaded.active;
  const activeView = models.find((m) => m.descriptor.id === activeId);
  const report = loaded.models.find((m) => m.id === activeId)?.report;

  return (
    <div className="space-y-5">
      <div><h1 className="text-[32px] font-semibold tracking-[-1px]">Engine</h1><p className="mt-1 text-[14px] text-muted">Runtimes, compute backend and memory planning for this PC.</p></div>

      <div className="grid gap-5 lg:grid-cols-[1.1fr_1fr]">
        <GlassPanel className="p-6">
          <Eyebrow>This PC</Eyebrow>
          <div className="mt-3 space-y-3 text-[13px]">
            <div className="flex items-center gap-2"><Cpu className="h-4 w-4 text-subtle" /><span className="font-medium">{hardware.cpu_name || "CPU"}</span><span className="text-muted">· {hardware.physical_cores} cores / {hardware.logical_processors} threads</span></div>
            <div><div className="mb-1 flex justify-between text-[12px] text-muted"><span>RAM</span><span>{bytes(hardware.total_ram_bytes - hardware.available_ram_bytes)} used of {bytes(hardware.total_ram_bytes)}</span></div><Meter value={hardware.total_ram_bytes - hardware.available_ram_bytes} max={hardware.total_ram_bytes} /></div>
            {hardware.gpus.map((g) => (
              <div key={g.name}><div className="mb-1 flex justify-between text-[12px] text-muted"><span className="flex items-center gap-1.5"><MonitorCog className="h-3.5 w-3.5" />{g.name}{g.is_integrated ? " (integrated)" : ""}</span>
                <span>{g.is_integrated ? `shared ${bytes(g.shared_memory_bytes)}` : `${bytes(g.available_vram_bytes)} free of ${bytes(g.dedicated_vram_bytes)}`}</span></div>
                {!g.is_integrated && <Meter value={g.dedicated_vram_bytes - (g.available_vram_bytes ?? g.dedicated_vram_bytes)} max={g.dedicated_vram_bytes} />}</div>
            ))}
            <div className="flex flex-wrap gap-1.5 pt-1">
              <Badge tone={hardware.vulkan_available ? "ok" : "neutral"}>Vulkan driver {hardware.vulkan_available ? "found" : "missing"}</Badge>
              <Badge tone={hardware.cuda_driver_present ? "ok" : "neutral"}>NVIDIA driver {hardware.cuda_driver_present ? "found" : "not found"}</Badge>
              <Badge tone={hardware.d3d12_available ? "ok" : "neutral"}>DirectX 12</Badge>
              {hardware.npu_name && <Badge tone="info">NPU: {hardware.npu_name} (no runtime uses it yet)</Badge>}
              <Badge>Disk free {bytes(hardware.models_disk_free_bytes)}</Badge>
            </div>
            <HardwareDetails hw={hardware} />
          </div>
        </GlassPanel>

        <GlassPanel className="p-6">
          <Eyebrow>Compute backend</Eyebrow>
          <Row title="Automatic" hint="Pick the best backend that is usable on this PC for each model. Off = always use the backend chosen below."><Toggle label="Automatic backend" checked={eng.auto_backend} onChange={(v) => save({ ...eng, auto_backend: v })} /></Row>
          <div className="mt-3">
            <Segmented ariaLabel="Compute backend" value={eng.backend} onChange={(b) => save({ ...eng, backend: b })}
              options={backends.map((b) => ({ value: b, label: backendLabel[b], disabled: !available.has(b), hint: available.has(b) ? undefined : `${backendLabel[b]} is not available in this build or on this PC` }))} />
          </div>
          <div className="mt-3 text-[12.5px] text-muted">Only backends that are compiled into this build <em>and</em> found on this PC can be chosen. If the chosen backend can't run a model, loading fails with the reason instead of silently using the CPU.</div>
          {unavailable.length > 0 && <ul className="mt-2 space-y-0.5 text-[11.5px] text-subtle" data-testid="backend-reasons">{unavailable.map((u) => <li key={u.key}>• {u.text}</li>)}</ul>}
          <Row title="Allow CPU fallback" hint="Off by default. When on, a failed GPU load runs on the CPU and is labelled as such."><Toggle label="Allow CPU fallback" checked={eng.allow_cpu_fallback} onChange={(v) => save({ ...eng, allow_cpu_fallback: v })} /></Row>
          {report && (
            <div className="mt-3 rounded-xl bg-white/[0.03] p-3 text-[12.5px]">
              <div className="font-medium">Active: {activeId}</div>
              <div className="text-muted">{runtimeLabel[report.runtime]} {report.runtime_version} · requested {backendLabel[report.requested_backend]} → actual {backendLabel[report.selected_backend]} on <span className="text-ink">{report.device_name}</span>{report.gpu_layers != null ? ` · ${report.gpu_layers} GPU layers` : ""}</div>
              {report.fell_back_to_cpu && <div className="mt-1 text-amber">Fell back to CPU{report.fallback_reason ? `: ${report.fallback_reason}` : "."}</div>}
              {report.selected_backend !== "cpu" && (
                <div className="mt-1 text-subtle" data-testid="offload-status">
                  {report.layers_requested != null ? `${report.layers_requested} layers requested on GPU · ` : ""}
                  {report.layers_offloaded != null ? `${report.layers_offloaded} measured on GPU · ` : ""}
                  {report.gpu_offload_verified === true ? "GPU use confirmed by a device-memory measurement."
                    : report.gpu_offload_verified === false ? "No GPU memory growth was measured; the model may not be on the GPU."
                    : "GPU offload could not be verified by this runtime."}
                </div>
              )}
              {report.notes.map((n, i) => <div key={i} className="text-subtle">{n}</div>)}
            </div>
          )}
        </GlassPanel>
      </div>

      <GlassPanel className="p-6">
        <Eyebrow>Language model settings</Eyebrow>
        <Row title="Context length" hint="Capped per model by its trained context and by the memory plan">
          <select aria-label="Context length" className="input" value={eng.context_length} onChange={(e) => save({ ...eng, context_length: Number(e.target.value) })}>{CONTEXTS.map((c) => <option key={c} value={c}>{c.toLocaleString()}</option>)}</select>
        </Row>
        <Row title="Flash attention" hint="Required for a quantized KV cache; turning it off forces an f16 cache"><Toggle label="Flash attention" checked={eng.flash_attention} onChange={(v) => save({ ...eng, flash_attention: v, kv_cache_type: v ? eng.kv_cache_type : "f16" })} /></Row>
        <Row title="KV cache" hint="q8_0 halves cache memory with small quality cost">
          <Segmented<KvCacheType> ariaLabel="KV cache type" value={eng.kv_cache_type} onChange={(v) => save({ ...eng, kv_cache_type: v })} options={[{ value: "f16", label: "f16" }, { value: "q8_0", label: "q8_0", disabled: !eng.flash_attention }, { value: "q4_0", label: "q4_0", disabled: !eng.flash_attention }]} />
        </Row>
        <Row title="CPU threads" hint="Blank = automatic"><input aria-label="CPU threads" className="input w-24" type="number" min={1} max={hardware.logical_processors} value={eng.threads ?? ""} onChange={(e) => save({ ...eng, threads: e.target.value ? Number(e.target.value) : null })} /></Row>
        <Row title="Memory-map weights" hint="Faster loads, lower commit"><Toggle label="Memory map" checked={eng.use_mmap} onChange={(v) => save({ ...eng, use_mmap: v })} /></Row>
        {activeView?.plan && activeView.descriptor.format.kind === "gguf" && (
          <Row title={`GPU layers for ${activeView.descriptor.display_name}`} hint={`${fitLabel[activeView.plan.fit]} · auto = ${activeView.plan.auto_gpu_layers}/${activeView.plan.block_count} · max safe context ${activeView.plan.max_safe_context_length.toLocaleString()}`}>
            <div className="flex items-center gap-2">
              <input aria-label="GPU layers" type="range" min={0} max={activeView.plan.block_count} value={eng.gpu_layer_overrides[activeView.descriptor.id] ?? activeView.plan.auto_gpu_layers}
                onChange={(e) => save({ ...eng, gpu_layer_overrides: { ...eng.gpu_layer_overrides, [activeView.descriptor.id]: Number(e.target.value) } })} />
              <PillButton variant="ghost" onClick={() => { const o = { ...eng.gpu_layer_overrides }; delete o[activeView.descriptor.id]; save({ ...eng, gpu_layer_overrides: o }); }}>Auto</PillButton>
            </div>
          </Row>
        )}
      </GlassPanel>

      <GlassPanel className="p-6">
        <Eyebrow>Diffusion & Transformers settings</Eyebrow>
        <Row title="Precision" hint="Applies to the optional Transformers/Diffusers runtime">
          <Segmented ariaLabel="Precision" value={(eng.precision ?? "auto") as string} onChange={(v) => save({ ...eng, precision: v === "auto" ? null : v })} options={[{ value: "auto", label: "Auto" }, { value: "float16", label: "fp16" }, { value: "bfloat16", label: "bf16" }, { value: "float32", label: "fp32" }]} />
        </Row>
        <Row title="Model CPU offload" hint="Diffusers: keep idle components in RAM to fit smaller GPUs"><Toggle label="CPU offload" checked={eng.cpu_offload} onChange={(v) => save({ ...eng, cpu_offload: v })} /></Row>
      </GlassPanel>

      <div>
        <Eyebrow className="mb-3">Runtimes</Eyebrow>
        <div className="grid gap-4 xl:grid-cols-2">{runtimes.map((r) => <RuntimeCard key={r.runtime} r={r} />)}</div>
      </div>
    </div>
  );
}

/** Six-step verification ladder for one backend. */
function BackendLadder({ s }: { s: BackendStatus }) {
  const steps: { key: keyof BackendStatus; label: string }[] = [
    { key: "implemented", label: "Implemented" },
    { key: "compiled", label: "Compiled in" },
    { key: "deps_detected", label: "Deps loaded" },
    { key: "initialized", label: "Self-test" },
    { key: "inference_tested", label: "Inference tested" },
    { key: "architecture_verified", label: "Architecture verified" },
  ];
  const name = s.backend ? backendLabel[s.backend] : "Unknown";
  return (
    <div className="rounded-lg bg-white/[0.03] p-3 text-[12px]">
      <div className="mb-1.5 font-medium">{name}</div>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {steps.map(({ key, label }) => {
          const val = s[key] as boolean;
          return (
            <span key={key} className={`flex items-center gap-1 ${val ? "text-green-400" : "text-muted"}`}>
              {val ? <CheckCircle className="h-3 w-3 shrink-0" /> : <Circle className="h-3 w-3 shrink-0" />}
              {label}
            </span>
          );
        })}
      </div>
      {s.missing.length > 0 && (
        <div className="mt-1.5 text-[11.5px] text-amber">
          <span className="font-medium">Missing: </span>
          {s.missing.map((m, i) => <span key={i} className="font-mono">{i > 0 ? ", " : ""}{m}</span>)}
        </div>
      )}
      {s.detail && <div className="mt-1 text-[11.5px] text-subtle">{s.detail}</div>}
    </div>
  );
}

function RuntimeCard({ r }: { r: RuntimeCapabilities }) {
  const { hardware, loaded } = useApp();
  const [py, setPy] = useState("");
  const [profile, setProfile] = useState<"cpu" | "cuda">("cpu");
  const cudaOk = !!hardware?.cuda.init_ok && hardware.cuda.devices.length > 0;
  const [log, setLog] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [showLadder, setShowLadder] = useState(false);

  // Find any loaded model that used this runtime, to show its actual backend.
  const activeReport = loaded.models.find((m) => m.runtime === r.runtime)?.report;

  return (
    <GlassPanel className="p-5" data-testid="runtime-card">
      <div className="flex items-center justify-between">
        <div className="text-[15px] font-semibold">{runtimeLabel[r.runtime]}</div>
        <Badge tone={r.available ? "ok" : "neutral"}>{r.available ? "Available" : "Not installed"}</Badge>
      </div>
      <div className="mt-0.5 text-[12px] text-subtle">{r.runtime_version || r.unavailable_reason}</div>

      {/* Active model backend */}
      {activeReport && (
        <div className="mt-2 rounded-lg bg-white/[0.03] px-3 py-2 text-[12px]">
          <span className="text-muted">Loaded model: </span>
          <span className="text-ink font-medium">{activeReport.device_name}</span>
          <span className="text-muted"> · requested </span>
          <span className="text-ink">{backendLabel[activeReport.requested_backend]}</span>
          <span className="text-muted"> → actual </span>
          <span className={activeReport.fell_back_to_cpu ? "text-amber font-medium" : "text-green-400 font-medium"}>{backendLabel[activeReport.selected_backend]}</span>
          {activeReport.fell_back_to_cpu && <span className="ml-1 text-amber">(CPU fallback)</span>}
        </div>
      )}

      <div className="mt-3 flex flex-wrap gap-1.5">
        {r.supported_formats.map((f, i) => <Badge key={i}>{formatLabel(f)}</Badge>)}
        {r.supported_backends.map((b) => <Badge key={b} tone="ok">{backendLabel[b]}</Badge>)}
      </div>
      <div className="mt-2 text-[12px] text-muted">{r.supported_tasks.map((t) => taskLabel[t]).join(" · ")}</div>
      {r.supported_architectures.length > 0 && !r.supported_architectures.includes("*") && <div className="mt-1 font-mono text-[11.5px] text-subtle">{r.supported_architectures.join(", ")}</div>}
      {r.known_limitations.length > 0 && <ul className="mt-2 space-y-0.5 text-[11.5px] text-subtle">{r.known_limitations.map((l, i) => <li key={i}>• {l}</li>)}</ul>}

      {/* Six-step verification ladder (collapsible) */}
      {r.backend_status && r.backend_status.length > 0 && (
        <div className="mt-3">
          <button type="button" className="text-[11.5px] text-muted hover:text-ink transition" onClick={() => setShowLadder((v) => !v)}>
            {showLadder ? "▾ Hide" : "▸ Show"} backend verification ({r.backend_status.filter((s) => s.initialized).length}/{r.backend_status.length} initialised)
          </button>
          {showLadder && (
            <div className="mt-2 space-y-2" data-testid="backend-ladder">
              {r.backend_status.map((s, i) => <BackendLadder key={i} s={s} />)}
            </div>
          )}
        </div>
      )}

      {r.runtime === "python_transformers" && !r.available && (
        <div className="mt-3 space-y-2">
          <div className="text-[12px] text-muted">Optional. Needed only for Diffusers, Whisper/TTS and Transformers architectures not covered natively. Point to an installed Python 3.10–3.12; PocketAI creates its own isolated environment.</div>
          <Segmented<"cpu" | "cuda"> ariaLabel="Python profile" value={profile} onChange={setProfile} options={[{ value: "cpu", label: "CPU" }, { value: "cuda", label: "NVIDIA CUDA", disabled: !cudaOk, hint: cudaOk ? undefined : "No usable NVIDIA GPU / driver was detected" }]} />
          {profile === "cuda" && <div className="text-[11.5px] text-subtle">Downloads PyTorch for CUDA 12.6 (~2.5 GB). Needs an NVIDIA driver 560.76 or newer and a GPU with compute capability 5.0–9.0. Not verified on real hardware.</div>}
          <div className="flex gap-2"><input aria-label="Python path" className="input flex-1 font-mono" placeholder="C:\\Python312\\python.exe" value={py} onChange={(e) => setPy(e.target.value)} />
            <PillButton busy={busy} disabled={!py} icon={<Download className="h-4 w-4" />} onClick={async () => { setBusy(true); setErr(null); try { await api.installPython(py, profile, (l) => setLog((x) => [...x.slice(-200), l])); } catch (e) { setErr(errorText(e)); } finally { setBusy(false); } }}>Install</PillButton></div>
          {log.length > 0 && <pre className="code max-h-32 overflow-auto p-2 text-[11px]">{log.join("\n")}</pre>}
          {err && <ErrorNote>{err}</ErrorNote>}
        </div>
      )}
    </GlassPanel>
  );
}

function HardwareDetails({ hw }: { hw: HardwareProfile }) {
  const c = hw.cuda;
  const nv = hw.gpus.find((g) => g.vendor === "nvidia");
  const [showProbes, setShowProbes] = useState(false);
  return (
    <div className="space-y-1 rounded-xl bg-white/[0.03] p-3 text-[12px] text-muted" data-testid="hardware-details">
      {nv?.driver_version && <div>NVIDIA driver: <span className="text-ink">{nv.driver_version}</span></div>}
      <div>CUDA driver API: <span className="text-ink">{c.init_ok ? `CUDA ${c.driver_cuda_version != null ? `${Math.floor(c.driver_cuda_version / 1000)}.${Math.floor((c.driver_cuda_version % 1000) / 10)}` : "?"}` : c.driver_loaded ? "installed, failed to initialise" : "not installed"}</span></div>
      {c.devices.map((d) => <div key={d.name}>CUDA device: <span className="text-ink">{d.name}</span> · compute {d.compute_major}.{d.compute_minor} · {bytes(d.total_memory_bytes)}</div>)}
      <div>Vulkan devices: <span className="text-ink">{hw.vulkan_device_count}</span></div>
      <div>CUDA runtime DLLs found: <span className="text-ink">{c.runtime_dlls_found.length ? c.runtime_dlls_found.join(", ") : "none"}</span></div>
      {c.cudnn?.message && <div>cuDNN 9: <span className={c.cudnn.usable ? "text-ink" : "text-amber"}>{c.cudnn.message}</span></div>}
      {c.dll_search_notes?.map((n, i) => <div key={i} className="text-amber">{n}</div>)}
      {c.error && <div className="text-amber">{c.error}</div>}
      {hw.diagnostics.map((d, i) => <div key={i} className="text-subtle">• {d}</div>)}
      {/* DLL probe details — only shown in CUDA builds (dll_probes non-empty) */}
      {c.dll_probes && c.dll_probes.length > 0 && (
        <div>
          <button type="button" className="text-[11.5px] hover:text-ink transition" onClick={() => setShowProbes((v) => !v)}>
            {showProbes ? "▾ Hide" : "▸ Show"} DLL probe results ({c.dll_probes.filter((p) => p.loaded).length}/{c.dll_probes.length} loaded)
          </button>
          {showProbes && (
            <div className="mt-1 space-y-0.5 font-mono text-[11px]">
              {c.dll_probes.map((p) => (
                <div key={p.name} className={p.loaded ? "text-green-400" : "text-amber"}>
                  {p.loaded ? <CheckCircle className="inline h-3 w-3 mr-1" /> : <XCircle className="inline h-3 w-3 mr-1" />}
                  {p.name}
                  {p.loaded && p.resolved_path && <span className="text-subtle ml-1">({p.resolved_path})</span>}
                  {!p.loaded && p.reason && <span className="text-subtle ml-1">— {p.reason}</span>}
                  {!p.loaded && p.win32_error != null && <span className="text-subtle ml-1">(err {p.win32_error})</span>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
