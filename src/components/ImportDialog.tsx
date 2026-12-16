import clsx from "clsx";
import { AlertTriangle, Check, Download, KeyRound, Lock, Search, ShieldAlert } from "lucide-react";
import { useMemo, useState } from "react";
import { api, errorText } from "../lib/api";
import { backendLabel, bytes, fitLabel, formatLabel, runtimeLabel, statusMeta, taskLabel } from "../lib/format";
import { checkHfInput } from "../lib/hf";
import type { AnalysisView, RuntimeId, VariantView } from "../lib/types";
import { Badge, Dialog, ErrorNote, Eyebrow, PillButton, useToast } from "./ui";

export function ImportDialog({ open, onClose, onQueued }: { open: boolean; onClose: () => void; onQueued: () => void }) {
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisView | null>(null);
  const check = useMemo(() => checkHfInput(input), [input]);

  async function analyze() {
    if (!check.ok) return;
    setBusy(true); setErr(null); setResult(null);
    try { setResult(await api.analyze(input)); } catch (e) { setErr(errorText(e)); } finally { setBusy(false); }
  }

  return (
    <Dialog open={open} onClose={onClose} title="Import from Hugging Face" wide>
      <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); analyze(); }}>
        <input autoFocus aria-label="Hugging Face URL or repository ID" className="input flex-1 font-mono" placeholder="https://huggingface.co/owner/model  or  owner/model"
          value={input} onChange={(e) => setInput(e.target.value)} />
        <PillButton type="submit" variant="primary" busy={busy} disabled={!check.ok} icon={<Search className="h-4 w-4" />}>Analyze</PillButton>
      </form>
      {!check.ok && input.trim() && <div className="mt-2 text-[12.5px] text-amber">{check.reason}</div>}
      {err && <div className="mt-4"><ErrorNote>{err}</ErrorNote></div>}
      {!result && !err && !busy && (
        <p className="mt-4 text-[12.5px] leading-relaxed text-muted">
          PocketAI reads the repository's files, config.json / model_index.json and GGUF headers, then shows which formats exist,
          what each one does, which runtime on this PC can run it and roughly how much memory it needs. Nothing downloads until you choose.
        </p>
      )}
      {result && <AnalysisResult view={result} onQueued={() => { onQueued(); onClose(); }} />}
    </Dialog>
  );
}

export function AnalysisResult({ view, onQueued }: { view: AnalysisView; onQueued: () => void }) {
  const a = view.analysis;
  return (
    <div className="mt-5 space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <div className="text-[18px] font-semibold tracking-tight">{a.repo_id}</div>
        {a.publisher && <Badge>{a.publisher}</Badge>}
        {a.gated && <Badge tone="warn"><Lock className="h-3 w-3" /> Gated</Badge>}
        {a.private && <Badge tone="warn"><KeyRound className="h-3 w-3" /> Private</Badge>}
        {a.commit_sha && <span className="font-mono text-[11px] text-subtle" title="Pinned commit">@{a.commit_sha.slice(0, 10)}</span>}
      </div>
      <div className="flex flex-wrap gap-1.5">{a.formats_present.map((f, i) => <Badge key={i}>{formatLabel(f)}</Badge>)}</div>
      {a.gated && <div className="text-[12.5px] text-amber">This repository is gated: accept its terms on huggingface.co and add a token in Settings before downloading.</div>}
      {a.custom_code_files.length > 0 && (
        <div className="flex gap-2 rounded-xl border border-amber/25 bg-amber/[0.06] px-3 py-2 text-[12.5px] text-amber">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
          <span>Contains Python code ({a.custom_code_files.slice(0, 3).join(", ")}{a.custom_code_files.length > 3 ? "…" : ""}). It never runs automatically; it can only be enabled after you review it.</span>
        </div>
      )}
      {a.notes.map((n, i) => <div key={i} className="text-[12px] text-muted">• {n}</div>)}
      {view.variants.length === 0 && <ErrorNote>No installable weights were recognised. {a.notes.join(" ")}</ErrorNote>}
      <div className="space-y-3">{view.variants.map((v) => <VariantCard key={v.variant.key} analysisKey={view.key} v={v} onQueued={onQueued} />)}</div>
    </div>
  );
}

function VariantCard({ analysisKey, v, onQueued }: { analysisKey: string; v: VariantView; onQueued: () => void }) {
  const toast = useToast();
  const usable = v.routing.candidates.filter((c) => c.status === "ready" || c.status === "experimental");
  const [runtime, setRuntime] = useState<RuntimeId | undefined>(v.routing.recommended ?? undefined);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [showFiles, setShowFiles] = useState(false);
  const blocked = v.variant.blockers.length > 0;
  const best = v.routing.candidates[0];
  const status = blocked ? "unsupported" : (v.routing.candidates.find((c) => c.runtime === runtime)?.status ?? best?.status ?? "unsupported");
  const meta = statusMeta[status];
  const plan = v.plan;

  async function install() {
    setBusy(true); setErr(null);
    try { await api.install(analysisKey, v.variant.key, runtime); toast("Download started"); onQueued(); } catch (e) { setErr(errorText(e)); } finally { setBusy(false); }
  }

  return (
    <div className={clsx("rounded-2xl border p-4", blocked ? "border-danger/20 bg-danger/[0.03]" : "hairline bg-white/[0.02]")} data-testid="variant">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[14px] font-semibold">{v.variant.label}</span>
            <Badge tone={meta.tone}>{meta.label}</Badge>
            {v.variant.requires_trust && <Badge tone="warn"><AlertTriangle className="h-3 w-3" /> Review required</Badge>}
          </div>
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-[12px] text-muted">
            <span>{v.variant.tasks.map((t) => taskLabel[t]).join(" · ") || "Unknown task"}</span>
            {v.variant.architecture.model_type && <span className="font-mono">{v.variant.architecture.model_type}</span>}
            {v.variant.quantization && <span>{v.variant.quantization}</span>}
            <span>{bytes(v.variant.download_bytes)} · {v.variant.files.length} files</span>
            {v.variant.architecture.context_length && <span>{v.variant.architecture.context_length.toLocaleString()} ctx</span>}
            {v.variant.input_modalities.includes("image") && <span>Image input</span>}
          </div>
        </div>
        <PillButton variant="primary" busy={busy} disabled={blocked || !runtime} onClick={install} icon={<Download className="h-4 w-4" />}>Download</PillButton>
      </div>

      <div className="mt-3 grid gap-3 md:grid-cols-2">
        <div>
          <Eyebrow>Runtime</Eyebrow>
          {usable.length > 1 ? (
            <select aria-label="Runtime" className="input mt-1.5 w-full" value={runtime} onChange={(e) => setRuntime(e.target.value as RuntimeId)}>
              {usable.map((c) => <option key={c.runtime} value={c.runtime}>{runtimeLabel[c.runtime]}{c.runtime === v.routing.recommended ? " (recommended)" : ""}</option>)}
            </select>
          ) : (
            <div className="mt-1.5 text-[13px]">{runtime ? runtimeLabel[runtime] : "None available"}</div>
          )}
          <div className="mt-1.5 text-[12px] leading-relaxed text-muted">{v.routing.explanation}</div>
        </div>
        <div>
          <Eyebrow>Estimated fit on this PC</Eyebrow>
          {plan ? (
            <div className="mt-1.5 text-[12.5px]">
              <div className={clsx("font-medium", plan.fit === "exceeds_memory" ? "text-danger" : plan.fit === "full_gpu" ? "text-accent-light" : "text-ink")}>{fitLabel[plan.fit]} · {backendLabel[plan.backend]}</div>
              <div className="text-muted">~{bytes(plan.ram_bytes)} RAM{plan.vram_bytes > 0 ? ` · ~${bytes(plan.vram_bytes)} VRAM` : ""} · {plan.memory_pressure} pressure</div>
              {plan.warnings.slice(0, 2).map((w, i) => <div key={i} className="text-subtle">{w}</div>)}
            </div>
          ) : <div className="mt-1.5 text-[12.5px] text-muted">No estimate without a compatible runtime.</div>}
        </div>
      </div>

      {[...v.variant.blockers, ...v.variant.warnings].length > 0 && (
        <ul className="mt-3 space-y-1 text-[12.5px]">
          {v.variant.blockers.map((b, i) => <li key={`b${i}`} className="text-danger">✕ {b}</li>)}
          {v.variant.warnings.map((w, i) => <li key={`w${i}`} className="text-amber">! {w}</li>)}
        </ul>
      )}
      {v.routing.candidates.some((c) => c.reasons.length) && (
        <details className="mt-2 text-[12px] text-muted">
          <summary className="cursor-pointer select-none">Why these runtimes?</summary>
          <ul className="mt-1.5 space-y-1">
            {v.routing.candidates.map((c) => <li key={c.runtime}><span className="text-ink">{runtimeLabel[c.runtime]}</span> — {statusMeta[c.status].label}{c.reasons.length ? `: ${c.reasons.join(" ")}` : ""}</li>)}
          </ul>
        </details>
      )}
      <button type="button" className="mt-2 text-[12px] text-subtle hover:text-ink" onClick={() => setShowFiles(!showFiles)}>{showFiles ? "Hide" : "Show"} files</button>
      {showFiles && (
        <div className="code mt-2 max-h-48 overflow-auto p-3" data-selectable>
          {v.variant.files.map((f) => (
            <div key={f.path} className="flex justify-between gap-4"><span className="truncate">{f.path}</span><span className="shrink-0 text-subtle">{f.role}{f.publisher_sha256 ? " · sha256" : ""} · {bytes(f.size)}</span></div>
          ))}
        </div>
      )}
      {err && <div className="mt-3"><ErrorNote>{err}</ErrorNote></div>}
      {!blocked && !err && status === "ready" && <div className="mt-2 flex items-center gap-1 text-[12px] text-accent-light"><Check className="h-3.5 w-3.5" /> Verified on this build</div>}
    </div>
  );
}
