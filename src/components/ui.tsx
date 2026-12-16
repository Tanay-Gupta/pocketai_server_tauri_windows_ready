// Ported primitives from lib/windows_ui/widgets/pa_widgets.dart.
import clsx from "clsx";
import { Loader2 } from "lucide-react";
import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import { AnimatePresence, motion } from "framer-motion";

export function GlassPanel({ className, children, ...rest }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={clsx("glass", className)} {...rest}>{children}</div>;
}

type PillStyle = "primary" | "secondary" | "ghost" | "danger";
export function PillButton({ children, variant = "secondary", busy, icon, className, ...rest }: React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: PillStyle; busy?: boolean; icon?: ReactNode }) {
  return (
    <button
      type="button"
      {...rest}
      disabled={rest.disabled || busy}
      className={clsx(
        "no-drag inline-flex h-9 items-center justify-center gap-2 rounded-full px-4 text-[13px] font-medium transition active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50",
        variant === "primary" && "bg-white text-black hover:bg-white/90",
        variant === "secondary" && "border border-[color:var(--glass-border)] bg-[color:var(--glass-fill)] hover:bg-white/10",
        variant === "ghost" && "text-muted hover:bg-white/5 hover:text-ink",
        variant === "danger" && "border border-danger/30 bg-danger/10 text-danger hover:bg-danger/20",
        className,
      )}
    >
      {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : icon}
      {children}
    </button>
  );
}

export function Eyebrow({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={clsx("eyebrow text-subtle", className)}>{children}</div>;
}

export function Badge({ children, tone = "neutral", title }: { children: ReactNode; tone?: "neutral" | "ok" | "warn" | "info" | "bad"; title?: string }) {
  return (
    <span title={title} className={clsx("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium",
      tone === "neutral" && "bg-white/[0.06] text-muted",
      tone === "ok" && "bg-accent-light/12 text-accent-light",
      tone === "warn" && "bg-amber/12 text-amber",
      tone === "info" && "bg-sky-400/12 text-sky-300",
      tone === "bad" && "bg-danger/12 text-danger")}>{children}</span>
  );
}

export function Toggle({ checked, onChange, label, disabled }: { checked: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <button type="button" role="switch" aria-checked={checked} aria-label={label} disabled={disabled} onClick={() => onChange(!checked)}
      className={clsx("no-drag relative h-6 w-10 shrink-0 rounded-full transition disabled:opacity-40", checked ? "bg-accent" : "bg-[color:var(--switch-off)]")}>
      <span className={clsx("absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all", checked ? "left-[18px]" : "left-0.5")} />
    </button>
  );
}

export function Row({ title, hint, children }: { title: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-6 border-b hairline py-3.5 last:border-0">
      <div className="min-w-0"><div className="text-[13.5px] font-medium">{title}</div>{hint && <div className="mt-0.5 text-[12.5px] text-muted">{hint}</div>}</div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

export function Segmented<T extends string>({ value, options, onChange, ariaLabel }: { value: T; options: { value: T; label: string; disabled?: boolean; hint?: string }[]; onChange: (v: T) => void; ariaLabel: string }) {
  return (
    <div role="radiogroup" aria-label={ariaLabel} className="nav-track inline-flex rounded-full p-1">
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={o.value === value} disabled={o.disabled} title={o.hint} onClick={() => onChange(o.value)}
          className={clsx("rounded-full px-3 py-1.5 text-[12.5px] font-medium transition disabled:opacity-35", o.value === value ? "nav-active shadow-sm" : "text-muted hover:text-ink")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="min-w-0">
      <Eyebrow>{label}</Eyebrow>
      <div className="mt-1.5 truncate text-[22px] font-semibold tracking-tight">{value}</div>
      {sub && <div className="mt-0.5 truncate text-[12px] text-muted">{sub}</div>}
    </div>
  );
}

export function Empty({ icon, title, body, action }: { icon: ReactNode; title: string; body: string; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 px-8 py-16 text-center">
      <div className="grid h-12 w-12 place-items-center rounded-2xl bg-white/[0.05] text-accent-light">{icon}</div>
      <div className="text-[15px] font-semibold">{title}</div>
      <div className="max-w-md text-[13px] text-muted">{body}</div>
      {action}
    </div>
  );
}

export function ErrorNote({ children }: { children: ReactNode }) {
  return <div role="alert" className="rounded-xl border border-danger/25 bg-danger/[0.08] px-3 py-2 text-[12.5px] text-danger">{children}</div>;
}

export function Meter({ value, max, tone = "ok" }: { value: number; max: number; tone?: "ok" | "warn" | "bad" }) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
      <div className={clsx("h-full rounded-full transition-all", tone === "ok" && "bg-accent-light", tone === "warn" && "bg-amber", tone === "bad" && "bg-danger")} style={{ width: `${pct}%` }} />
    </div>
  );
}

// ---------------------------------------------------------------- toasts
const ToastCtx = createContext<(msg: string, tone?: "ok" | "bad") => void>(() => {});
export const useToast = () => useContext(ToastCtx);
export function ToastHost({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<{ id: number; msg: string; tone: "ok" | "bad" }[]>([]);
  const push = useCallback((msg: string, tone: "ok" | "bad" = "ok") => {
    const id = Date.now() + Math.random();
    setItems((x) => [...x, { id, msg, tone }]);
    setTimeout(() => setItems((x) => x.filter((i) => i.id !== id)), 4200);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="pointer-events-none fixed bottom-6 left-1/2 z-50 flex -translate-x-1/2 flex-col items-center gap-2" aria-live="polite">
        <AnimatePresence>
          {items.map((t) => (
            <motion.div key={t.id} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }}
              className={clsx("rounded-full px-4 py-2 text-[13px] shadow-xl", t.tone === "ok" ? "bg-[#1C1C1F] text-white" : "bg-danger text-black")}>{t.msg}</motion.div>
          ))}
        </AnimatePresence>
      </div>
    </ToastCtx.Provider>
  );
}

export function Dialog({ open, onClose, title, children, wide }: { open: boolean; onClose: () => void; title: string; children: ReactNode; wide?: boolean }) {
  return (
    <AnimatePresence>
      {open && (
        <motion.div className="fixed inset-0 z-40 grid place-items-center bg-black/60 p-6" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
          onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }} onKeyDown={(e) => e.key === "Escape" && onClose()}>
          <motion.div role="dialog" aria-modal="true" aria-label={title} initial={{ scale: 0.97, y: 8 }} animate={{ scale: 1, y: 0 }} exit={{ scale: 0.98 }}
            className={clsx("glass flex max-h-[88vh] w-full flex-col overflow-hidden !bg-[#111113]", wide ? "max-w-4xl" : "max-w-lg")}>
            <div className="flex items-center justify-between border-b hairline px-6 py-4">
              <div className="text-[15px] font-semibold">{title}</div>
              <button type="button" aria-label="Close" onClick={onClose} className="rounded-full px-2 text-muted hover:text-ink">✕</button>
            </div>
            <div className="scroll-area flex-1 px-6 py-5">{children}</div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
