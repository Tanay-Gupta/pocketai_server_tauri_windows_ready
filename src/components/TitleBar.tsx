import clsx from "clsx";
import { Cpu, Minus, Moon, Square, Sun, X } from "lucide-react";
import type { HardwareProfile } from "../lib/types";
import { hardwarePill } from "../lib/format";

export const SECTIONS = ["Server", "Models", "Engine", "Chat", "Playground", "Settings"] as const;
export type Section = (typeof SECTIONS)[number];

async function win() {
  try { const m = await import("@tauri-apps/api/window"); return m.getCurrentWindow(); } catch { return null; }
}

export function TitleBar({ section, onSection, hardware, dark, onToggleTheme }: { section: Section; onSection: (s: Section) => void; hardware: HardwareProfile | null; dark: boolean; onToggleTheme: () => void }) {
  const hasGpu = !!hardware?.gpus.length;
  return (
    <header className="titlebar relative flex h-14 shrink-0 items-center px-4" onDoubleClick={async () => (await win())?.toggleMaximize()}>
      <div className="flex items-center gap-3">
        <img src="/icon.png" alt="" className="h-7 w-7 rounded-[7px]" draggable={false} />
        <span className="text-[15px] font-semibold tracking-[-0.2px]">PocketAI</span>
        <span className="text-[12px] font-medium text-subtle">for Windows</span>
      </div>
      <nav aria-label="Primary" className="no-drag nav-track absolute left-1/2 flex -translate-x-1/2 rounded-full p-1">
        {SECTIONS.map((s, i) => (
          <button key={s} type="button" onClick={() => onSection(s)} aria-current={s === section ? "page" : undefined} title={`${s} (Ctrl+${i + 1})`}
            className={clsx("rounded-full px-4 py-1.5 text-[13px] font-medium transition", s === section ? "nav-active shadow-sm" : "text-muted hover:text-ink")}>
            {s}
          </button>
        ))}
      </nav>
      <div className="no-drag ml-auto flex items-center gap-1.5">
        <div className="hidden items-center gap-2 rounded-full border hairline px-3 py-1 text-[12px] text-muted xl:flex" title={hardware?.cpu_name}>
          <span className={clsx("h-1.5 w-1.5 rounded-full", hasGpu ? "bg-accent-light" : "bg-subtle")} />
          <Cpu className="h-3.5 w-3.5" />
          {hardwarePill(hardware)}
        </div>
        <button type="button" aria-label="Toggle appearance" onClick={onToggleTheme} className="grid h-8 w-8 place-items-center rounded-full text-muted hover:bg-white/5 hover:text-ink">
          {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
        <button type="button" aria-label="Minimize" onClick={async () => (await win())?.minimize()} className="grid h-8 w-10 place-items-center rounded-md text-muted hover:bg-white/5"><Minus className="h-4 w-4" /></button>
        <button type="button" aria-label="Maximize" onClick={async () => (await win())?.toggleMaximize()} className="grid h-8 w-10 place-items-center rounded-md text-muted hover:bg-white/5"><Square className="h-3.5 w-3.5" /></button>
        <button type="button" aria-label="Close" onClick={async () => (await win())?.close()} className="grid h-8 w-10 place-items-center rounded-md text-muted hover:bg-[#C42B1C] hover:text-white"><X className="h-4 w-4" /></button>
      </div>
    </header>
  );
}
