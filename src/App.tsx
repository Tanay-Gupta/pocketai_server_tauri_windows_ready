import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useState } from "react";
import { SECTIONS, TitleBar, type Section } from "./components/TitleBar";
import { ToastHost } from "./components/ui";
import { AppProvider, useApp } from "./lib/store";
import { ChatPage } from "./pages/ChatPage";
import { EnginePage } from "./pages/EnginePage";
import { ModelsPage } from "./pages/ModelsPage";
import { PlaygroundPage } from "./pages/PlaygroundPage";
import { ServerPage } from "./pages/ServerPage";
import { SettingsPage } from "./pages/SettingsPage";
import { logStartup } from "./lib/diagnostics";

function Shell() {
  const { hardware, settings } = useApp();
  const [section, setSection] = useState<Section>("Server");
  const [dark, setDark] = useState(true);
  const [importOpen, setImportOpen] = useState(false);

  useEffect(() => { if (settings) setDark(settings.shell.darkMode); }, [settings]);
  useEffect(() => { document.documentElement.classList.toggle("dark", dark); }, [dark]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!e.ctrlKey) return;
      const n = Number(e.key);
      if (n >= 1 && n <= SECTIONS.length) { e.preventDefault(); setSection(SECTIONS[n - 1]); }
      if (e.key.toLowerCase() === "i") { e.preventDefault(); setSection("Models"); setImportOpen(true); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="flex h-full flex-col">
      <TitleBar section={section} onSection={setSection} hardware={hardware} dark={dark} onToggleTheme={() => setDark(!dark)} />
      <main className={section === "Chat" ? "min-h-0 flex-1 p-6" : "scroll-area min-h-0 flex-1 px-8 py-7"}>
        <AnimatePresence mode="wait">
          <motion.div key={section} className="mx-auto h-full max-w-[1400px]" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.16 }}>
            {section === "Server" && <ServerPage onOpenModels={() => setSection("Models")} />}
            {section === "Models" && <ModelsPage importOpen={importOpen} setImportOpen={setImportOpen} />}
            {section === "Engine" && <EnginePage />}
            {section === "Chat" && <ChatPage />}
            {section === "Playground" && <PlaygroundPage />}
            {section === "Settings" && <SettingsPage onTheme={setDark} />}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}

export default function App() {
  useEffect(() => { logStartup("React application mounted"); }, []);
  return <ToastHost><AppProvider><Shell /></AppProvider></ToastHost>;
}
