import clsx from "clsx";
import { ImagePlus, MessageSquarePlus, Send, Square, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Badge, Empty, ErrorNote, GlassPanel, PillButton } from "../components/ui";
import { api, errorText } from "../lib/api";
import { backendLabel, runtimeLabel } from "../lib/format";
import { useApp } from "../lib/store";
import type { ChatMessageRow, Conversation } from "../lib/types";

export function ChatPage() {
  const { loaded } = useApp();
  const chatModels = loaded.models.filter((m) => m.tasks.includes("text_generation"));
  const [modelId, setModelId] = useState<string | undefined>();
  const model = chatModels.find((m) => m.id === modelId) ?? chatModels.find((m) => m.id === loaded.active) ?? chatModels[0];
  const acceptsImages = !!model?.tasks.includes("vision_language");
  const [convs, setConvs] = useState<Conversation[]>([]);
  const [current, setCurrent] = useState<string | null>(null);
  const [msgs, setMsgs] = useState<ChatMessageRow[]>([]);
  const [text, setText] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [stats, setStats] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const loadConvs = () => api.conversations().then(setConvs).catch(() => {});
  useEffect(() => { loadConvs(); }, []);
  useEffect(() => { if (current) api.messages(current).then(setMsgs); else setMsgs([]); }, [current]);
  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [msgs]);

  async function send() {
    if (!text.trim() || streaming || !model) return;
    setErr(null); setStats(null);
    let id = current;
    if (!id) { id = await api.createConversation(); setCurrent(id); }
    const userMsg: ChatMessageRow = { id: `u${Date.now()}`, role: "user", content: text, status: "completed", createdAt: Date.now(), model: null, tokenCount: null, images };
    const asst: ChatMessageRow = { id: "streaming", role: "assistant", content: "", status: "streaming", createdAt: Date.now(), model: model.id, tokenCount: null, images: [] };
    setMsgs((m) => [...m, userMsg, asst]);
    const sent = text; const imgs = images;
    setText(""); setImages([]); setStreaming(true);
    try {
      await api.chatSend({ conversationId: id, text: sent, imagesB64: imgs, modelId: model.id }, (ev) => {
        if (ev.type === "token") setMsgs((m) => m.map((x) => (x.id === "streaming" ? { ...x, content: x.content + ev.text } : x)));
        if (ev.type === "done") setStats(`${ev.completionTokens} tokens · ${ev.tokensPerSecond.toFixed(1)} tok/s · ${(ev.millis / 1000).toFixed(1)} s${ev.finishReason === "length" ? " · stopped at length limit" : ""}`);
        if (ev.type === "error") setErr(ev.message);
      });
    } catch (e) { setErr(errorText(e)); }
    setStreaming(false);
    api.messages(id).then(setMsgs);
    loadConvs();
  }

  function addImage(file: File) {
    const r = new FileReader();
    r.onload = () => setImages((x) => [...x, String(r.result)]);
    r.readAsDataURL(file);
  }

  return (
    <div className="grid h-full grid-cols-[260px_1fr] gap-5">
      <GlassPanel className="flex min-h-0 flex-col p-3">
        <PillButton variant="primary" className="w-full" onClick={() => { setCurrent(null); setMsgs([]); }} icon={<MessageSquarePlus className="h-4 w-4" />}>New chat</PillButton>
        <div className="scroll-area mt-3 flex-1 space-y-0.5">
          {convs.map((c) => (
            <div key={c.id} className={clsx("group flex items-center rounded-xl px-3 py-2 text-[13px]", c.id === current ? "nav-active" : "text-muted hover:bg-white/[0.04]")}>
              <button type="button" className="min-w-0 flex-1 truncate text-left" onClick={() => setCurrent(c.id)}>{c.title}</button>
              <button type="button" aria-label="Delete conversation" className="hidden text-subtle hover:text-danger group-hover:block" onClick={async () => { await api.deleteConversation(c.id); if (current === c.id) setCurrent(null); loadConvs(); }}><Trash2 className="h-3.5 w-3.5" /></button>
            </div>
          ))}
        </div>
      </GlassPanel>

      <GlassPanel className="flex min-h-0 flex-col">
        <div className="flex items-center gap-3 border-b hairline px-5 py-3">
          {chatModels.length > 1 ? (
            <select aria-label="Chat model" className="input py-1.5" value={model?.id} onChange={(e) => setModelId(e.target.value)}>{chatModels.map((m) => <option key={m.id}>{m.id}</option>)}</select>
          ) : <div className="text-[13.5px] font-medium">{model?.id ?? "No chat model loaded"}</div>}
          {model && <>
            <Badge>{runtimeLabel[model.runtime]} · {backendLabel[model.report.selected_backend]}</Badge>
            <Badge>Text{acceptsImages ? " + Images" : ""}</Badge>
            {model.context_length && <Badge>{model.context_length.toLocaleString()} ctx</Badge>}
          </>}
        </div>

        <div className="scroll-area flex-1 space-y-5 px-6 py-6" data-selectable>
          {!model && <Empty icon={<Send className="h-5 w-5" />} title="Load a language model to chat" body="Chat needs a loaded text-generation model. Embedding, audio and image models are available in Playground." />}
          {model && msgs.length === 0 && <div className="pt-20 text-center text-[22px] font-semibold tracking-tight text-muted">What can I help with?</div>}
          {msgs.map((m) => (
            <div key={m.id} className={clsx("flex", m.role === "user" ? "justify-end" : "justify-start")}>
              <div className={clsx("max-w-[78%] whitespace-pre-wrap rounded-2xl px-4 py-2.5 text-[14px] leading-relaxed", m.role === "user" ? "bg-accent/30" : "bg-white/[0.035]")}>
                {m.images.map((src, i) => <img key={i} src={src} alt="attachment" className="mb-2 max-h-48 rounded-lg" />)}
                {m.content || (m.status === "streaming" ? <span className="animate-pulse text-subtle">…</span> : null)}
                {m.status === "failed" && <div className="mt-1 text-[12px] text-danger">Failed</div>}
                {m.status === "cancelled" && <div className="mt-1 text-[12px] text-subtle">Stopped</div>}
              </div>
            </div>
          ))}
          <div ref={bottom} />
        </div>

        <div className="border-t hairline p-4">
          {err && <div className="mb-2"><ErrorNote>{err}</ErrorNote></div>}
          {stats && <div className="mb-2 text-[11.5px] text-subtle">{stats}</div>}
          {images.length > 0 && <div className="mb-2 flex gap-2">{images.map((s, i) => <div key={i} className="relative"><img src={s} alt="" className="h-14 w-14 rounded-lg object-cover" /><button type="button" aria-label="Remove image" className="absolute -right-1 -top-1 rounded-full bg-black p-0.5" onClick={() => setImages((x) => x.filter((_, j) => j !== i))}><X className="h-3 w-3" /></button></div>)}</div>}
          <div className="flex items-end gap-2">
            {acceptsImages && (
              <label className="grid h-10 w-10 cursor-pointer place-items-center rounded-full text-muted hover:bg-white/5" title="Attach image">
                <ImagePlus className="h-5 w-5" /><input type="file" accept="image/png,image/jpeg,image/webp" className="hidden" onChange={(e) => e.target.files?.[0] && addImage(e.target.files[0])} />
              </label>
            )}
            <textarea aria-label="Message" className="input max-h-48 min-h-[44px] flex-1 resize-none" rows={1} placeholder={model ? "Message" : "Load a model first"} disabled={!model}
              value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } }} />
            {streaming
              ? <PillButton onClick={() => current && api.chatCancel(current)} icon={<Square className="h-4 w-4" />}>Stop</PillButton>
              : <PillButton variant="primary" disabled={!text.trim() || !model} onClick={send} icon={<Send className="h-4 w-4" />}>Send</PillButton>}
          </div>
        </div>
      </GlassPanel>
    </div>
  );
}
