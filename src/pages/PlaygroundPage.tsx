import { FlaskConical, Play } from "lucide-react";
import { useState } from "react";
import { Empty, ErrorNote, Eyebrow, GlassPanel, Meter, PillButton, Segmented } from "../components/ui";
import { api, errorText, type PlaygroundInput } from "../lib/api";
import { taskLabel } from "../lib/format";
import { useApp } from "../lib/store";
import type { ModelTask } from "../lib/types";

const TASKS: ModelTask[] = ["text_generation", "embedding", "reranking", "image_generation", "speech_to_text", "text_to_speech", "image_classification"];

export function PlaygroundPage() {
  const { loaded } = useApp();
  const availableTasks = new Set(loaded.models.flatMap((m) => m.tasks));
  const [task, setTask] = useState<ModelTask>(TASKS.find((t) => availableTasks.has(t)) ?? "text_generation");
  const models = loaded.models.filter((m) => m.tasks.includes(task));
  const [model, setModel] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [out, setOut] = useState<any>(null);
  const [ms, setMs] = useState<number | null>(null);
  const [progress, setProgress] = useState<[number, number] | null>(null);
  const [f, setF] = useState({ prompt: "Write a haiku about local AI.", inputs: "The cat sat on the mat.\nA kitten rests on a rug.", query: "Where is the cat?", docs: "The cat is on the mat.\nStocks rose today.\nKittens like warm rugs.", negative: "", width: 1024, height: 1024, steps: 30, guidance: 5, seed: "", file: "" });

  async function run() {
    setBusy(true); setErr(null); setOut(null); setProgress(null);
    const m = model || undefined;
    try {
      if (task === "text_generation") {
        const id = await api.createConversation("Playground");
        let text = "";
        await api.chatSend({ conversationId: id, text: f.prompt, modelId: m }, (e) => { if (e.type === "token") { text += e.text; setOut({ text }); } if (e.type === "done") setMs(e.millis); });
        await api.deleteConversation(id);
        return;
      }
      let input: PlaygroundInput;
      switch (task) {
        case "embedding": input = { task, model: m, inputs: f.inputs.split("\n").filter(Boolean) }; break;
        case "reranking": input = { task, model: m, query: f.query, documents: f.docs.split("\n").filter(Boolean) }; break;
        case "image_generation": input = { task, model: m, prompt: f.prompt, negative_prompt: f.negative || undefined, width: f.width, height: f.height, steps: f.steps, guidance_scale: f.guidance, seed: f.seed ? Number(f.seed) : undefined }; break;
        case "speech_to_text": input = { task, model: m, audio_b64: f.file }; break;
        case "text_to_speech": input = { task, model: m, input: f.prompt }; break;
        case "image_classification": input = { task, model: m, image_b64: f.file }; break;
        default: throw new Error("Unsupported task");
      }
      const r = await api.playground(input, setProgress);
      setOut(r.output); setMs(r.millis);
    } catch (e) { setErr(errorText(e)); } finally { setBusy(false); }
  }

  const readFile = (file: File) => { const r = new FileReader(); r.onload = () => setF({ ...f, file: String(r.result) }); r.readAsDataURL(file); };

  return (
    <div className="space-y-5">
      <div><h1 className="text-[32px] font-semibold tracking-[-1px]">Playground</h1><p className="mt-1 text-[14px] text-muted">Try any loaded model with an interface that fits its task.</p></div>
      <Segmented ariaLabel="Task" value={task} onChange={(t) => { setTask(t); setOut(null); setErr(null); }} options={TASKS.map((t) => ({ value: t, label: taskLabel[t], hint: availableTasks.has(t) ? undefined : "No loaded model supports this task" }))} />
      {models.length === 0 ? (
        <GlassPanel><Empty icon={<FlaskConical className="h-5 w-5" />} title={`No loaded model does ${taskLabel[task].toLowerCase()}`} body="Load a compatible model from Models. Models are only listed here for tasks their runtime actually implements." /></GlassPanel>
      ) : (
        <div className="grid gap-5 lg:grid-cols-2">
          <GlassPanel className="space-y-3 p-6">
            {models.length > 1 && <select aria-label="Model" className="input w-full" value={model} onChange={(e) => setModel(e.target.value)}><option value="">Default ({models[0].id})</option>{models.map((x) => <option key={x.id}>{x.id}</option>)}</select>}
            {(task === "text_generation" || task === "image_generation" || task === "text_to_speech") && <><Eyebrow>Prompt</Eyebrow><textarea aria-label="Prompt" className="input min-h-[120px] w-full" value={f.prompt} onChange={(e) => setF({ ...f, prompt: e.target.value })} /></>}
            {task === "image_generation" && (
              <div className="grid grid-cols-2 gap-3 text-[12.5px]">
                <label className="col-span-2">Negative prompt<input className="input mt-1 w-full" value={f.negative} onChange={(e) => setF({ ...f, negative: e.target.value })} /></label>
                <label>Width<input className="input mt-1 w-full" type="number" step={64} value={f.width} onChange={(e) => setF({ ...f, width: Number(e.target.value) })} /></label>
                <label>Height<input className="input mt-1 w-full" type="number" step={64} value={f.height} onChange={(e) => setF({ ...f, height: Number(e.target.value) })} /></label>
                <label>Steps<input className="input mt-1 w-full" type="number" value={f.steps} onChange={(e) => setF({ ...f, steps: Number(e.target.value) })} /></label>
                <label>Guidance<input className="input mt-1 w-full" type="number" step={0.5} value={f.guidance} onChange={(e) => setF({ ...f, guidance: Number(e.target.value) })} /></label>
                <label>Seed<input className="input mt-1 w-full" placeholder="random" value={f.seed} onChange={(e) => setF({ ...f, seed: e.target.value })} /></label>
              </div>
            )}
            {task === "embedding" && <><Eyebrow>Inputs (one per line)</Eyebrow><textarea aria-label="Inputs" className="input min-h-[120px] w-full" value={f.inputs} onChange={(e) => setF({ ...f, inputs: e.target.value })} /></>}
            {task === "reranking" && <><Eyebrow>Query</Eyebrow><input aria-label="Query" className="input w-full" value={f.query} onChange={(e) => setF({ ...f, query: e.target.value })} /><Eyebrow>Documents (one per line)</Eyebrow><textarea aria-label="Documents" className="input min-h-[120px] w-full" value={f.docs} onChange={(e) => setF({ ...f, docs: e.target.value })} /></>}
            {(task === "speech_to_text" || task === "image_classification") && <input aria-label="File" type="file" accept={task === "speech_to_text" ? "audio/wav,audio/flac,audio/mpeg" : "image/*"} onChange={(e) => e.target.files?.[0] && readFile(e.target.files[0])} />}
            <PillButton variant="primary" busy={busy} onClick={run} icon={<Play className="h-4 w-4" />}>Run</PillButton>
            {progress && <Meter value={progress[0]} max={progress[1]} />}
          </GlassPanel>
          <GlassPanel className="p-6">
            <div className="flex justify-between"><Eyebrow>Output</Eyebrow>{ms != null && <span className="text-[12px] text-subtle">{(ms / 1000).toFixed(2)} s</span>}</div>
            {err && <div className="mt-3"><ErrorNote>{err}</ErrorNote></div>}
            <div className="mt-3 text-[13.5px]" data-selectable>
              {out?.text != null && <div className="whitespace-pre-wrap leading-relaxed">{out.text}</div>}
              {out?.images && out.images.map((im: any, i: number) => <figure key={i}><img src={`data:image/png;base64,${im.png}`} alt="generated" className="rounded-xl" /><figcaption className="mt-1 text-[11.5px] text-subtle">seed {im.seed}</figcaption></figure>)}
              {out?.wav && <audio controls src={`data:audio/wav;base64,${out.wav}`} />}
              {out?.results && <ol className="space-y-1">{out.results.map((r: any, i: number) => <li key={i} className="flex justify-between gap-4"><span>{r.label ?? `#${r.index}`}</span><span className="font-mono text-muted">{Number(r.score).toFixed(4)}</span></li>)}</ol>}
              {out?.vectors && <pre className="code overflow-auto p-3">{`dimensions: ${out.dimensions}, normalized: ${out.normalized}\n` + out.vectors.map((v: number[]) => `[${v.map((x) => x.toFixed(4)).join(", ")}, …]`).join("\n")}</pre>}
              {out?.text === undefined && out && !out.images && !out.wav && !out.results && !out.vectors && <pre className="code overflow-auto p-3">{JSON.stringify(out, null, 2)}</pre>}
            </div>
          </GlassPanel>
        </div>
      )}
    </div>
  );
}
