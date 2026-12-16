import { bytes, duration, formatLabel, hardwarePill } from "../lib/format";
import { checkHfInput } from "../lib/hf";
import { hardware } from "./fixtures";

describe("checkHfInput mirrors the Rust parser", () => {
  it.each([
    ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"],
    ["https://huggingface.co/owner/repository", "owner/repository"],
    ["https://huggingface.co/owner/repository/tree/main", "owner/repository"],
    ["https://huggingface.co/owner/repository/blob/main/model.safetensors", "owner/repository"],
    ["https://huggingface.co/owner/repository/resolve/main/model.gguf", "owner/repository"],
    ["huggingface.co/gpt2", "gpt2"],
  ])("accepts %s", (input, repo) => {
    const r = checkHfInput(input);
    expect(r.ok).toBe(true);
    if (r.ok) expect(r.repoId).toBe(repo);
  });
  it("captures the selected file", () => {
    const r = checkHfInput("https://huggingface.co/o/r/resolve/abc123/sub/m.gguf");
    expect(r).toEqual({ ok: true, repoId: "o/r", revision: "abc123", file: "sub/m.gguf" });
  });
  it.each([
    ["", "Paste"], ["http://huggingface.co/o/r", "HTTPS"], ["https://evil.com/o/r", "huggingface.co"],
    ["https://huggingface.co/datasets/o/r", "dataset"], ["https://huggingface.co/spaces/o/r", "Space"],
    ["https://huggingface.co/o/r/blob/main", "file path"], ["a/b/c", "not valid"], ["../x", "not valid"],
  ])("rejects %s", (input, why) => {
    const r = checkHfInput(input);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.reason).toContain(why);
  });
});

describe("format helpers", () => {
  it("formats bytes and durations", () => {
    expect(bytes(512)).toBe("512 B");
    expect(bytes(1536)).toBe("1.5 KB");
    expect(bytes(8 * 1024 ** 3, 0)).toBe("8 GB");
    expect(bytes(null)).toBe("—");
    expect(duration(75)).toBe("1m 15s");
    expect(duration(3700)).toBe("1h 1m");
  });
  it("labels formats", () => {
    expect(formatLabel({ kind: "safe_tensors" })).toBe("SafeTensors");
    expect(formatLabel({ kind: "py_torch" })).toBe("PyTorch (pickle)");
    expect(formatLabel({ kind: "other", name: "MLX" })).toBe("MLX");
  });
  it("builds the hardware pill like the Flutter title bar", () => {
    expect(hardwarePill(hardware)).toBe("RTX 4060 Laptop GPU · 8 GB");
    expect(hardwarePill({ gpus: [], total_ram_bytes: 16 * 1024 ** 3 })).toBe("CPU · 16 GB RAM");
  });
});
