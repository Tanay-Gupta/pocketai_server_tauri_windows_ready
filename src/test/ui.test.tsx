import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { analysis, hardware, runtimes } from "./fixtures";

const settings = {
  engine: { backend: "vulkan", auto_backend: false, allow_cpu_fallback: false, context_length: 8192, gpu_layer_overrides: {}, threads: null, flash_attention: true, kv_cache_type: "f16", use_mmap: true, precision: null, cpu_offload: false, runtime_overrides: {} },
  server: { port: 11434, lanEnabled: false, corsEnabled: true, requireAccessKey: true, startOnLaunch: true },
  shell: { darkMode: true, minimizeToTray: true, launchAtStartup: false, modelsFolder: null, lastActiveArtifactId: null, restoreOnLaunch: true },
  launchAtStartup: false,
};

const mock = {
  hardware: vi.fn(async () => hardware), runtimes: vi.fn(async () => runtimes), models: vi.fn(async () => []), loaded: vi.fn(async () => ({ active: null, models: [] })),
  downloads: vi.fn(async () => []), settings: vi.fn(async () => settings), analyze: vi.fn(async () => analysis), install: vi.fn(async () => "job"),
  serverStatus: vi.fn(async () => ({ running: false, address: null, settings: settings.server, baseUrl: "http://127.0.0.1:11434/v1", lanAddresses: [], accessKey: "pa-key", firewallRule: false })),
  serverLog: vi.fn(async () => {}), conversations: vi.fn(async () => []), appInfo: vi.fn(async () => ({ version: "2", dataDir: "d", modelsDir: "m", serverAddress: "https://api.pocketaiserver.app/v1", buildFeatures: [] })),
  hfTokenStatus: vi.fn(async () => false), setEngine: vi.fn(async () => {}),
};
vi.mock("../lib/api", () => ({ api: new Proxy({}, { get: (_t, k: string) => (mock as any)[k] ?? vi.fn(async () => null) }), errorText: (e: unknown) => String(e) }));

import App from "../App";

describe("shell", () => {
  it("renders the six primary sections and switches with Ctrl+N", async () => {
    render(<App />);
    const nav = screen.getByRole("navigation", { name: "Primary" });
    expect(within(nav).getAllByRole("button").map((b) => b.textContent)).toEqual(["Server", "Models", "Engine", "Chat", "Playground", "Settings"]);
    expect(await screen.findByText(/OpenAI-compatible endpoint/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "4", ctrlKey: true });
    expect(await screen.findByText(/Load a language model to chat/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "5", ctrlKey: true });
    expect(await screen.findByText(/No loaded model does text generation/)).toBeInTheDocument();
  });

  it("server page shows only the Server address connection details", async () => {
    const writeText = vi.fn(async () => {});
    Object.assign(navigator, { clipboard: { writeText } });
    render(<App />);
    expect(await screen.findByText("Connection details")).toBeInTheDocument();
    expect(screen.getByText(/Enter this when an app asks for a Base URL, Server URL or API URL\./)).toBeInTheDocument();
    const field = screen.getByLabelText("Server address (Base URL)") as HTMLInputElement;
    expect(field.value).toBe("https://api.pocketaiserver.app/v1");
    expect(field).toHaveAttribute("readonly");
    fireEvent.click(screen.getByRole("button", { name: "Copy server address" }));
    expect(writeText).toHaveBeenCalledWith("https://api.pocketaiserver.app/v1");
  });

  it("has no pairing or controller connection controls anywhere", async () => {
    render(<App />);
    await screen.findByText("Connection details");
    for (const tab of ["1", "2", "3", "4", "5", "6"]) {
      fireEvent.keyDown(window, { key: tab, ctrlKey: true });
      await waitFor(() => expect(document.body.textContent).not.toMatch(/\bun?pair|pairing|use existing credentials|show qr|start hosting|stop hosting/i));
    }
  });
});

describe("model import", () => {
  it("analyzes a URL and shows formats, runtime reasoning, fit and blockers", async () => {
    render(<App />);
    fireEvent.keyDown(window, { key: "i", ctrlKey: true });
    const input = await screen.findByLabelText("Hugging Face URL or repository ID");
    fireEvent.change(input, { target: { value: "https://huggingface.co/datasets/x/y" } });
    expect(screen.getByText("That is a dataset, not a model.")).toBeInTheDocument();
    fireEvent.change(input, { target: { value: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF" } });
    fireEvent.click(screen.getByRole("button", { name: /Analyze/ }));
    const cards = await screen.findAllByTestId("variant");
    expect(cards).toHaveLength(2);
    expect(within(cards[0]).getByText("Experimental")).toBeInTheDocument();
    expect(within(cards[0]).getByText(/llama.cpp selected/)).toBeInTheDocument();
    expect(within(cards[0]).getByText(/Full GPU · Vulkan/)).toBeInTheDocument();
    expect(within(cards[1]).getByText(/No full-precision SafeTensors weights/)).toBeInTheDocument();
    expect(within(cards[1]).getByRole("button", { name: /Download/ })).toBeDisabled();
    fireEvent.click(within(cards[0]).getByRole("button", { name: /Download/ }));
    await waitFor(() => expect(mock.install).toHaveBeenCalledWith("k1", "gguf:q4", "llama_cpp"));
  });
});

describe("engine", () => {
  it("only enables backends a runtime reports as available", async () => {
    render(<App />);
    fireEvent.keyDown(window, { key: "3", ctrlKey: true });
    const group = await screen.findByRole("radiogroup", { name: "Compute backend" });
    const btn = (n: string) => within(group).getByRole("radio", { name: n });
    expect(btn("Vulkan")).toBeEnabled();
    expect(btn("CPU")).toBeEnabled();
    expect(btn("DirectML")).toBeEnabled();
    expect(btn("CUDA")).toBeDisabled();
    expect(screen.getAllByTestId("runtime-card")).toHaveLength(3);
    expect(screen.getByText("Not installed")).toBeInTheDocument();
  });

  it("shows per-runtime unavailable reasons, hardware details and an Automatic toggle", async () => {
    render(<App />);
    fireEvent.keyDown(window, { key: "3", ctrlKey: true });
    await screen.findByRole("radiogroup", { name: "Compute backend" });
    expect(screen.getByTestId("backend-reasons")).toHaveTextContent("this build was compiled without CUDA");
    const hw = screen.getByTestId("hardware-details");
    expect(hw).toHaveTextContent("560.94");
    expect(hw).toHaveTextContent("CUDA 12.6");
    expect(hw).toHaveTextContent("compute 8.9");
    expect(hw).toHaveTextContent("example diagnostic");
    expect(screen.getByRole("switch", { name: "Automatic backend" })).toBeInTheDocument();
  });

  it("offers CPU and CUDA Python profiles but never DirectML", async () => {
    render(<App />);
    fireEvent.keyDown(window, { key: "3", ctrlKey: true });
    const group = await screen.findByRole("radiogroup", { name: "Python profile" });
    expect(within(group).getByRole("radio", { name: "CPU" })).toBeEnabled();
    expect(within(group).getByRole("radio", { name: "NVIDIA CUDA" })).toBeEnabled();
    expect(within(group).queryByRole("radio", { name: /DirectML/i })).toBeNull();
  });
});
