import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { analysis, hardware, runtimes } from "./fixtures";
import type { DefaultCatalogItem, DeviceSetupStatus, WorkerState } from "../lib/api";

const catalogFixture = Array.from({ length: 19 }, (_, index) => ({
  catalog: {
    id: `model-${index}`, displayName: `Model ${index}`, architecture: "llama", parameterCount: "0.6B",
    contextLength: 4096, category: index % 3 === 0 ? "general" : index % 3 === 1 ? "coding" : "reasoning", license: "Apache-2.0", resources: {},
    artifacts: Array.from({ length: index < 17 ? 4 : 1 }, (_, artifactIndex) => ({
      id: `model-${index}:Q${artifactIndex}`, quantization: `Q${artifactIndex}`, format: "gguf", filename: `model-${index}-Q${artifactIndex}.gguf`,
      source: { type: "huggingFace", repoId: `publisher/model-${index}`, revision: "a".repeat(40), path: `model-${index}-Q${artifactIndex}.gguf` },
      expectedSize: 1_000_000, expectedSha256: "b".repeat(64),
    })),
  },
  routing: { recommended: null, candidates: [], explanation: "No runtime selected in this UI fixture." },
  plan: null, loaded: false, installed: false,
})) as DefaultCatalogItem[];

const settings = {
  engine: { backend: "vulkan", auto_backend: false, allow_cpu_fallback: false, context_length: 8192, gpu_layer_overrides: {}, threads: null, flash_attention: true, kv_cache_type: "f16", use_mmap: true, precision: null, cpu_offload: false, runtime_overrides: {} },
  server: { port: 11434, lanEnabled: false, corsEnabled: true, requireAccessKey: true, startOnLaunch: true },
  shell: { darkMode: true, minimizeToTray: true, launchAtStartup: false, modelsFolder: null, lastActiveArtifactId: null, restoreOnLaunch: true },
  launchAtStartup: false,
};
let currentLocalSettings = { ...settings.server };

const mock = {
  hardware: vi.fn(async () => hardware), runtimes: vi.fn(async () => runtimes), models: vi.fn(async () => []), loaded: vi.fn(async () => ({ active: null, models: [] })),
  downloads: vi.fn(async () => []), settings: vi.fn(async () => settings), analyze: vi.fn(async () => analysis), install: vi.fn(async () => "job"),
  serverStatus: vi.fn(async () => ({ running: false, address: null, settings: currentLocalSettings, baseUrl: "http://127.0.0.1:11434/v1", lanAddresses: [], accessKey: "pa-key", firewallRule: false })),
  catalogModels: vi.fn(async () => catalogFixture), catalogDownload: vi.fn(async () => "job"),
  deviceSetupStatus: vi.fn<() => Promise<DeviceSetupStatus>>(async () => ({ deviceConfigured: false, developerApiKeyAvailable: false })),
  workerStatus: vi.fn<() => Promise<WorkerState>>(async () => ({ status: "disconnected", device_id: null, advertised_model: null, last_error: null, served: 0, reconnect_attempts: 0 })),
  workerStart: vi.fn(async () => {}), workerStop: vi.fn(async () => {}), developerApiKey: vi.fn(async () => "pn_sk_example_secret"),
  deviceSetupProvision: vi.fn(async (onProgress: (message: string) => void) => { onProgress("Creating API key..."); return { deviceConfigured: true, developerApiKeyAvailable: true, internalTestingProvisioning: true, deviceId: "device-123456789", provisioningPending: false }; }),
  deviceSetupClear: vi.fn(async () => {}),
  setServer: vi.fn(async (v: typeof currentLocalSettings) => { currentLocalSettings = v; }), rotateKey: vi.fn(async () => "pa-key"), setFirewall: vi.fn(async () => false),
  serverLog: vi.fn(async () => {}), conversations: vi.fn(async () => []), appInfo: vi.fn(async () => ({ version: "2", dataDir: "d", modelsDir: "m", serverAddress: "https://api.pocketaiserver.app/v1", buildFeatures: [] })),
  hfTokenStatus: vi.fn(async () => false), setEngine: vi.fn(async () => {}),
};
vi.mock("../lib/api", () => ({ api: new Proxy({}, { get: (_t, k: string) => (mock as any)[k] ?? vi.fn(async () => null) }), errorText: (e: unknown) => String(e) }));

import App from "../App";

beforeEach(() => {
  currentLocalSettings = { ...settings.server };
  mock.deviceSetupStatus.mockResolvedValue({ deviceConfigured: false, developerApiKeyAvailable: false });
  mock.catalogModels.mockResolvedValue(catalogFixture);
  mock.workerStatus.mockResolvedValue({ status: "disconnected", device_id: null, advertised_model: null, last_error: null, served: 0, reconnect_attempts: 0 });
  mock.developerApiKey.mockClear();
});

describe("shell", () => {
  it("renders the six primary sections and switches with Ctrl+N", async () => {
    render(<App />);
    const nav = screen.getByRole("navigation", { name: "Primary" });
    expect(within(nav).getAllByRole("button").map((b) => b.textContent)).toEqual(["Server", "Models", "Engine", "Chat", "Playground", "Settings"]);
    expect(await screen.findByText("Device Setup Required")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "4", ctrlKey: true });
    expect(await screen.findByText(/Load a language model to chat/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "5", ctrlKey: true });
    expect(await screen.findByText(/No loaded model does text generation/)).toBeInTheDocument();
  });

  it("shows the remote base URL without exposing the worker URL or device token", async () => {
    const writeText = vi.fn(async () => {});
    Object.assign(navigator, { clipboard: { writeText } });
    render(<App />);
    expect(await screen.findByText("Developer Access")).toBeInTheDocument();
    expect(screen.getByText("https://api.pocketaiserver.app/v1")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Copy API Base URL" }));
    expect(writeText).toHaveBeenCalledWith("https://api.pocketaiserver.app/v1");
    expect(document.body.textContent).not.toContain("wss://api.pocketaiserver.app/ws/worker");
    expect(document.body.textContent).not.toContain("pn_dev_");
  });

  it("opens and cancels the local administrator setup guide without inventing a pairing session", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Start Pairing" }));
    expect(await screen.findByText(/This backend has no public self-service pairing endpoint/)).toBeInTheDocument();
    expect(screen.getByText(/scripts.provision-device\.ps1/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Stop Pairing" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
  });

  it("loads all 19 catalogue entries and 70 artifact choices separately from installed models", async () => {
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Models" }));
    expect(await screen.findByText(/19 models · 70 artifacts/)).toBeInTheDocument();
    expect(screen.getAllByTestId("catalog-model-card")).toHaveLength(19);
    expect(screen.getByText("Your installed models")).toBeInTheDocument();
  });

  it("shows a catalogue error and retry action when the bundled command returns no models", async () => {
    mock.catalogModels.mockResolvedValue([]);
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Models" }));
    expect(await screen.findByText("Unable to load model catalogue")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
    expect(screen.queryByText("Loading model catalogue...")).not.toBeInTheDocument();
  });

  it("uses one-click provisioning only in the internal-testing build", async () => {
    mock.deviceSetupStatus.mockResolvedValue({ deviceConfigured: false, developerApiKeyAvailable: false, internalTestingProvisioning: true });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Set Up Device" }));
    expect(await screen.findByText("Creating API key...")).toBeInTheDocument();
    await waitFor(() => expect(mock.deviceSetupProvision).toHaveBeenCalledTimes(1));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("only shows Server Online after the native worker reports the acknowledged ready state", async () => {
    mock.deviceSetupStatus.mockResolvedValue({ deviceConfigured: true, developerApiKeyAvailable: true });
    mock.workerStatus.mockResolvedValue({ status: "readiness_pending", device_id: "device-123456789", advertised_model: "qwen3-0.6b", last_error: null, served: 0, reconnect_attempts: 0 });
    render(<App />);
    expect(await screen.findByText("Registering model readiness")).toBeInTheDocument();
    expect(screen.queryByText("Server Online")).not.toBeInTheDocument();
    mock.workerStatus.mockResolvedValue({ status: "ready", device_id: "device-123456789", advertised_model: "qwen3-0.6b", last_error: null, served: 0, reconnect_attempts: 0 });
    await waitFor(() => expect(screen.getByText("Server Online")).toBeInTheDocument(), { timeout: 3000 });
  });

  it("reveals and copies the developer API key only on request", async () => {
    const writeText = vi.fn(async () => {});
    Object.assign(navigator, { clipboard: { writeText } });
    mock.deviceSetupStatus.mockResolvedValue({ deviceConfigured: true, developerApiKeyAvailable: true });
    render(<App />);
    expect(await screen.findByText("pn_sk_••••••••••••")).toBeInTheDocument();
    expect(mock.developerApiKey).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Show key" }));
    expect(await screen.findByText("pn_sk_example_secret")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Copy API Key" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith("pn_sk_example_secret"));
  });

  it("keeps the local Require access key control responsive when enabling and disabling it", async () => {
    render(<App />);
    fireEvent.click(await screen.findByText("Advanced · Local API"));
    const toggle = await screen.findByRole("switch", { name: "Require access key" });
    expect(toggle).toHaveAttribute("aria-checked", "true");
    fireEvent.click(toggle);
    await waitFor(() => expect(toggle).toHaveAttribute("aria-checked", "false"));
    fireEvent.click(toggle);
    await waitFor(() => expect(toggle).toHaveAttribute("aria-checked", "true"));
    expect(mock.setServer).toHaveBeenCalledTimes(2);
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
