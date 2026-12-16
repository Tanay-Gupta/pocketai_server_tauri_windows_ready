/// <reference types="vitest" />
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const diagnostic = loadEnv(mode, ".", "POCKETAI_").POCKETAI_DIAGNOSTIC === "1";
  return {
    plugins: [react()],
    clearScreen: false,
    server: { port: 1420, strictPort: true },
    build: { target: "es2022", sourcemap: diagnostic, chunkSizeWarningLimit: 1200 },
    test: { environment: "jsdom", setupFiles: ["src/test/setup.ts"], globals: true },
  };
});
