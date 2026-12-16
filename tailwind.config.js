/** Tokens ported from lib/windows_ui/theme/pa_theme.dart */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        accent: { DEFAULT: "#3F8065", light: "#6EE7A8", mint: "#A9D6C0" },
        hero: "#060707",
        danger: "#F87171",
        amber: "#FBBF24",
        canvas: "rgb(var(--canvas) / <alpha-value>)",
        ink: "rgb(var(--text) / <alpha-value>)",
        muted: "rgb(var(--text-muted) / <alpha-value>)",
        subtle: "rgb(var(--text-subtle) / <alpha-value>)",
      },
      fontFamily: {
        sans: ["Segoe UI Variable Display", "Segoe UI Variable", "Segoe UI", "Inter", "system-ui", "sans-serif"],
        mono: ["Cascadia Code", "Cascadia Mono", "Consolas", "monospace"],
      },
      borderRadius: { panel: "24px" },
    },
  },
  plugins: [],
};
