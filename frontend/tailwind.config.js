/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        // cybersecurity dark palette
        vg: {
          bg: "#070b12",
          panel: "#0d1421",
          panel2: "#121b2b",
          edge: "#1e2a3d",
          line: "#243246",
          muted: "#6b7a92",
          text: "#dbe4f0",
          accent: "#38bdf8",
          accent2: "#22d3ee",
          ok: "#22c55e",
          warn: "#f59e0b",
          danger: "#f43f5e",
          crit: "#ef4444",
          verify: "#a78bfa",
        },
      },
      fontFamily: {
        sans: [
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "Roboto",
          "Helvetica Neue",
          "Arial",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Consolas",
          "monospace",
        ],
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(56,189,248,0.25), 0 0 24px rgba(56,189,248,0.15)",
      },
      keyframes: {
        pulseRing: {
          "0%,100%": { opacity: "0.4" },
          "50%": { opacity: "1" },
        },
        scan: {
          "0%": { transform: "translateY(-100%)" },
          "100%": { transform: "translateY(100%)" },
        },
      },
      animation: {
        pulseRing: "pulseRing 1.8s ease-in-out infinite",
        scan: "scan 3s linear infinite",
      },
    },
  },
  plugins: [],
};
