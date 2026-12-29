import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Vite config for the VoiceGuard dashboard.
// Dev server proxies /api and /ws to the FastAPI backend so the browser can
// use relative URLs (no hard-coded localhost) — required for the Arena
// live-preview proxy environment.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    // Accept any preview/proxy host (the Arena preview host is dynamic).
    allowedHosts: true,
    proxy: {
      "/api": {
        target: process.env.VITE_API_URL || "http://localhost:8000",
        changeOrigin: true,
      },
      "/ws": {
        target: (process.env.VITE_API_URL || "http://localhost:8000")
          .replace(/^http/, "ws"),
        ws: true,
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
  },
});
