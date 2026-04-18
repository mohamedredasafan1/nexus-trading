import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/status": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/pnl": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/positions": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/pairs": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/risk": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/agents": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/pause": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/halt": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/reset-circuit-breaker": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/config": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/backtest": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/mcp": { target: "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
});
