import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// `npm run dev` proxies /api to the FastAPI backend on :8000 (127.0.0.1, not "localhost": Node may resolve
// localhost to ::1 on Windows while uvicorn binds IPv4 only).
// `npm run dev:mock` (mode "mock", see .env.mock) serves fake responses in the browser instead.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true },
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
