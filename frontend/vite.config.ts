import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The dashboard is served by the same FastAPI process that serves /api, so the
// build has no base path: index.html at "/", assets beside it. `npm run dev`
// proxies /api to the running `graile serve` so the dev server shows real data.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist", emptyOutDir: true },
  server: {
    proxy: {
      "/api": { target: "http://127.0.0.1:8765", changeOrigin: false },
    },
  },
});
