import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The build goes where FastAPI serves it, so running the app needs Python only.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../app/static", emptyOutDir: true },
  server: { proxy: { "/api": "http://localhost:7860" } },
});
