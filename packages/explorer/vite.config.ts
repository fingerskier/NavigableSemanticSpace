import { defineConfig } from "vite";

// Relative base so the build works at any path (GitHub Pages serves it under /NavigableSemanticSpace/).
export default defineConfig({ base: "./", build: { target: "es2022", chunkSizeWarningLimit: 1200 } });
