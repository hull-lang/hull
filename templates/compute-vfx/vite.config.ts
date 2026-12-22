import { hull, hullCf } from "@hull-lang/vite";
import solid from "@solidjs/vite-plugin";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [
    solid(),
    hull({ check: true }),
    hullCf({
      name: "hull-compute-vfx",
      worker: "worker/index.ts",
      runWorkerFirst: ["/api/*"],
    }),
  ],
  build: {
    outDir: "dist/public",
    emptyOutDir: true,
    target: "es2022",
  },
});
