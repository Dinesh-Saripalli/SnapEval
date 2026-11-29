import { defineConfig } from "vite";

// Relative base so the build works under https://<user>.github.io/SnapEval/
export default defineConfig({
  base: "./",
  // Pre-bundling would move ONNX Runtime away from its .wasm file, which it finds relative to itself.
  optimizeDeps: { exclude: ["onnxruntime-web"] },
});
