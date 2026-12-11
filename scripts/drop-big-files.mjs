// Cloudflare Pages rejects files over 25 MiB. The only one in the build is ONNX Runtime's WebGPU
// .wasm, which the app loads from jsDelivr instead (see src/recognize.ts), so remove it from dist/.
import { readdirSync, rmSync, statSync } from "node:fs";

const LIMIT = 25 * 1024 * 1024;
for (const name of readdirSync("dist/assets")) {
  const path = `dist/assets/${name}`;
  const size = statSync(path).size;
  if (size <= LIMIT) continue;
  if (!/^ort-wasm-simd-threaded\.asyncify-.*\.wasm$/.test(name)) {
    throw new Error(`${path} is ${size} bytes, over Cloudflare's 25 MiB limit`);
  }
  rmSync(path);
  console.log(`removed ${path} (loaded from jsDelivr instead)`);
}
