// On-device piece recognition: 64 square crops -> 13-class model (empty + 12 pieces).
// The model is ChessLens's square CNN (github.com/zeljko1611/ChessLens, MIT) fine-tuned on our
// photos. The crop recipe must match ml/crops.py exactly; see there for how it works.
import type * as Ort from "onnxruntime-web";
import { apply, homography, squareCorners, type Matrix, type Point } from "./homography";
import { decodeBoard } from "./decode";
import { emptyGrid, type Grid, type Piece } from "./position";

export const MAX_SIDE = 1600;
const PAD = 0.1;
const TALL = 2.0;
const BELOW = 0.05;
/** Crop size in pixels: width, and height = 2 x width. */
export interface Size {
  w: number;
  h: number;
}
/** On the GPU, bigger crops: 48 x 96 makes about 15% fewer mistakes than 32 x 64 on held-out photos. */
const GPU_SIZE: Size = { w: 48, h: 96 };
/** On the CPU, the small crops keep phones without WebGPU at about the old speed. */
export const CPU_SIZE: Size = { w: 32, h: 64 };
const K = 3;
const MEAN = 0.5;
const STD = 0.25;
const CLASSES = ["empty", "wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk"] as const;
/** Below this probability a square is flagged for the user to check. */
const SURE = 0.6;

export interface Recognition {
  /** In the flattened photo's orientation: row 0 is the top edge of the board in the photo. */
  grid: Grid;
  unsure: boolean[][];
  ms: number;
}

// Phones and laptops with WebGPU run the model on the GPU (about 100x faster than the CPU path
// on our test laptop); others use WebAssembly. Each build is a separate chunk, so a device only
// downloads the one it uses. The .wasm files are emitted by Vite and found via import.meta.url.
type Loaded = { ort: typeof Ort; session: Ort.InferenceSession; backend: "webgpu" | "wasm"; size: Size };
let loaded: Promise<Loaded> | null = null;

async function hasWebGpu(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    return !!gpu && !!(await gpu.requestAdapter());
  } catch {
    return false;
  }
}

async function create(): Promise<Loaded> {
  // ?cpu in the address forces WebAssembly, for comparing results or working around a bad GPU driver.
  if (!new URLSearchParams(location.search).has("cpu") && (await hasWebGpu())) {
    try {
      const ort = await import("onnxruntime-web/webgpu");
      // This runtime's .wasm (28.7 MB) is over Cloudflare Pages' 25 MiB file limit, so it comes from
      // jsDelivr's copy of the same npm release; scripts/drop-big-files.mjs keeps it out of dist/.
      ort.env.wasm.wasmPaths = {
        wasm: `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ort.env.versions.web}/dist/ort-wasm-simd-threaded.asyncify.wasm`,
      };
      const { w, h } = GPU_SIZE;
      const session = await ort.InferenceSession.create("./models/squares48.onnx", { executionProviders: ["webgpu"] });
      // The first run compiles the GPU shaders (about 0.6 s); do it now, while the board is being found.
      // Same batch shape as real use (photo + mirror), so nothing is recompiled later.
      await session.run({ input: new ort.Tensor("float32", new Float32Array(128 * 3 * h * w), [128, 3, h, w]) });
      return { ort, session, backend: "webgpu", size: GPU_SIZE };
    } catch (err) {
      console.warn("WebGPU failed, using WebAssembly", err);
    }
  }
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = 1; // GitHub Pages can't enable cross-origin isolation, so no threads
  // The 8-bit copy of the small model: 1.6x faster on the CPU, and the same answer on 99.98% of squares.
  const session = await ort.InferenceSession.create("./models/squares-q8.onnx", { executionProviders: ["wasm"] });
  return { ort, session, backend: "wasm", size: CPU_SIZE };
}

/** Starts downloading the runtime and model (cached by the browser afterwards). */
export function loadModel(): Promise<Loaded> {
  loaded ??= create().catch((err) => {
    loaded = null; // allow a retry, e.g. after coming back online
    throw err;
  });
  return loaded;
}

/** Left, top, right, bottom of each square's crop in photo pixels (reading order). */
export function cropBoxes(m: Matrix): number[][] {
  const pts: Point[][] = [];
  for (let r = 0; r <= 8; r++) {
    pts.push([]);
    for (let c = 0; c <= 8; c++) pts[r].push(apply(m, { x: c, y: r }));
  }
  const boxes: number[][] = [];
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++) {
      const q = [pts[r][c], pts[r][c + 1], pts[r + 1][c + 1], pts[r + 1][c]];
      const x0 = Math.min(...q.map((p) => p.x));
      const x1 = Math.max(...q.map((p) => p.x));
      const bottom = Math.max(...q.map((p) => p.y));
      const w = x1 - x0;
      const p = PAD * w;
      boxes.push([x0 - p, bottom - TALL * (w + 2 * p), x1 + p, bottom + BELOW * w]);
    }
  return boxes;
}

/** RGBA pixels of the photo, downscaled so its longer side is at most MAX_SIDE. */
function pixels(image: HTMLCanvasElement): { px: Uint8ClampedArray; w: number; h: number; s: number } {
  const s = Math.min(1, MAX_SIDE / Math.max(image.width, image.height));
  const w = Math.round(image.width * s);
  const h = Math.round(image.height * s);
  if (s === 1) return { px: image.getContext("2d")!.getImageData(0, 0, w, h).data, w, h, s }; // already small enough
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(image, 0, 0, w, h);
  return { px: ctx.getImageData(0, 0, w, h).data, w, h, s };
}

/** Normalized NCHW float tensor data for the 64 squares, in reading order. */
export function squareCrops(image: HTMLCanvasElement, corners: Point[], size: Size = CPU_SIZE): Float32Array {
  const { px, w, h, s } = pixels(image);
  return cropsFromPixels(px, w, h, corners.map((p) => ({ x: p.x * s, y: p.y * s })), size);
}

/** The crops from raw RGBA pixels; corners are in those pixels. Separate so tests can call it.
 * Same arithmetic as the straightforward per-sample loop (bilinear, edge clamped, K x K average),
 * but the sample positions, which depend on only one axis each, are worked out once per square. */
export function cropsFromPixels(px: Uint8ClampedArray, w: number, h: number, corners: Point[], size: Size = CPU_SIZE): Float32Array {
  const { w: W_IN, h: H_IN } = size;
  const boxes = cropBoxes(homography(squareCorners(8), corners));
  const plane = W_IN * H_IN;
  const out = new Float32Array(64 * 3 * plane);
  const nx = W_IN * K;
  const ny = H_IN * K;
  const xa = new Int32Array(nx), xb = new Int32Array(nx), wx0 = new Float64Array(nx), wx1 = new Float64Array(nx);
  const ya = new Int32Array(ny), yb = new Int32Array(ny), wy0 = new Float64Array(ny), wy1 = new Float64Array(ny);
  const axis = (lo: number, hi: number, n: number, size: number, a: Int32Array, b: Int32Array, w0: Float64Array, w1: Float64Array, stride: number) => {
    for (let t = 0; t < n * K; t++) {
      const q = lo + ((Math.floor(t / K) + ((t % K) + 0.5) / K) / n) * (hi - lo) - 0.5;
      const f = Math.floor(q);
      a[t] = Math.min(size - 1, Math.max(0, f)) * stride;
      b[t] = Math.min(size - 1, Math.max(0, f + 1)) * stride;
      w1[t] = q - f;
      w0[t] = 1 - (q - f);
    }
  };
  const acc = new Float64Array(3 * W_IN);
  for (let sq = 0; sq < 64; sq++) {
    const [left, top, right, bottom] = boxes[sq];
    axis(left, right, W_IN, w, xa, xb, wx0, wx1, 4);
    axis(top, bottom, H_IN, h, ya, yb, wy0, wy1, w * 4);
    const base = sq * 3 * plane;
    for (let v = 0; v < H_IN; v++) {
      // Walk each sample row of the photo once, left to right (cache friendly); each output pixel
      // still adds its K x K samples in the same order as before, so the values are unchanged.
      acc.fill(0);
      for (let j = v * K; j < v * K + K; j++) {
        const ra = ya[j], rb = yb[j], fy0 = wy0[j], fy1 = wy1[j];
        for (let u = 0; u < W_IN; u++) {
          let r = acc[3 * u], g = acc[3 * u + 1], bl = acc[3 * u + 2];
          for (let i = u * K; i < u * K + K; i++) {
            const ca = xa[i], cb = xb[i], fx0 = wx0[i], fx1 = wx1[i];
            const k00 = ra + ca, k01 = ra + cb, k10 = rb + ca, k11 = rb + cb;
            const w00 = fx0 * fy0, w01 = fx1 * fy0, w10 = fx0 * fy1, w11 = fx1 * fy1;
            r += px[k00] * w00 + px[k01] * w01 + px[k10] * w10 + px[k11] * w11;
            g += px[k00 + 1] * w00 + px[k01 + 1] * w01 + px[k10 + 1] * w10 + px[k11 + 1] * w11;
            bl += px[k00 + 2] * w00 + px[k01 + 2] * w01 + px[k10 + 2] * w10 + px[k11 + 2] * w11;
          }
          acc[3 * u] = r;
          acc[3 * u + 1] = g;
          acc[3 * u + 2] = bl;
        }
      }
      for (let u = 0; u < W_IN; u++) {
        const k = base + v * W_IN + u;
        out[k] = (Math.round(acc[3 * u] / (K * K)) / 255 - MEAN) / STD;
        out[k + plane] = (Math.round(acc[3 * u + 1] / (K * K)) / 255 - MEAN) / STD;
        out[k + 2 * plane] = (Math.round(acc[3 * u + 2] / (K * K)) / 255 - MEAN) / STD;
      }
    }
  }
  return out;
}

/** Mirror images of the crops (left-right), which the model also sees during training. */
function mirrored(x: Float32Array, W_IN: number): Float32Array {
  const out = new Float32Array(x.length);
  for (let row = 0; row < x.length / W_IN; row++)
    for (let u = 0; u < W_IN; u++) out[row * W_IN + u] = x[row * W_IN + W_IN - 1 - u];
  return out;
}

/** Softmax of each square's 13 logits; with two passes (photo and mirror), their average. */
function probabilities(logits: Float32Array, passes: number): Float32Array {
  const n = CLASSES.length;
  const probs = new Float32Array(64 * n);
  for (let p = 0; p < passes; p++)
    for (let sq = 0; sq < 64; sq++) {
      const row = logits.subarray((p * 64 + sq) * n, (p * 64 + sq + 1) * n);
      const max = Math.max(...row);
      let sum = 0;
      for (let k = 0; k < n; k++) sum += Math.exp(row[k] - max);
      for (let k = 0; k < n; k++) probs[sq * n + k] += Math.exp(row[k] - max) / sum / passes;
    }
  return probs;
}

export async function recognize(image: HTMLCanvasElement, corners: Point[]): Promise<Recognition> {
  const t0 = performance.now();
  const { ort, session, backend, size } = await loadModel();
  const crops = squareCrops(image, corners, size);
  // On the GPU the mirror pass is nearly free and fixes about 1 error in 12; on the CPU it would double the wait.
  const passes = backend === "webgpu" ? 2 : 1;
  const batch = passes === 2 ? new Float32Array(crops.length * 2) : crops;
  if (passes === 2) {
    batch.set(crops);
    batch.set(mirrored(crops, size.w), crops.length);
  }
  const result = await session.run({ input: new ort.Tensor("float32", batch, [64 * passes, 3, size.h, size.w]) });
  const probs = probabilities((await result.logits.getData()) as Float32Array, passes);
  const chosen = decodeBoard(probs);
  const grid = emptyGrid();
  const unsure = Array.from({ length: 8 }, () => Array<boolean>(8).fill(false));
  for (let sq = 0; sq < 64; sq++) {
    const r = Math.floor(sq / 8);
    const c = sq % 8;
    grid[r][c] = chosen[sq] === 0 ? null : (CLASSES[chosen[sq]] as Piece);
    unsure[r][c] = probs[sq * CLASSES.length + chosen[sq]] < SURE;
  }
  return { grid, unsure, ms: performance.now() - t0 };
}

/** What to tell the user when the recognizer won't start. */
export function recognizerHelp(err: unknown): string {
  if (!navigator.onLine) return "Couldn't load the piece recognizer: you seem to be offline.";
  const detail = String((err as Error)?.message ?? err).slice(0, 120);
  // Hardened browsers such as GrapheneOS's Vanadium turn off the JavaScript JIT by default, which
  // leaves WebAssembly without SIMD (or without WebAssembly at all), and the recognizer needs it.
  return (
    `Couldn't start the piece recognizer (${detail}). ` +
    "If your browser blocks JavaScript JIT or WebAssembly (Vanadium on GrapheneOS does by default), " +
    "allow JavaScript JIT for this site in its site settings and reload."
  );
}
