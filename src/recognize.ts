// On-device piece recognition: 64 square crops -> 13-class model (empty + 12 pieces).
// The crop recipe must match ml/crops.py exactly; the model is trained on those crops.
import * as ort from "onnxruntime-web/wasm";
import { apply, homography, squareCorners, type Point } from "./homography";
import { emptyGrid, type Grid, type Piece } from "./position";

export const MAX_SIDE = 800;
export const SIDE = 0.25;
export const UP = 1.6;
export const W_IN = 48;
export const H_IN = 96;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const CLASSES = ["empty", "wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk"] as const;
/** Below this probability a square is flagged for the user to check. */
const SURE = 0.6;

export interface Recognition {
  /** In the flattened photo's orientation: row 0 is the top edge of the board in the photo. */
  grid: Grid;
  unsure: boolean[][];
  ms: number;
}

// The .wasm file is emitted by Vite next to the bundle and found via import.meta.url.
ort.env.wasm.numThreads = 1; // GitHub Pages can't enable cross-origin isolation, so no threads

let session: Promise<ort.InferenceSession> | null = null;

/** Starts downloading the model (about 11 MB, cached by the browser afterwards). */
export function loadModel(): Promise<ort.InferenceSession> {
  session ??= ort.InferenceSession.create("./models/squares.onnx", { executionProviders: ["wasm"] }).catch((err) => {
    session = null; // allow a retry, e.g. after coming back online
    throw err;
  });
  return session;
}

/** Normalized NCHW float tensor data for the 64 squares, in reading order. */
export function squareCrops(image: HTMLCanvasElement, corners: Point[]): Float32Array {
  const s = Math.min(1, MAX_SIDE / Math.max(image.width, image.height));
  const w = Math.round(image.width * s);
  const h = Math.round(image.height * s);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data;
  const m = homography(squareCorners(8), corners.map((p) => ({ x: p.x * s, y: p.y * s })));

  const plane = W_IN * H_IN;
  const out = new Float32Array(64 * 3 * plane);
  const rgb = [0, 0, 0];
  for (let sq = 0; sq < 64; sq++) {
    const r = Math.floor(sq / 8);
    const c = sq % 8;
    const base = sq * 3 * plane;
    for (let v = 0; v < H_IN; v++) {
      const by = r + ((v + 0.5) / H_IN) * (1 + UP) - UP;
      for (let u = 0; u < W_IN; u++) {
        const bx = c + ((u + 0.5) / W_IN) * (1 + 2 * SIDE) - SIDE;
        const p = apply(m, { x: bx, y: by });
        sample(px, w, h, p.x - 0.5, p.y - 0.5, rgb);
        const i = v * W_IN + u;
        for (let ch = 0; ch < 3; ch++) out[base + ch * plane + i] = (Math.round(rgb[ch]) / 255 - MEAN[ch]) / STD[ch];
      }
    }
  }
  return out;
}

/** Bilinear sample; pixels outside the photo count as black (as in training). */
function sample(px: Uint8ClampedArray, w: number, h: number, x: number, y: number, out: number[]) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  out[0] = out[1] = out[2] = 0;
  for (let dy = 0; dy <= 1; dy++)
    for (let dx = 0; dx <= 1; dx++) {
      const xi = x0 + dx;
      const yi = y0 + dy;
      if (xi < 0 || xi >= w || yi < 0 || yi >= h) continue;
      const wgt = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
      const k = (yi * w + xi) * 4;
      out[0] += px[k] * wgt;
      out[1] += px[k + 1] * wgt;
      out[2] += px[k + 2] * wgt;
    }
  out[0] = Math.min(255, out[0]);
  out[1] = Math.min(255, out[1]);
  out[2] = Math.min(255, out[2]);
}

export async function recognize(image: HTMLCanvasElement, corners: Point[]): Promise<Recognition> {
  const t0 = performance.now();
  const model = await loadModel();
  const input = new ort.Tensor("float32", squareCrops(image, corners), [64, 3, H_IN, W_IN]);
  const result = await model.run({ input });
  const logits = result.logits.data as Float32Array;
  const grid = emptyGrid();
  const unsure = Array.from({ length: 8 }, () => Array<boolean>(8).fill(false));
  const n = CLASSES.length;
  for (let sq = 0; sq < 64; sq++) {
    const row = logits.subarray(sq * n, sq * n + n);
    const max = Math.max(...row);
    let sum = 0;
    let best = 0;
    for (let k = 0; k < n; k++) {
      sum += Math.exp(row[k] - max);
      if (row[k] > row[best]) best = k;
    }
    const r = Math.floor(sq / 8);
    const c = sq % 8;
    grid[r][c] = best === 0 ? null : (CLASSES[best] as Piece);
    unsure[r][c] = 1 / sum < SURE; // probability of the winning class
  }
  return { grid, unsure, ms: performance.now() - t0 };
}
