// On-device piece recognition: 64 square crops -> 13-class model (empty + 12 pieces).
// The model is ChessLens's square CNN (github.com/zeljko1611/ChessLens, MIT) fine-tuned on our
// photos. The crop recipe must match ml/crops.py exactly; see there for how it works.
import * as ort from "onnxruntime-web/wasm";
import { apply, homography, squareCorners, type Matrix, type Point } from "./homography";
import { emptyGrid, type Grid, type Piece } from "./position";

export const MAX_SIDE = 1600;
const PAD = 0.1;
const TALL = 2.0;
const BELOW = 0.05;
export const W_IN = 32;
export const H_IN = 64;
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

// The .wasm file is emitted by Vite next to the bundle and found via import.meta.url.
ort.env.wasm.numThreads = 1; // GitHub Pages can't enable cross-origin isolation, so no threads

let session: Promise<ort.InferenceSession> | null = null;

/** Starts downloading the model (about 3.4 MB, cached by the browser afterwards). */
export function loadModel(): Promise<ort.InferenceSession> {
  session ??= ort.InferenceSession.create("./models/squares.onnx", { executionProviders: ["wasm"] }).catch((err) => {
    session = null; // allow a retry, e.g. after coming back online
    throw err;
  });
  return session;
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
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(image, 0, 0, w, h);
  return { px: ctx.getImageData(0, 0, w, h).data, w, h, s };
}

/** Normalized NCHW float tensor data for the 64 squares, in reading order. */
export function squareCrops(image: HTMLCanvasElement, corners: Point[]): Float32Array {
  const { px, w, h, s } = pixels(image);
  return cropsFromPixels(px, w, h, corners.map((p) => ({ x: p.x * s, y: p.y * s })));
}

/** The crops from raw RGBA pixels; corners are in those pixels. Separate so tests can call it. */
export function cropsFromPixels(px: Uint8ClampedArray, w: number, h: number, corners: Point[]): Float32Array {
  const boxes = cropBoxes(homography(squareCorners(8), corners));
  const plane = W_IN * H_IN;
  const out = new Float32Array(64 * 3 * plane);
  const rgb = [0, 0, 0];
  const acc = [0, 0, 0];
  for (let sq = 0; sq < 64; sq++) {
    const [left, top, right, bottom] = boxes[sq];
    const base = sq * 3 * plane;
    for (let v = 0; v < H_IN; v++)
      for (let u = 0; u < W_IN; u++) {
        acc[0] = acc[1] = acc[2] = 0;
        for (let j = 0; j < K; j++) {
          const y = top + ((v + (j + 0.5) / K) / H_IN) * (bottom - top) - 0.5;
          for (let i = 0; i < K; i++) {
            const x = left + ((u + (i + 0.5) / K) / W_IN) * (right - left) - 0.5;
            sample(px, w, h, x, y, rgb);
            acc[0] += rgb[0];
            acc[1] += rgb[1];
            acc[2] += rgb[2];
          }
        }
        const k = v * W_IN + u;
        for (let ch = 0; ch < 3; ch++) out[base + ch * plane + k] = (Math.round(acc[ch] / (K * K)) / 255 - MEAN) / STD;
      }
  }
  return out;
}

/** Bilinear sample; pixels outside the photo repeat its edge (as in training). */
function sample(px: Uint8ClampedArray, w: number, h: number, x: number, y: number, out: number[]) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  out[0] = out[1] = out[2] = 0;
  for (let dy = 0; dy <= 1; dy++)
    for (let dx = 0; dx <= 1; dx++) {
      const xi = Math.min(w - 1, Math.max(0, x0 + dx));
      const yi = Math.min(h - 1, Math.max(0, y0 + dy));
      const wgt = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy);
      const k = (yi * w + xi) * 4;
      out[0] += px[k] * wgt;
      out[1] += px[k + 1] * wgt;
      out[2] += px[k + 2] * wgt;
    }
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
