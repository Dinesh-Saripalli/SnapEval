// Renders fake board photos for detector tests: perspective, a frame, pieces and noise.
import { apply, homography, invert, squareCorners, type Point } from "../homography";
import type { Gray } from "../detect";

export interface SynthPiece {
  col: number; // 0..7, left to right in board coordinates
  row: number; // 0..7, top to bottom in board coordinates
  white: boolean;
  height?: number; // in squares; tall pieces cover squares behind them
}

export interface SynthOptions {
  width: number;
  height: number;
  /** Image positions of the 64-square area's corners, clockwise from the board's top-left. */
  corners: Point[];
  border?: number; // frame width in squares
  pieces?: SynthPiece[];
  noise?: number;
  seed?: number;
  light?: number;
  dark?: number;
}

export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function renderBoard(o: SynthOptions): Gray {
  const { width: w, height: h } = o;
  const border = o.border ?? 0.5;
  const light = o.light ?? 205;
  const dark = o.dark ?? 95;
  const rand = rng(o.seed ?? 1);
  const toImage = homography(squareCorners(8), o.corners);
  const toBoard = invert(toImage);
  const data = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const b = apply(toBoard, { x: x + 0.5, y: y + 0.5 });
      let v: number;
      if (b.x >= 0 && b.x < 8 && b.y >= 0 && b.y < 8) {
        v = (Math.floor(b.x) + Math.floor(b.y)) % 2 === 0 ? light : dark;
      } else if (b.x >= -border && b.x < 8 + border && b.y >= -border && b.y < 8 + border) {
        v = 70; // frame
      } else {
        v = 150 + 25 * Math.sin(x / 23) * Math.cos(y / 31); // table with some texture
      }
      data[y * w + x] = v;
    }
  }

  // Pieces: far rows first so nearer pieces overlap them, like in a real photo.
  const pieces = [...(o.pieces ?? [])].sort((a, b) => a.row - b.row);
  for (const p of pieces) {
    const base = apply(toImage, { x: p.col + 0.5, y: p.row + 0.7 });
    const left = apply(toImage, { x: p.col + 0.15, y: p.row + 0.7 });
    const right = apply(toImage, { x: p.col + 0.85, y: p.row + 0.7 });
    const radius = Math.hypot(right.x - left.x, right.y - left.y) / 2;
    const tall = (p.height ?? 0.8) * radius * 2.2;
    const shade = p.white ? 240 : 25;
    const x0 = Math.max(0, Math.floor(base.x - radius - 1));
    const x1 = Math.min(w - 1, Math.ceil(base.x + radius + 1));
    const y0 = Math.max(0, Math.floor(base.y - tall - radius - 1));
    const y1 = Math.min(h - 1, Math.ceil(base.y + radius * 0.5 + 1));
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        // A vertical capsule standing on the base point.
        const cy = Math.min(base.y, Math.max(base.y - tall, y));
        if (Math.hypot(x - base.x, (y - cy) * (y > base.y ? 2 : 1)) <= radius) data[y * w + x] = shade;
      }
  }

  const noise = o.noise ?? 6;
  for (let i = 0; i < data.length; i++) data[i] = Math.max(0, Math.min(255, data[i] + (rand() - 0.5) * 2 * noise));
  return { width: w, height: h, data };
}

/** Pieces of the starting position. */
export function startPieces(height = 0.8): SynthPiece[] {
  const out: SynthPiece[] = [];
  for (let col = 0; col < 8; col++) {
    out.push({ col, row: 0, white: false, height: height * 1.3 });
    out.push({ col, row: 1, white: false, height });
    out.push({ col, row: 6, white: true, height });
    out.push({ col, row: 7, white: true, height: height * 1.3 });
  }
  return out;
}
