// Perspective mapping between the photo and a flat, square board.
export type Point = { x: number; y: number };
/** 3x3 matrix, row-major. */
export type Matrix = number[];

/** Homography that maps each src[i] to dst[i] (4 point pairs). */
export function homography(src: Point[], dst: Point[]): Matrix {
  const A: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const { x, y } = src[i];
    const { x: u, y: v } = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u]);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  }
  const h = solve(A);
  return [...h, 1];
}

/**
 * Least-squares homography mapping src[i] to dst[i] for 4 or more pairs.
 * Points are normalized first (Hartley) so the solve stays well conditioned.
 */
export function fitHomography(src: Point[], dst: Point[]): Matrix {
  if (src.length < 4 || src.length !== dst.length) throw new Error("need 4+ point pairs");
  const ns = normalizer(src);
  const nd = normalizer(dst);
  const s = src.map((p) => apply(ns, p));
  const d = dst.map((p) => apply(nd, p));
  // Normal equations (A^T A) h = A^T b with h9 = 1.
  const AtA = Array.from({ length: 8 }, () => new Array<number>(9).fill(0));
  const addRow = (row: number[], rhs: number) => {
    for (let i = 0; i < 8; i++) {
      for (let j = 0; j < 8; j++) AtA[i][j] += row[i] * row[j];
      AtA[i][8] += row[i] * rhs;
    }
  };
  for (let i = 0; i < s.length; i++) {
    const { x, y } = s[i];
    const { x: u, y: v } = d[i];
    addRow([x, y, 1, 0, 0, 0, -u * x, -u * y], u);
    addRow([0, 0, 0, x, y, 1, -v * x, -v * y], v);
  }
  const hn = [...solve(AtA), 1];
  // Undo the normalization: H = nd^-1 * Hn * ns
  return normalize(multiply(multiply(invert(nd), hn), ns));
}

function normalizer(pts: Point[]): Matrix {
  const cx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
  const cy = pts.reduce((a, p) => a + p.y, 0) / pts.length;
  const md = pts.reduce((a, p) => a + Math.hypot(p.x - cx, p.y - cy), 0) / pts.length || 1;
  const k = Math.SQRT2 / md;
  return [k, 0, -k * cx, 0, k, -k * cy, 0, 0, 1];
}

export function multiply(a: Matrix, b: Matrix): Matrix {
  const out = new Array<number>(9).fill(0);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++)
      for (let k = 0; k < 3; k++) out[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
  return out;
}

export function invert(m: Matrix): Matrix {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-15) throw new Error("matrix is singular");
  const inv = [
    A, -(b * i - c * h), b * f - c * e,
    B, a * i - c * g, -(a * f - c * d),
    C, -(a * h - b * g), a * e - b * d,
  ];
  return inv.map((v) => v / det);
}

function normalize(m: Matrix): Matrix {
  return m.map((v) => v / m[8]);
}

export function apply(m: Matrix, p: Point): Point {
  const w = m[6] * p.x + m[7] * p.y + m[8];
  return { x: (m[0] * p.x + m[1] * p.y + m[2]) / w, y: (m[3] * p.x + m[4] * p.y + m[5]) / w };
}

/** Gaussian elimination with partial pivoting on an augmented n x (n+1) matrix. */
function solve(A: number[][]): number[] {
  const n = A.length;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
    if (Math.abs(A[pivot][col]) < 1e-12) throw new Error("corners are degenerate");
    [A[col], A[pivot]] = [A[pivot], A[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r][col] / A[col][col];
      for (let k = col; k <= n; k++) A[r][k] -= f * A[col][k];
    }
  }
  return A.map((row, i) => row[n] / row[i]);
}

/** Four points sorted clockwise on screen, starting from the one nearest the image's top-left. */
export function orderClockwise(points: Point[]): Point[] {
  const cx = points.reduce((s, p) => s + p.x, 0) / 4;
  const cy = points.reduce((s, p) => s + p.y, 0) / 4;
  const byAngle = [...points].sort((a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx));
  let start = 0;
  byAngle.forEach((p, i) => {
    if (p.x + p.y < byAngle[start].x + byAngle[start].y) start = i;
  });
  return [0, 1, 2, 3].map((i) => byAngle[(start + i) % 4]);
}

/** Square corners in order top-left, top-right, bottom-right, bottom-left. */
export function squareCorners(size: number): Point[] {
  return [
    { x: 0, y: 0 },
    { x: size, y: 0 },
    { x: size, y: size },
    { x: 0, y: size },
  ];
}

/**
 * Draw the board region of `source` (bounded by `corners`, clockwise from top-left)
 * flattened into a size x size canvas.
 */
export function warpBoard(source: CanvasImageSource & { width: number; height: number }, corners: Point[], size: number): HTMLCanvasElement {
  const srcCanvas = document.createElement("canvas");
  srcCanvas.width = source.width;
  srcCanvas.height = source.height;
  const sctx = srcCanvas.getContext("2d", { willReadFrequently: true })!;
  sctx.drawImage(source, 0, 0);
  const src = sctx.getImageData(0, 0, srcCanvas.width, srcCanvas.height);

  const out = document.createElement("canvas");
  out.width = out.height = size;
  const octx = out.getContext("2d")!;
  const dst = octx.createImageData(size, size);
  // Map each output pixel back into the photo.
  const m = homography(squareCorners(size), corners);
  const sw = src.width;
  const sh = src.height;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const p = apply(m, { x: x + 0.5, y: y + 0.5 });
      const sx = Math.min(sw - 1, Math.max(0, Math.round(p.x)));
      const sy = Math.min(sh - 1, Math.max(0, Math.round(p.y)));
      const si = (sy * sw + sx) * 4;
      const di = (y * size + x) * 4;
      dst.data[di] = src.data[si];
      dst.data[di + 1] = src.data[si + 1];
      dst.data[di + 2] = src.data[si + 2];
      dst.data[di + 3] = 255;
    }
  }
  octx.putImageData(dst, 0, 0);
  return out;
}

/**
 * Roughly how high the camera was above the board, in degrees (90 = straight down), from where the
 * board's corners appear. Assumes a typical phone main camera (focal length about 0.8x the photo's
 * long side); a few degrees off is fine for advice.
 */
export function cameraElevation(corners: Point[], width: number, height: number): number {
  const m = homography(squareCorners(1), corners);
  const f = 0.8 * Math.max(width, height);
  // Columns of K^-1 H are the board's x and y axes in camera space (up to scale).
  const col = (j: number) => [(m[j] - (width / 2) * m[6 + j]) / f, (m[3 + j] - (height / 2) * m[6 + j]) / f, m[6 + j]];
  const unit = (v: number[]) => v.map((x) => x / Math.hypot(...v));
  const a = unit(col(0));
  const b = unit(col(1));
  const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; // board's normal
  const nz = n[2] / Math.hypot(...n);
  return 90 - (Math.acos(Math.min(1, Math.abs(nz))) * 180) / Math.PI;
}
