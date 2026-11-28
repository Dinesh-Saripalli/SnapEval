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
