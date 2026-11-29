// Finds the 64-square area in a photo without any ML:
// edges -> Hough lines -> two line families -> best-fitting 9x9 lattice -> pick the 8x8 window.
import { apply, fitHomography, homography, invert, orderClockwise, type Matrix, type Point } from "./homography";

export interface Gray {
  width: number;
  height: number;
  data: Float32Array;
}

export interface Detection {
  /** Corners of the 64 squares in input-image pixels, clockwise from top-left. */
  corners: Point[];
  /** Lattice lines found inside the chosen window (out of 9) in each direction. */
  rows: number;
  cols: number;
  /** How strongly the 8x8 cells alternate light/dark, 0..1. */
  checker: number;
  /** True when the result is trustworthy enough to skip the manual corner step. */
  ok: boolean;
}

interface Line {
  theta: number; // normal angle (radians); line is x cos + y sin = rho, centred coordinates
  rho: number;
  votes: number;
}

const DEG = Math.PI / 180;

/** Grayscale copy of a canvas, downscaled so its long side is at most maxSide. */
export function grayFromCanvas(canvas: HTMLCanvasElement, maxSide = 640): { gray: Gray; scale: number } {
  const scale = Math.min(1, maxSide / Math.max(canvas.width, canvas.height));
  const w = Math.round(canvas.width * scale);
  const h = Math.round(canvas.height * scale);
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(canvas, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const data = new Float32Array(w * h);
  for (let i = 0; i < data.length; i++) data[i] = 0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2];
  return { gray: { width: w, height: h, data }, scale };
}

export function detectBoard(img: Gray): Detection | null {
  const blurred = blur(img);
  const edges = edgeMap(blurred);
  const lines = houghLines(edges, img.width, img.height);
  const families = splitFamilies(lines);
  if (!families) return null;
  const [rowsLines, colsLines] = families;
  const fit = fitLattice(rowsLines, colsLines, img.width, img.height);
  if (!fit) return null;
  return chooseWindow(fit, blurred, toEdgeMap(edges, img.width, img.height));
}

// ---------- image filtering ----------

function blur(img: Gray): Gray {
  const { width: w, height: h, data } = img;
  const k = [1, 4, 6, 4, 1];
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -2; i <= 2; i++) s += k[i + 2] * data[y * w + Math.min(w - 1, Math.max(0, x + i))];
      tmp[y * w + x] = s / 16;
    }
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let i = -2; i <= 2; i++) s += k[i + 2] * tmp[Math.min(h - 1, Math.max(0, y + i)) * w + x];
      out[y * w + x] = s / 16;
    }
  return { width: w, height: h, data: out };
}

interface EdgePixel {
  x: number;
  y: number;
  angle: number; // gradient direction mod pi
}

/** Thin edges: Sobel magnitude, non-maximum suppression, threshold relative to the image. */
function edgeMap(img: Gray): EdgePixel[] {
  const { width: w, height: h, data: d } = img;
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  const mag = new Float32Array(w * h);
  let max = 0;
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const a = d[i - w - 1], b = d[i - w], c = d[i - w + 1];
      const l = d[i - 1], r = d[i + 1];
      const e = d[i + w - 1], f = d[i + w], g = d[i + w + 1];
      gx[i] = c + 2 * r + g - a - 2 * l - e;
      gy[i] = e + 2 * f + g - a - 2 * b - c;
      mag[i] = Math.hypot(gx[i], gy[i]);
      if (mag[i] > max) max = mag[i];
    }
  if (max === 0) return [];
  // 98th percentile of the magnitude via a histogram.
  const bins = 256;
  const hist = new Uint32Array(bins);
  for (let i = 0; i < mag.length; i++) hist[Math.min(bins - 1, Math.floor((mag[i] / max) * bins))]++;
  let acc = 0;
  let p98 = max;
  for (let b = 0; b < bins; b++) {
    acc += hist[b];
    if (acc >= mag.length * 0.98) {
      p98 = ((b + 1) / bins) * max;
      break;
    }
  }
  const t = Math.max(12, 0.3 * p98);

  const out: EdgePixel[] = [];
  for (let y = 2; y < h - 2; y++)
    for (let x = 2; x < w - 2; x++) {
      const i = y * w + x;
      const m = mag[i];
      if (m < t) continue;
      // Compare with neighbours along the gradient direction.
      const ang = Math.atan2(gy[i], gx[i]);
      const dx = Math.round(Math.cos(ang));
      const dy = Math.round(Math.sin(ang));
      if (m < mag[i + dy * w + dx] || m < mag[i - dy * w - dx]) continue;
      out.push({ x, y, angle: ((ang % Math.PI) + Math.PI) % Math.PI });
    }
  return out;
}

// ---------- Hough lines ----------

const THETA_BINS = 180;
const VOTE_SPREAD = 6; // each edge votes only for line angles near its own gradient direction

function houghLines(edges: EdgePixel[], w: number, h: number): Line[] {
  const cx = w / 2;
  const cy = h / 2;
  const D = Math.ceil(Math.hypot(w, h) / 2) + 1;
  const R = 2 * D + 1;
  const acc = new Int32Array(THETA_BINS * R);
  const cos = new Float64Array(THETA_BINS);
  const sin = new Float64Array(THETA_BINS);
  for (let t = 0; t < THETA_BINS; t++) {
    cos[t] = Math.cos(t * DEG);
    sin[t] = Math.sin(t * DEG);
  }
  for (const e of edges) {
    const x = e.x - cx;
    const y = e.y - cy;
    const t0 = Math.round(e.angle / DEG);
    for (let dt = -VOTE_SPREAD; dt <= VOTE_SPREAD; dt++) {
      const t = (((t0 + dt) % THETA_BINS) + THETA_BINS) % THETA_BINS;
      const rho = Math.round(x * cos[t] + y * sin[t]);
      acc[t * R + rho + D]++;
    }
  }

  // Votes of a bin, treating theta as wrapping (theta+180 is the same line with -rho).
  const at = (t: number, r: number) => {
    if (t < 0) {
      t += THETA_BINS;
      r = -r;
    } else if (t >= THETA_BINS) {
      t -= THETA_BINS;
      r = -r;
    }
    if (r < -D || r > D) return 0;
    return acc[t * R + r + D];
  };

  let peak = 0;
  for (let i = 0; i < acc.length; i++) if (acc[i] > peak) peak = acc[i];
  const minVotes = Math.max(20, 0.2 * peak);
  const found: Line[] = [];
  for (let t = 0; t < THETA_BINS; t++)
    for (let r = -D; r <= D; r++) {
      const v = acc[t * R + r + D];
      if (v < minVotes) continue;
      let isMax = true;
      for (let dt = -3; dt <= 3 && isMax; dt++)
        for (let dr = -4; dr <= 4; dr++) {
          if (!dt && !dr) continue;
          const u = at(t + dt, r + dr);
          if (u > v || (u === v && (dt < 0 || (dt === 0 && dr < 0)))) {
            isMax = false;
            break;
          }
        }
      if (isMax) found.push({ theta: t * DEG, rho: r, votes: v });
    }
  found.sort((a, b) => b.votes - a.votes);
  return found.slice(0, 80);
}

// ---------- line families ----------

function angleDiff(a: number, b: number): number {
  // difference between two line directions, in [0, pi/2]
  const d = Math.abs(a - b) % Math.PI;
  return Math.min(d, Math.PI - d);
}

/** Split lines into the two grid directions; returns each family sorted across the board. */
function splitFamilies(lines: Line[]): [Line[], Line[]] | null {
  if (lines.length < 6) return null;
  // k-means (k=2) on doubled angles, so theta and theta+180 coincide.
  let c1 = lines[0].theta;
  let c2 = lines.reduce((best, l) => (angleDiff(l.theta, c1) > angleDiff(best.theta, c1) ? l : best)).theta;
  let groups: [Line[], Line[]] = [[], []];
  for (let iter = 0; iter < 10; iter++) {
    groups = [[], []];
    for (const l of lines) groups[angleDiff(l.theta, c1) <= angleDiff(l.theta, c2) ? 0 : 1].push(l);
    c1 = meanAngle(groups[0]) ?? c1;
    c2 = meanAngle(groups[1]) ?? c2;
  }
  if (angleDiff(c1, c2) < 30 * DEG) return null;
  const fams = [align(groups[0], c1), align(groups[1], c2)].map(dedupe);
  if (fams[0].length < 3 || fams[1].length < 3) return null;
  return [fams[0], fams[1]];
}

function meanAngle(lines: Line[]): number | null {
  if (!lines.length) return null;
  let sx = 0;
  let sy = 0;
  for (const l of lines) {
    sx += l.votes * Math.cos(2 * l.theta);
    sy += l.votes * Math.sin(2 * l.theta);
  }
  return Math.atan2(sy, sx) / 2;
}

/** Make every normal point the same way as the family mean, so rho orders lines across the board. */
function align(lines: Line[], mean: number): Line[] {
  return lines
    .filter((l) => angleDiff(l.theta, mean) < 40 * DEG)
    .map((l) => (Math.cos(l.theta - mean) < 0 ? { theta: l.theta + Math.PI, rho: -l.rho, votes: l.votes } : l))
    .sort((a, b) => a.rho - b.rho);
}

function dedupe(lines: Line[]): Line[] {
  const out: Line[] = [];
  for (const l of lines) {
    const prev = out[out.length - 1];
    if (prev && Math.abs(prev.rho - l.rho) < 5 && angleDiff(prev.theta, l.theta) < 3 * DEG) {
      if (l.votes > prev.votes) out[out.length - 1] = l;
    } else out.push(l);
  }
  return out;
}

function intersect(a: Line, b: Line): Point | null {
  const ca = Math.cos(a.theta), sa = Math.sin(a.theta);
  const cb = Math.cos(b.theta), sb = Math.sin(b.theta);
  const det = ca * sb - sa * cb;
  if (Math.abs(det) < 1e-6) return null;
  return { x: (a.rho * sb - b.rho * sa) / det, y: (ca * b.rho - cb * a.rho) / det };
}

// ---------- lattice fit ----------

interface LatticeFit {
  toImage: Matrix; // lattice coords -> centred image coords
  points: { g: Point; p: Point }[]; // inlier intersections with their integer lattice coords
  cx: number;
  cy: number;
}

const TOL = 0.12;

function fitLattice(rows: Line[], cols: Line[], w: number, h: number): LatticeFit | null {
  const lim = Math.max(w, h) * 0.75;
  const pts: { p: Point }[] = [];
  const grid: (Point | null)[][] = rows.map((r) =>
    cols.map((c) => {
      const p = intersect(r, c);
      if (!p || Math.abs(p.x) > lim || Math.abs(p.y) > lim) return null;
      pts.push({ p });
      return p;
    }),
  );
  if (pts.length < 16) return null;

  const score = (toGrid: Matrix) => {
    const seen = new Set<number>();
    for (const { p } of pts) {
      const g = apply(toGrid, p);
      if (!Number.isFinite(g.x) || Math.abs(g.x) > 12 || Math.abs(g.y) > 12) continue;
      const rx = Math.round(g.x);
      const ry = Math.round(g.y);
      if (Math.abs(g.x - rx) < TOL && Math.abs(g.y - ry) < TOL) seen.add((rx + 20) * 64 + ry + 20);
    }
    return seen.size;
  };

  // Try every pair of neighbouring (or next-but-one) lines in each family as one lattice cell.
  let best: Matrix | null = null;
  let bestScore = 0;
  for (let i = 0; i < rows.length; i++)
    for (let a = 1; a <= 2; a++) {
      const k = i + a;
      if (k >= rows.length) continue;
      for (let j = 0; j < cols.length; j++)
        for (let b = 1; b <= 2; b++) {
          const l = j + b;
          if (l >= cols.length) continue;
          const quad = [grid[i][j], grid[i][l], grid[k][l], grid[k][j]];
          if (quad.some((q) => !q)) continue;
          let toGrid: Matrix;
          try {
            toGrid = homography(quad as Point[], [
              { x: 0, y: 0 },
              { x: 1, y: 0 },
              { x: 1, y: 1 },
              { x: 0, y: 1 },
            ]);
          } catch {
            continue;
          }
          const s = score(toGrid);
          if (s > bestScore) {
            bestScore = s;
            best = toGrid;
          }
        }
    }
  if (!best || bestScore < 16) return null;

  // Refine with all inliers.
  let toGrid = best;
  let inliers: { g: Point; p: Point }[] = [];
  for (let iter = 0; iter < 3; iter++) {
    const byKey = new Map<number, { g: Point; p: Point; err: number }>();
    for (const { p } of pts) {
      const g = apply(toGrid, p);
      if (!Number.isFinite(g.x) || Math.abs(g.x) > 12 || Math.abs(g.y) > 12) continue;
      const rx = Math.round(g.x);
      const ry = Math.round(g.y);
      const err = Math.max(Math.abs(g.x - rx), Math.abs(g.y - ry));
      if (err > 0.15) continue;
      const key = (rx + 20) * 64 + ry + 20;
      const prev = byKey.get(key);
      if (!prev || err < prev.err) byKey.set(key, { g: { x: rx, y: ry }, p, err });
    }
    inliers = [...byKey.values()].map(({ g, p }) => ({ g, p }));
    if (inliers.length < 8) return null;
    try {
      toGrid = invert(fitHomography(inliers.map((q) => q.g), inliers.map((q) => q.p)));
    } catch {
      return null;
    }
  }
  return { toImage: invert(toGrid), points: inliers, cx: w / 2, cy: h / 2 };
}

// ---------- choosing the 8x8 window ----------

function chooseWindow(fit: LatticeFit, img: Gray, edges: EdgeMap): Detection | null {
  const xs = new Map<number, number>();
  const ys = new Map<number, number>();
  for (const { g } of fit.points) {
    xs.set(g.x, (xs.get(g.x) ?? 0) + 1);
    ys.set(g.y, (ys.get(g.y) ?? 0) + 1);
  }
  // A lattice line counts as found if at least 3 intersections lie on it.
  const xLines = [...xs].filter(([, n]) => n >= 3).map(([v]) => v);
  const yLines = [...ys].filter(([, n]) => n >= 3).map(([v]) => v);
  if (xLines.length < 3 || yLines.length < 3) return null;

  // Hough misses lines hidden behind rows of tall pieces, so every plausible 8x8 window is
  // scored by the edge pixels actually lying along all 18 of its predicted lines.
  const starts = (lines: number[]) => {
    const lo = Math.min(...lines);
    const hi = Math.max(...lines);
    const out: number[] = [];
    for (let s = Math.min(lo, hi - 8) - 1; s <= Math.max(lo, hi - 8) + 1; s++) out.push(s);
    return out;
  };

  const toImg = (x: number, y: number) => {
    const p = apply(fit.toImage, { x, y });
    return { x: p.x + fit.cx, y: p.y + fit.cy };
  };

  let best: Detection | null = null;
  let bestRank = -Infinity;
  for (const x0 of starts(xLines))
    for (const y0 of starts(yLines)) {
      const corners = orderClockwise([toImg(x0, y0), toImg(x0 + 8, y0), toImg(x0 + 8, y0 + 8), toImg(x0, y0 + 8)]);
      if (!insideImage(corners, img, 0.25)) continue;
      const colEv: number[] = [];
      const rowEv: number[] = [];
      for (let k = 0; k <= 8; k++) {
        colEv.push(lineEvidence(toImg, edges, img, { x: x0 + k, y: y0 }, { x: x0 + k, y: y0 + 8 }));
        rowEv.push(lineEvidence(toImg, edges, img, { x: x0, y: y0 + k }, { x: x0 + 8, y: y0 + k }));
      }
      const total = [...colEv, ...rowEv].reduce((a, v) => a + v, 0);
      const checker = checkerScore(fit, img, x0, y0);
      const rank = total + 2 * checker;
      if (rank > bestRank) {
        bestRank = rank;
        const cols = colEv.filter((v) => v >= 0.25).length;
        const rows = rowEv.filter((v) => v >= 0.25).length;
        best = {
          corners,
          rows,
          cols,
          checker,
          ok: cols >= 7 && rows >= 7 && total / 18 >= 0.35 && checker >= 0.2 && insideImage(corners, img, 0.03),
        };
      }
    }
  return best;
}

/** Edge pixels with the gradient angle (mod pi) of each, or -1 where there is no edge. */
export interface EdgeMap {
  angle: Float32Array;
  width: number;
  height: number;
}

function toEdgeMap(edges: EdgePixel[], w: number, h: number): EdgeMap {
  const angle = new Float32Array(w * h).fill(-1);
  for (const e of edges) angle[e.y * w + e.x] = e.angle;
  return { angle, width: w, height: h };
}

/** Fraction of points along a lattice segment that have an edge running the same way within ~1.5px. */
function lineEvidence(
  toImg: (x: number, y: number) => Point,
  edges: EdgeMap,
  img: Gray,
  a: Point,
  b: Point,
): number {
  const N = 48;
  let hits = 0;
  let total = 0;
  for (let i = 0; i < N; i++) {
    const t = (i + 0.5) / N;
    const g = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
    const p = toImg(g.x, g.y);
    const q = toImg(g.x + (b.x - a.x) * 0.01, g.y + (b.y - a.y) * 0.01);
    const x = Math.round(p.x);
    const y = Math.round(p.y);
    if (x < 1 || y < 1 || x >= img.width - 1 || y >= img.height - 1) continue;
    total++;
    // Gradient across the line points along the line's normal.
    const normal = ((Math.atan2(q.x - p.x, -(q.y - p.y)) % Math.PI) + Math.PI) % Math.PI;
    search: for (let dy = -1; dy <= 1; dy++)
      for (let dx = -1; dx <= 1; dx++) {
        const ang = edges.angle[(y + dy) * edges.width + x + dx];
        if (ang >= 0 && angleDiff(ang, normal) < 20 * DEG) {
          hits++;
          break search;
        }
      }
  }
  return total ? hits / N : 0;
}

function insideImage(corners: Point[], img: Gray, margin: number): boolean {
  const m = margin * Math.max(img.width, img.height);
  return corners.every((c) => c.x > -m && c.y > -m && c.x < img.width + m && c.y < img.height + m);
}

/** 1 for a perfect light/dark checkerboard inside the window, ~0 for none. */
function checkerScore(fit: LatticeFit, img: Gray, x0: number, y0: number): number {
  const vals: number[] = [];
  const signs: number[] = [];
  for (let cy = 0; cy < 8; cy++)
    for (let cx = 0; cx < 8; cx++) {
      let s = 0;
      let n = 0;
      for (const oy of [0.3, 0.5, 0.7])
        for (const ox of [0.3, 0.5, 0.7]) {
          const p = apply(fit.toImage, { x: x0 + cx + ox, y: y0 + cy + oy });
          const x = Math.round(p.x + fit.cx);
          const y = Math.round(p.y + fit.cy);
          if (x < 0 || y < 0 || x >= img.width || y >= img.height) continue;
          s += img.data[y * img.width + x];
          n++;
        }
      if (!n) continue;
      vals.push(s / n);
      signs.push((cx + cy) % 2 ? -1 : 1);
    }
  if (vals.length < 32) return 0;
  const mean = vals.reduce((a, v) => a + v, 0) / vals.length;
  const sd = Math.sqrt(vals.reduce((a, v) => a + (v - mean) ** 2, 0) / vals.length) || 1;
  let s = 0;
  for (let i = 0; i < vals.length; i++) s += signs[i] * (vals[i] - mean);
  return Math.abs(s) / (vals.length * sd);
}
