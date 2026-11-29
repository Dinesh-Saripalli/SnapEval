import { describe, expect, it } from "vitest";
import { detectBoard } from "./detect";
import type { Point } from "./homography";
import { renderBoard, rng, startPieces, type SynthPiece } from "./testing/synth";

const W = 640;
const H = 480;

/** Largest distance between detected and true corners, as a fraction of the image's long side. */
function cornerError(found: Point[], truth: Point[]): number {
  return Math.max(...truth.map((t) => Math.min(...found.map((f) => Math.hypot(f.x - t.x, f.y - t.y))))) / W;
}

function middlegame(seed: number, height = 0.8): SynthPiece[] {
  const r = rng(seed);
  const out: SynthPiece[] = [];
  for (let row = 0; row < 8; row++)
    for (let col = 0; col < 8; col++) if (r() < 0.3) out.push({ col, row, white: r() < 0.5, height });
  return out;
}

const cases: { name: string; corners: Point[]; pieces?: SynthPiece[]; border?: number; light?: number; dark?: number; mayAsk?: boolean }[] = [
  {
    name: "overhead, empty",
    corners: [{ x: 150, y: 50 }, { x: 520, y: 55 }, { x: 515, y: 425 }, { x: 145, y: 420 }],
  },
  {
    name: "overhead, start position",
    corners: [{ x: 150, y: 50 }, { x: 520, y: 55 }, { x: 515, y: 425 }, { x: 145, y: 420 }],
    pieces: startPieces(0.2),
  },
  {
    name: "overhead, rotated 25°",
    corners: rotate([{ x: 170, y: 70 }, { x: 490, y: 70 }, { x: 490, y: 390 }, { x: 170, y: 390 }], 25),
    pieces: middlegame(3, 0.2),
  },
  {
    name: "angled ~35°, start position",
    corners: [{ x: 200, y: 90 }, { x: 440, y: 90 }, { x: 570, y: 440 }, { x: 70, y: 440 }],
    pieces: startPieces(0.8),
  },
  {
    name: "angled ~35°, middlegame",
    corners: [{ x: 190, y: 80 }, { x: 450, y: 95 }, { x: 590, y: 450 }, { x: 60, y: 430 }],
    pieces: middlegame(7),
  },
  {
    name: "steep ~50°, tall pieces",
    corners: [{ x: 230, y: 140 }, { x: 410, y: 140 }, { x: 600, y: 430 }, { x: 40, y: 430 }],
    pieces: startPieces(1.2),
    mayAsk: true, // most rank lines hidden: corners are right, but the user is asked to confirm
  },
  {
    name: "board small in the frame",
    corners: [{ x: 250, y: 160 }, { x: 400, y: 165 }, { x: 410, y: 320 }, { x: 245, y: 315 }],
    pieces: middlegame(13, 0.3),
  },
  {
    name: "low-contrast wooden board",
    corners: [{ x: 190, y: 80 }, { x: 450, y: 95 }, { x: 590, y: 450 }, { x: 60, y: 430 }],
    pieces: middlegame(17),
    light: 175,
    dark: 125,
  },
  {
    name: "angled from the side, rotated",
    corners: rotate([{ x: 200, y: 90 }, { x: 440, y: 90 }, { x: 570, y: 440 }, { x: 70, y: 440 }], -80).map(
      (p) => ({ x: (p.x - W / 2) * 0.75 + W / 2, y: (p.y - H / 2) * 0.75 + H / 2 }),
    ),
    pieces: middlegame(19, 0.2),
  },
  {
    name: "wide frame (one square wide)",
    corners: [{ x: 200, y: 110 }, { x: 440, y: 110 }, { x: 440, y: 350 }, { x: 200, y: 350 }],
    border: 1,
    pieces: middlegame(11, 0.2),
  },
];

function rotate(pts: Point[], deg: number): Point[] {
  const a = (deg * Math.PI) / 180;
  const cx = W / 2;
  const cy = H / 2;
  return pts.map((p) => ({
    x: cx + (p.x - cx) * Math.cos(a) - (p.y - cy) * Math.sin(a),
    y: cy + (p.x - cx) * Math.sin(a) + (p.y - cy) * Math.cos(a),
  }));
}

describe("board detection", () => {
  for (const c of cases) {
    it(`finds the board: ${c.name}`, () => {
      const img = renderBoard({ width: W, height: H, corners: c.corners, pieces: c.pieces, border: c.border, light: c.light, dark: c.dark });
      const d = detectBoard(img);
      expect(d, "no detection").not.toBeNull();
      expect(cornerError(d!.corners, c.corners)).toBeLessThan(0.015);
      if (!c.mayAsk) expect(d!.ok).toBe(true);
    });
  }

  it("reports no confident board in a picture without one", () => {
    const r = rng(5);
    const data = new Float32Array(W * H);
    for (let i = 0; i < data.length; i++) data[i] = 120 + 40 * Math.sin(i / 97) + r() * 30;
    const d = detectBoard({ width: W, height: H, data });
    expect(d === null || d.ok === false).toBe(true);
  });
});
