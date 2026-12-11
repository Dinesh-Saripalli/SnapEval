import { describe, expect, it } from "vitest";
import { apply, fitHomography, homography, invert, squareCorners, cameraElevation } from "./homography";

describe("homography", () => {
  const quad = [
    { x: 120, y: 80 },
    { x: 900, y: 140 },
    { x: 1010, y: 860 },
    { x: 40, y: 760 },
  ];

  it("maps the square's corners onto the photographed quad", () => {
    const m = homography(squareCorners(800), quad);
    squareCorners(800).forEach((p, i) => {
      const q = apply(m, p);
      expect(q.x).toBeCloseTo(quad[i].x, 6);
      expect(q.y).toBeCloseTo(quad[i].y, 6);
    });
  });

  it("inverse mapping returns to the square", () => {
    const fwd = homography(squareCorners(800), quad);
    const back = homography(quad, squareCorners(800));
    const p = apply(back, apply(fwd, { x: 333, y: 517 }));
    expect(p.x).toBeCloseTo(333, 6);
    expect(p.y).toBeCloseTo(517, 6);
  });

  it("least-squares fit recovers a known homography from many points", () => {
    const truth = homography(squareCorners(8), quad);
    const grid = [];
    for (let y = 0; y <= 8; y++) for (let x = 0; x <= 8; x++) grid.push({ x, y });
    const fit = fitHomography(grid, grid.map((p) => apply(truth, p)));
    const q = apply(fit, { x: 3.5, y: 6.25 });
    const t = apply(truth, { x: 3.5, y: 6.25 });
    expect(q.x).toBeCloseTo(t.x, 4);
    expect(q.y).toBeCloseTo(t.y, 4);
  });

  it("invert undoes a matrix", () => {
    const m = homography(squareCorners(8), quad);
    const p = apply(invert(m), apply(m, { x: 2, y: 7 }));
    expect(p.x).toBeCloseTo(2, 6);
    expect(p.y).toBeCloseTo(7, 6);
  });

  it("rejects degenerate corners", () => {
    const line = [0, 1, 2, 3].map((i) => ({ x: i, y: i }));
    expect(() => homography(squareCorners(1), line)).toThrow();
  });
});

describe("cameraElevation", () => {
  it("is 90 degrees for a board seen straight on", () => {
    const c = [{ x: 100, y: 100 }, { x: 500, y: 100 }, { x: 500, y: 500 }, { x: 100, y: 500 }];
    expect(cameraElevation(c, 600, 600)).toBeCloseTo(90, 0);
  });
  it("is lower when the far edge looks shorter and squashed", () => {
    const c = [{ x: 200, y: 200 }, { x: 400, y: 200 }, { x: 560, y: 450 }, { x: 40, y: 450 }];
    const e = cameraElevation(c, 600, 600);
    expect(e).toBeGreaterThan(10);
    expect(e).toBeLessThan(60);
  });
});
