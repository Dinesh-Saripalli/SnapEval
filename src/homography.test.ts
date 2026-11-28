import { describe, expect, it } from "vitest";
import { apply, homography, squareCorners } from "./homography";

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

  it("rejects degenerate corners", () => {
    const line = [0, 1, 2, 3].map((i) => ({ x: i, y: i }));
    expect(() => homography(squareCorners(1), line)).toThrow();
  });
});
