import { describe, expect, it } from "vitest";
import { decodeBoard } from "./decode";

/** Probabilities where each square's listed class gets p and the rest share what's left. */
function board(cls: number[], p: number[]): number[] {
  const out: number[] = [];
  cls.forEach((k, s) => {
    for (let j = 0; j < 13; j++) out.push(j === k ? p[s] : (1 - p[s]) / 12);
  });
  return out;
}

describe("decodeBoard", () => {
  it("keeps only the likelier of two white kings", () => {
    const cls = Array(64).fill(0);
    const p = Array(64).fill(0.99);
    cls[60] = 6; // wk, sure
    cls[59] = 6; // wk, unsure: really the queen
    p[59] = 0.5;
    cls[4] = 12; // bk
    const probs = board(cls, p);
    probs[59 * 13 + 5] = 0.45; // wq second choice
    const out = decodeBoard(probs);
    expect(out[60]).toBe(6);
    expect(out[59]).toBe(5);
  });

  it("does not put pawns on a back rank", () => {
    const cls = Array(64).fill(0);
    const p = Array(64).fill(0.99);
    cls[60] = 6;
    cls[4] = 12;
    cls[1] = 1; // a white pawn on the top row and on a side column at once can't be right either way
    cls[8] = 1; // and one on the left column
    p[1] = 0.6;
    const out = decodeBoard(board(cls, p));
    expect(out[1] === 1 && out[8] === 1).toBe(false);
  });
});
