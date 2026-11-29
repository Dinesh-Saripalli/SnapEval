import { describe, expect, it } from "vitest";
import {
  buildFen,
  checkPosition,
  gridFromPlacement,
  lichessUrl,
  orientationFromPieces,
  chesscomUrl,
  possibleCastling,
  rotateClockwise,
  startGrid,
  toPlacement,
} from "./position";

const ALL = { K: true, Q: true, k: true, q: true };
const g = (placement: string) => gridFromPlacement(placement);

describe("FEN building", () => {
  it("builds the start position", () => {
    expect(buildFen(startGrid(), "w", ALL)).toBe(
      "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    );
  });

  it("round-trips placements", () => {
    const p = "r1bqk2r/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP3PPP/R2QKB1R";
    expect(toPlacement(g(p))).toBe(p);
  });

  it("drops castling rights the placement rules out", () => {
    const grid = g("4k2r/8/8/8/8/8/8/R3K3");
    expect(possibleCastling(grid)).toEqual({ K: false, Q: true, k: true, q: false });
    expect(buildFen(grid, "b", ALL)).toBe("4k2r/8/8/8/8/8/8/R3K3 b Qk - 0 1");
  });

  it("respects castling the user turned off", () => {
    expect(buildFen(startGrid(), "w", { K: false, Q: true, k: true, q: false })).toMatch(/ w Qk - 0 1$/);
  });

  it("writes '-' when no castling is left", () => {
    expect(buildFen(g("4k3/8/8/8/8/8/8/4K3"), "w", ALL)).toBe("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  });
});

describe("rotation", () => {
  it("rotates 90° clockwise so a1 goes to a8", () => {
    const r = rotateClockwise(g("8/8/8/8/8/8/8/K7"));
    expect(toPlacement(r)).toBe("K7/8/8/8/8/8/8/8");
  });

  it("four rotations return the original", () => {
    let grid = g("r1bqk2r/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP3PPP/R2QKB1R");
    const before = toPlacement(grid);
    for (let i = 0; i < 4; i++) grid = rotateClockwise(grid);
    expect(toPlacement(grid)).toBe(before);
  });
});

describe("legality", () => {
  it("accepts the start position", () => {
    expect(checkPosition(startGrid(), "w")).toEqual({ errors: [], warnings: [] });
  });

  it("requires exactly one king each", () => {
    expect(checkPosition(g("8/8/8/8/8/8/8/4K3"), "w").errors[0].message).toMatch(/Black has no king/);
    expect(checkPosition(g("4k3/8/8/8/8/8/8/K3K3"), "w").errors[0].squares).toEqual(["a1", "e1"]);
  });

  it("rejects 9 pawns", () => {
    const { errors } = checkPosition(g("4k3/8/8/8/8/P7/PPPPPPPP/4K3"), "w");
    expect(errors.some((e) => /9 pawns/.test(e.message))).toBe(true);
  });

  it("rejects more promoted pieces than missing pawns", () => {
    // 3 queens need 2 promotions, but 7 pawns leave only 1 missing.
    const { errors } = checkPosition(g("4k3/8/8/8/8/8/PPPPPPP1/QQQ1K3"), "w");
    expect(errors.some((e) => /extra piece/.test(e.message))).toBe(true);
  });

  it("only warns when promotions are possible", () => {
    const { errors, warnings } = checkPosition(g("4k3/8/8/8/8/8/PPPPP3/QQQ1K3"), "w");
    expect(errors).toEqual([]);
    expect(warnings[0].message).toMatch(/2 promoted/);
  });

  it("rejects pawns on the back ranks", () => {
    const { errors } = checkPosition(g("P3k3/8/8/8/8/8/8/4K3"), "w");
    expect(errors[0].squares).toEqual(["a8"]);
  });

  it("rejects the side not to move being in check", () => {
    // White rook gives check to the black king, but it's White's move.
    const { errors } = checkPosition(g("7k/8/8/8/8/8/8/4K2R"), "w");
    expect(errors[0].message).toMatch(/Black is in check/);
    expect(checkPosition(g("7k/8/8/8/8/8/8/4K2R"), "b").errors).toEqual([]);
  });

  it("notes checkmate", () => {
    const { warnings } = checkPosition(g("7k/6Q1/6K1/8/8/8/8/8"), "b");
    expect(warnings[0].message).toMatch(/checkmated/);
  });
});

describe("orientation from pieces", () => {
  const middlegame = g("r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP3PPP/R2QKB1R");

  it("leaves a correctly oriented position alone", () => {
    expect(orientationFromPieces(startGrid())).toMatchObject({ turns: 0 });
    expect(orientationFromPieces(middlegame).turns).toBe(0);
  });

  it("undoes any rotation, including a board set up with the pieces swapped", () => {
    for (let k = 1; k < 4; k++) {
      let rotated = middlegame;
      for (let i = 0; i < k; i++) rotated = rotateClockwise(rotated);
      const { turns, confidence } = orientationFromPieces(rotated);
      expect((k + turns) % 4).toBe(0);
      expect(confidence).toBeGreaterThan(0.5);
    }
  });

  it("is unsure when advanced pawns make the sides ambiguous", () => {
    // Passed pawns past the middle look like the board turned round: leave it to the rotate button.
    expect(orientationFromPieces(g("8/8/1P2k3/8/8/4p3/3K4/8")).confidence).toBeLessThan(0.5);
  });

  it("never leaves a pawn on its own back rank", () => {
    // White pawn on h2, swapped round it would stand on a8-rank 1... rule must win over piece spread.
    let grid = g("4k3/8/8/8/8/8/7P/4K3");
    grid = rotateClockwise(rotateClockwise(grid));
    expect(orientationFromPieces(grid).turns).toBe(2);
  });

  it("has no confidence on an empty board", () => {
    expect(orientationFromPieces(g("8/8/8/8/8/8/8/8")).confidence).toBe(0);
  });
});

describe("export links", () => {
  const fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  it("builds a lichess analysis link", () => {
    expect(lichessUrl(fen, "w")).toBe(
      "https://lichess.org/analysis/standard/rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR_w_KQkq_-_0_1",
    );
    expect(lichessUrl(fen, "b")).toMatch(/\?color=black$/);
  });
  it("builds a chess.com analysis link", () => {
    expect(chesscomUrl(fen, "b")).toMatch(/^https:\/\/www\.chess\.com\/analysis\?fen=rnbqkbnr%2F.*&flip=true$/);
  });
});
