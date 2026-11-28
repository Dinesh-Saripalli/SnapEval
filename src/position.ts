// Board model, FEN building and legality checks. Pure functions, no DOM.
import { Chess } from "chess.js";

export type Color = "w" | "b";
export type PieceType = "p" | "n" | "b" | "r" | "q" | "k";
/** A piece in cm-chessboard notation, e.g. "wk", "bp". */
export type Piece = `${Color}${PieceType}`;
/** grid[row][col]: row 0 is rank 8, col 0 is the a-file (White at the bottom). */
export type Grid = (Piece | null)[][];

export interface Castling {
  K: boolean;
  Q: boolean;
  k: boolean;
  q: boolean;
}

export const FILES = "abcdefgh";

export function emptyGrid(): Grid {
  return Array.from({ length: 8 }, () => Array<Piece | null>(8).fill(null));
}

export function startGrid(): Grid {
  return gridFromPlacement("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR");
}

export function squareToRC(square: string): [number, number] {
  return [8 - Number(square[1]), FILES.indexOf(square[0])];
}

export function rcToSquare(row: number, col: number): string {
  return FILES[col] + String(8 - row);
}

export function getPiece(grid: Grid, square: string): Piece | null {
  const [r, c] = squareToRC(square);
  return grid[r][c];
}

export function setPiece(grid: Grid, square: string, piece: Piece | null): Grid {
  const next = grid.map((row) => row.slice());
  const [r, c] = squareToRC(square);
  next[r][c] = piece;
  return next;
}

/** Rotate the whole position 90° clockwise, as seen from White's side. */
export function rotateClockwise(grid: Grid): Grid {
  const next = emptyGrid();
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) next[r][c] = grid[7 - c][r];
  return next;
}

export function toPlacement(grid: Grid): string {
  return grid
    .map((row) => {
      let out = "";
      let gap = 0;
      for (const p of row) {
        if (!p) {
          gap++;
          continue;
        }
        if (gap) out += gap;
        gap = 0;
        out += p[0] === "w" ? p[1].toUpperCase() : p[1];
      }
      return gap ? out + gap : out;
    })
    .join("/");
}

export function gridFromPlacement(placement: string): Grid {
  const rows = placement.split(" ")[0].split("/");
  if (rows.length !== 8) throw new Error("placement must have 8 ranks");
  return rows.map((row) => {
    const out: (Piece | null)[] = [];
    for (const ch of row) {
      if (/[1-8]/.test(ch)) for (let i = 0; i < Number(ch); i++) out.push(null);
      else if (/[pnbrqkPNBRQK]/.test(ch)) {
        const color: Color = ch === ch.toUpperCase() ? "w" : "b";
        out.push(`${color}${ch.toLowerCase() as PieceType}`);
      } else throw new Error(`bad placement character "${ch}"`);
    }
    if (out.length !== 8) throw new Error("each rank must have 8 squares");
    return out;
  });
}

/** Castling that the piece placement still allows: king and rook on their starting squares. */
export function possibleCastling(grid: Grid): Castling {
  const at = (sq: string, p: Piece) => getPiece(grid, sq) === p;
  return {
    K: at("e1", "wk") && at("h1", "wr"),
    Q: at("e1", "wk") && at("a1", "wr"),
    k: at("e8", "bk") && at("h8", "br"),
    q: at("e8", "bk") && at("a8", "br"),
  };
}

export function buildFen(grid: Grid, turn: Color, castling: Castling): string {
  const possible = possibleCastling(grid);
  const flags = (["K", "Q", "k", "q"] as const).filter((f) => castling[f] && possible[f]).join("");
  // En passant cannot be seen in a photo; move counters start fresh.
  return `${toPlacement(grid)} ${turn} ${flags || "-"} - 0 1`;
}

export interface Problem {
  message: string;
  squares: string[];
}

export interface Check {
  errors: Problem[]; // impossible positions: export is blocked
  warnings: Problem[]; // possible but unusual
}

const START_COUNTS: Record<Exclude<PieceType, "p" | "k">, number> = { q: 1, r: 2, b: 2, n: 2 };
const NAMES: Record<Color, string> = { w: "White", b: "Black" };

function squaresOf(grid: Grid, match: (p: Piece) => boolean): string[] {
  const out: string[] = [];
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++) {
      const p = grid[r][c];
      if (p && match(p)) out.push(rcToSquare(r, c));
    }
  return out;
}

export function checkPosition(grid: Grid, turn: Color): Check {
  const errors: Problem[] = [];
  const warnings: Problem[] = [];

  for (const color of ["w", "b"] as Color[]) {
    const name = NAMES[color];
    const kings = squaresOf(grid, (p) => p === `${color}k`);
    if (kings.length === 0) errors.push({ message: `${name} has no king.`, squares: [] });
    if (kings.length > 1) errors.push({ message: `${name} has ${kings.length} kings.`, squares: kings });

    const pawns = squaresOf(grid, (p) => p === `${color}p`);
    if (pawns.length > 8)
      errors.push({ message: `${name} has ${pawns.length} pawns (at most 8).`, squares: pawns });

    // Every piece beyond the starting set must come from a promoted pawn.
    let extra = 0;
    const extraSquares: string[] = [];
    for (const [type, start] of Object.entries(START_COUNTS)) {
      const sqs = squaresOf(grid, (p) => p === `${color}${type}`);
      if (sqs.length > start) {
        extra += sqs.length - start;
        extraSquares.push(...sqs);
      }
    }
    const promotable = Math.max(0, 8 - pawns.length);
    if (extra > promotable)
      errors.push({
        message: `${name} has ${extra} extra piece(s) but only ${promotable} missing pawn(s) could have promoted.`,
        squares: extraSquares,
      });
    else if (extra > 0)
      warnings.push({
        message: `${name} has ${extra} promoted piece(s). Check that's right.`,
        squares: extraSquares,
      });
  }

  const backRankPawns = squaresOf(grid, (p) => p[1] === "p").filter((s) => s[1] === "1" || s[1] === "8");
  if (backRankPawns.length)
    errors.push({ message: "Pawns can't stand on the 1st or 8th rank.", squares: backRankPawns });

  if (errors.length) return { errors, warnings };

  // Kings are now known to be one each: check the side that just moved isn't in check.
  const chess = new Chess(buildFen(grid, turn, { K: false, Q: false, k: false, q: false }), {
    skipValidation: true,
  });
  const other: Color = turn === "w" ? "b" : "w";
  const otherKing = squaresOf(grid, (p) => p === `${other}k`)[0];
  if (chess.isAttacked(otherKing as never, turn)) {
    errors.push({
      message: `${NAMES[other]} is in check but it's ${NAMES[turn]}'s move. Fix the pieces or switch the side to move.`,
      squares: [otherKing],
    });
    return { errors, warnings };
  }
  if (chess.isCheckmate()) warnings.push({ message: `${NAMES[turn]} is checkmated.`, squares: [] });
  else if (chess.isStalemate()) warnings.push({ message: `${NAMES[turn]} is stalemated.`, squares: [] });

  return { errors, warnings };
}

export function lichessUrl(fen: string, viewAs: Color): string {
  const path = fen.replace(/ /g, "_");
  return `https://lichess.org/analysis/standard/${path}${viewAs === "b" ? "?color=black" : ""}`;
}

export function chesscomUrl(fen: string, viewAs: Color): string {
  return `https://www.chess.com/analysis?fen=${encodeURIComponent(fen)}${viewAs === "b" ? "&flip=true" : ""}`;
}
