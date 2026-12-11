// Turns per-square class probabilities into the most likely board that obeys a few rules every
// real position obeys: one king per side, at most 8 pawns per side, and no pawns on the first or
// last rank. The photo's orientation isn't known yet, so the back ranks are either the top and
// bottom rows or the left and right columns; both are tried and the likelier board wins.
// Measured on held-out photos, this fixes about 1 error in 10.

const KINGS = [6, 12]; // class indices of wk, bk (see CLASSES in recognize.ts)
const PAWNS = [1, 7]; // wp, bp
const N = 13;

/** probs: 64 x 13, reading order. Returns the chosen class for each square. */
export function decodeBoard(probs: ArrayLike<number>): number[] {
  const logp = Array.from({ length: 64 }, (_, s) => Array.from({ length: N }, (_, k) => Math.log(probs[s * N + k] + 1e-9)));
  let best: { score: number; pred: number[] } | null = null;
  for (const backIsRows of [true, false]) {
    const L = logp.map((row, s) => {
      const r = Math.floor(s / 8);
      const c = s % 8;
      const back = backIsRows ? r === 0 || r === 7 : c === 0 || c === 7;
      return back ? row.map((v, k) => (PAWNS.includes(k) ? -Infinity : v)) : row;
    });
    const pred = L.map(argmax);
    const nextBest = (s: number, banned: number[]) => argmax(L[s].map((v, k) => (banned.includes(k) ? -Infinity : v)));
    for (const king of KINGS) {
      const on = pred.flatMap((p, s) => (p === king ? [s] : []));
      if (on.length === 1) continue;
      let keep: number;
      if (on.length) keep = on.reduce((a, b) => (L[b][king] > L[a][king] ? b : a));
      else {
        // No king found: switch the square where calling it a king costs least, but not the other king's square.
        let bestGain = -Infinity;
        keep = 0;
        for (let s = 0; s < 64; s++) {
          if (KINGS.includes(pred[s])) continue;
          const gain = L[s][king] - L[s][pred[s]];
          if (gain > bestGain) [bestGain, keep] = [gain, s];
        }
      }
      for (const s of on) if (s !== keep) pred[s] = nextBest(s, KINGS);
      pred[keep] = king;
    }
    for (const pawn of PAWNS) {
      const on = pred.flatMap((p, s) => (p === pawn ? [s] : []));
      if (on.length <= 8) continue;
      on.sort((a, b) => L[b][pawn] - L[a][pawn]);
      for (const s of on.slice(8)) pred[s] = nextBest(s, [pawn, ...KINGS]);
    }
    const score = pred.reduce((t, k, s) => t + L[s][k], 0);
    if (!best || score > best.score) best = { score, pred };
  }
  return best!.pred;
}

function argmax(row: number[]): number {
  let b = 0;
  for (let k = 1; k < row.length; k++) if (row[k] > row[b]) b = k;
  return b;
}
