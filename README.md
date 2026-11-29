# SnapEval

Photograph a physical chess board with your phone and open the position in an engine on Lichess or Chess.com.

**Live:** https://dinesh-saripalli.github.io/SnapEval/

## How it works

1. **Photo**: take one with the live camera (HTTPS needed; works in iPhone Safari and Android Chrome) or upload one from your gallery.
2. **Corners**: drag four handles onto the outer corners of the 64 squares. The photo is flattened into a square board.
3. **Review**: fix the position on an editable board. Set the side to move. Castling rights are inferred from where the kings and rooks stand, and you can untick them. Impossible positions are highlighted and block export.
4. **Export**: Open in Lichess, Open in Chess.com, or Copy FEN.

The board's printed coordinates are never used. White always plays from the e1 side, even when a club board is set up with the pieces swapped.

## Roadmap

- [x] **Step 1:** manual path: capture, corners, editor, legality, export
- [x] **Step 2:** automatic board-corner detection (orientation scoring is ready; it switches on with step 3)
- [ ] **Step 3:** on-device piece recognition (ONNX Runtime Web)
- [ ] **Step 4:** "Save as training example" and fine-tuning on your own set

## Development

```sh
npm install
npm run dev     # http://localhost:5173 (use --host on the LAN; camera needs HTTPS on phones)
npm test
npm run build
```

Pushing to `main` deploys to GitHub Pages through `.github/workflows/pages.yml`.

Built with TypeScript, Vite, [cm-chessboard](https://github.com/shaack/cm-chessboard) (MIT) and [chess.js](https://github.com/jhlywa/chess.js) (BSD-2).
