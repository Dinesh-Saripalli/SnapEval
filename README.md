# SnapEval

Photograph a physical chess board with your phone and open the position in an engine on Lichess or Chess.com.

**Live:** https://dinesh-saripalli.github.io/SnapEval/

## How it works

1. **Photo**: take one with the live camera (HTTPS needed; works in iPhone Safari and Android Chrome) or upload one from your gallery.
2. **Board**: the board is found automatically. If the app isn't sure, you check or drag the four corners yourself.
3. **Pieces**: a small model (MobileNetV3, about 6 MB) reads every square on the phone, and the board is turned so White sits at the bottom, judged from the pieces alone. Squares it's unsure about are circled.
4. **Review**: fix the position on an editable board. Set the side to move. Castling rights are inferred from where the kings and rooks stand, and you can untick them. Impossible positions are highlighted and block export.
5. **Export**: Open in Lichess, Open in Chess.com, or Copy FEN.

The board's printed coordinates are never used. White always plays from the e1 side, even when a club board is set up with the pieces swapped.

## Roadmap

- [x] **Step 1:** manual path: capture, corners, editor, legality, export
- [x] **Step 2:** automatic board-corner detection (orientation scoring is ready; it switches on with step 3)
- [x] **Step 3:** on-device piece recognition (ONNX Runtime Web), orientation from the pieces, "Save as training example"
- [ ] **Step 4:** collect photos of your own set and retrain until 90% of photos need at most one fix

## Development

```sh
npm install
npm run dev     # http://localhost:5173 (use --host on the LAN; camera needs HTTPS on phones)
npm test
npm run build
```

### Training the piece recognizer

The model is trained only on photos of your own set, which stay out of the repo (`training-data/` is gitignored).

1. In the app, fix a photo's position, then tap **Save as training example**. That downloads a `snapeval-*.json` file holding the photo, its corners and the position.
2. Copy those files into `training-data/examples/` on the laptop.
3. Retrain and export (needs Python 3.11):

```sh
python -m venv ml/.venv
ml/.venv/Scripts/python -m pip install -r ml/requirements.txt
ml/.venv/Scripts/python ml/finetune.py --holdout   # accuracy on photos left out of training
ml/.venv/Scripts/python ml/finetune.py --export    # writes public/models/squares.onnx
```

The default MobileNetV3 starts from PyTorch's ImageNet weights, which download on the first run. To compare against chesscog's ResNet18 (`--arch resnet18`), first unzip chesscog's `occupancy_classifier.zip` release into `ml/downloads/`. `ml/crops.py` and `src/recognize.ts` must crop squares identically.

Pushing to `main` deploys to GitHub Pages through `.github/workflows/pages.yml`.

Built with TypeScript, Vite, [cm-chessboard](https://github.com/shaack/cm-chessboard) (MIT), [chess.js](https://github.com/jhlywa/chess.js) (BSD-2) and [ONNX Runtime Web](https://onnxruntime.ai) (MIT). Training starts from [chesscog](https://github.com/georg-wolflein/chesscog) (MIT) and torchvision's MobileNetV3 (BSD-3).
