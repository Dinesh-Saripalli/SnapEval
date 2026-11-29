"""Score the ONNX piece models on the real photos in training-data/real (all start positions).

    ml/.venv/Scripts/python ml/eval_photos.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).parent.parent
PHOTOS = ROOT / "training-data" / "real"
MODELS = Path(__file__).parent / "models"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PIECES = ["bb", "bk", "bn", "bp", "bq", "br", "wb", "wk", "wn", "wp", "wq", "wr"]

# Corners from detectBoard (clockwise from top-left), and how many clockwise quarter turns
# take a White-at-the-bottom start position to what the flattened photo shows.
TRUTH = json.loads((PHOTOS / "truth.json").read_text())

START = ["rnbqkbnr", "pppppppp", "........", "........", "........", "........", "PPPPPPPP", "RNBQKBNR"]


def start_grid(turns: int) -> list[list[str | None]]:
    g = [[None if ch == "." else ("w" if ch.isupper() else "b") + ch.lower() for ch in row] for row in START]
    for _ in range(turns % 4):
        g = [[g[7 - c][r] for c in range(8)] for r in range(8)]
    return g


def homography(src, dst):
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(a, dtype=np.float64))
    return vt[-1].reshape(3, 3) / vt[-1, -1]


def warp(img: Image.Image, corners, sq: int, margin: int) -> np.ndarray:
    """Flatten so the board fills [margin, margin + 8*sq] in a square image."""
    size = 8 * sq + 2 * margin
    dst = [(margin, margin), (margin + 8 * sq, margin), (margin + 8 * sq, margin + 8 * sq), (margin, margin + 8 * sq)]
    h = homography(dst, corners)  # output pixel -> photo pixel
    coeffs = (h.flatten()[:8]).tolist()
    return np.asarray(img.transform((size, size), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR))


def occupancy_crops(img, corners):
    w = warp(img, corners, 50, 50)  # chesscog: 500x500, board at 50..450
    return [w[int(50 * (r + .5)):int(50 * (r + 2.5)), int(50 * (c + .5)):int(50 * (c + 2.5))] for r in range(8) for c in range(8)]


def piece_crop(w, r, c):
    sq, margin = 50, 200  # chesscog: 800x800, board at 200..600
    hi = 1 + 2 * ((7 - r) / 7)
    left = 0 if c >= 4 else .25 + .75 * ((3 - c) / 3)
    right = 0 if c < 4 else .25 + .75 * ((c - 4) / 3)
    x1, x2 = int(margin + sq * (c - left)), int(margin + sq * (c + 1 + right))
    y1, y2 = int(margin + sq * (r - hi)), int(margin + sq * (r + 1))
    crop = w[y1:y2, x1:x2]
    if c < 4:
        crop = crop[:, ::-1]
    out = np.zeros((200, 100, 3), dtype=np.uint8)
    out[200 - crop.shape[0]:, :crop.shape[1]] = crop
    return out


def prep(crops, size):
    arr = [np.asarray(Image.fromarray(np.ascontiguousarray(c)).resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255 for c in crops]
    x = (np.stack(arr) - MEAN) / STD
    return x.transpose(0, 3, 1, 2).astype(np.float32)


def main():
    occ = ort.InferenceSession(str(MODELS / "chesscog_occupancy.onnx"))
    pcs = ort.InferenceSession(str(MODELS / "chesscog_pieces.onnx"))
    tot = {"occ": [0, 0], "piece": [0, 0], "color": [0, 0], "board_err": []}
    for name, t in TRUTH.items():
        img = Image.open(PHOTOS / f"{name}.webp").convert("RGB")
        truth = start_grid(t["turns"])
        logits = occ.run(None, {"input": prep(occupancy_crops(img, t["corners"]), (100, 100))})[0]
        occupied = logits.argmax(1).reshape(8, 8) == 1
        w = warp(img, t["corners"], 50, 200)
        idx = [(r, c) for r in range(8) for c in range(8) if truth[r][c]]  # score pieces on truly occupied squares
        p = pcs.run(None, {"input": prep([piece_crop(w, r, c) for r, c in idx], (299, 299))})[0].argmax(1)
        occ_ok = sum((truth[r][c] is not None) == occupied[r][c] for r in range(8) for c in range(8))
        piece_ok = sum(PIECES[k] == truth[r][c] for k, (r, c) in zip(p, idx))
        color_ok = sum(PIECES[k][0] == truth[r][c][0] for k, (r, c) in zip(p, idx))
        tot["occ"][0] += occ_ok; tot["occ"][1] += 64
        tot["piece"][0] += piece_ok; tot["piece"][1] += len(idx)
        tot["color"][0] += color_ok; tot["color"][1] += len(idx)
        wrong = [f"{truth[r][c]}->{PIECES[k]}" for k, (r, c) in zip(p, idx) if PIECES[k] != truth[r][c]]
        print(f"photo {name}: occupancy {occ_ok}/64, piece {piece_ok}/{len(idx)}, colour {color_ok}/{len(idx)}  e.g. {wrong[:6]}")
    for k in ("occ", "piece", "color"):
        print(f"{k}: {tot[k][0]}/{tot[k][1]} = {tot[k][0] / tot[k][1]:.0%}")


if __name__ == "__main__":
    main()
