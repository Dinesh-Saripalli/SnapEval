"""Square crops for the piece classifier. Must match src/recognize.ts exactly.

The recipe follows ChessLens (github.com/zeljko1611/ChessLens, MIT), whose CNN we fine-tune:
take the axis-aligned box around a square as it appears in the photo, widen it by PAD of its
width on each side, and make it 2x as tall as it is wide, reaching from just below the square up
over the piece standing on it. That box is resized to W_IN x H_IN by averaging KxK bilinear
samples per output pixel (close to an area resize); pixels outside the photo repeat its edge.
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

MAX_SIDE = 1600      # the app downscales photos to this before anything else (src/capture.ts)
PAD = 0.1            # extra width on each side, as a fraction of the square's width
TALL = 2.0           # crop height / crop width
BELOW = 0.05         # how far the crop reaches below the square, as a fraction of its width
W_IN, H_IN = 32, 64  # changed with set_size(): the app uses 48 x 96 on the GPU and 32 x 64 on the CPU


def set_size(width: int):
    """Crop size for square_crops (height is twice the width). Must match src/recognize.ts."""
    global W_IN, H_IN
    W_IN, H_IN = width, 2 * width
K = 3                # samples per output pixel along each axis
MEAN, STD = 0.5, 0.25
CLASSES = ["empty", "wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk"]


def homography(src, dst) -> np.ndarray:
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(a, dtype=np.float64))
    return vt[-1].reshape(3, 3) / vt[-1, -1]


def crop_boxes(m: np.ndarray) -> np.ndarray:
    """(64, 4) left, top, right, bottom of each square's crop, in photo pixels, reading order."""
    g = np.array([[c, r, 1] for r in range(9) for c in range(9)], np.float64) @ m.T
    pts = (g[:, :2] / g[:, 2:]).reshape(9, 9, 2)
    boxes = []
    for r in range(8):
        for c in range(8):
            q = pts[[r, r, r + 1, r + 1], [c, c + 1, c + 1, c]]
            x0, x1, bottom = q[:, 0].min(), q[:, 0].max(), q[:, 1].max()
            w = x1 - x0
            p = PAD * w
            boxes.append([x0 - p, bottom - TALL * (w + 2 * p), x1 + p, bottom + BELOW * w])
    return np.array(boxes)


def square_crops(img: Image.Image, corners) -> np.ndarray:
    """(64, H_IN, W_IN, 3) uint8 crops in reading order; row 0 is the top of the flattened board."""
    s = min(1.0, MAX_SIDE / max(img.size))
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.BILINEAR)
    px = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = px.shape[:2]
    m = homography([(0, 0), (8, 0), (8, 8), (0, 8)], [(x * s, y * s) for x, y in corners])
    b = crop_boxes(m)[:, :, None, None]  # (64, 4, 1, 1)

    sub = (np.arange(K) + 0.5) / K
    fu = ((np.arange(W_IN)[:, None] + sub[None, :]) / W_IN).ravel()  # (W_IN*K,)
    fv = ((np.arange(H_IN)[:, None] + sub[None, :]) / H_IN).ravel()
    x = b[:, 0] + fu[None, None, :] * (b[:, 2] - b[:, 0]) - 0.5      # (64, 1, W_IN*K)
    y = b[:, 1] + fv[None, :, None] * (b[:, 3] - b[:, 1]) - 0.5      # (64, H_IN*K, 1)
    x, y = np.broadcast_arrays(x, y)

    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    out = np.zeros(x.shape + (3,), dtype=np.float64)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            out += px[(y0 + dy).clip(0, h - 1), (x0 + dx).clip(0, w - 1)] * wx * wy
    out = out.reshape(64, H_IN, K, W_IN, K, 3).mean(axis=(2, 4))
    return np.floor(out + 0.5).clip(0, 255).astype(np.uint8)  # floor(x + .5) = JavaScript's Math.round


def to_input(crops: np.ndarray) -> np.ndarray:
    x = (crops.astype(np.float32) / 255 - MEAN) / STD
    return x.transpose(0, 3, 1, 2).astype(np.float32)


# ---------- labelled examples ----------
START = ["rnbqkbnr", "pppppppp", "8", "8", "8", "8", "PPPPPPPP", "RNBQKBNR"]


def rows_to_labels(rows: list[str]) -> list[str]:
    """FEN-style rows (row 0 = top of the flattened photo) to 64 class names."""
    out = []
    for row in rows:
        for ch in row:
            if ch.isdigit():
                out += ["empty"] * int(ch)
            elif ch == ".":
                out.append("empty")
            else:
                out.append(("w" if ch.isupper() else "b") + ch.lower())
    assert len(out) == 64, rows
    return out


def rotate_cw(labels: list[str]) -> list[str]:
    return [labels[(7 - c) * 8 + r] for r in range(8) for c in range(8)]


def load_examples(root: Path) -> list[dict]:
    """[{name, image, corners, labels}] from training-data/real/truth.json and training-data/examples/*.json."""
    out = []
    real = root / "real"
    if (real / "truth.json").exists():
        for name, t in json.loads((real / "truth.json").read_text()).items():
            labels = rows_to_labels(START)
            for _ in range(t["turns"]):
                labels = rotate_cw(labels)
            out.append({"name": f"real/{name}", "image": Image.open(real / f"{name}.webp").convert("RGB"),
                        "corners": t["corners"], "labels": labels, "group": "start"})
    for p in sorted((root / "examples").glob("*.json")) if (root / "examples").exists() else []:
        ex = json.loads(p.read_text())
        img = Image.open(io.BytesIO(base64.b64decode(ex["image"].split(",", 1)[1]))).convert("RGB")
        out.append({"name": p.stem, "image": img, "corners": ex["corners"], "labels": rows_to_labels(ex["rows"]),
                    "group": ex.get("group", p.stem)})
    return out
