"""Square crops for the piece classifier. Must match src/recognize.ts exactly.

Each square becomes a W_IN x H_IN crop sampled straight from the photo through the board
homography: SIDE squares of extra width on each side and UP squares of extra height above
(pieces stand up from their square, toward the top of the flattened board).
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

MAX_SIDE = 800       # photos are downscaled to this before sampling
SIDE = 0.25
UP = 1.6
W_IN, H_IN = 48, 96
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASSES = ["empty", "wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk"]


def homography(src, dst) -> np.ndarray:
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(a, dtype=np.float64))
    return vt[-1].reshape(3, 3) / vt[-1, -1]


def square_crops(img: Image.Image, corners) -> np.ndarray:
    """(64, H_IN, W_IN, 3) uint8 crops in reading order; row 0 is the top of the flattened board."""
    s = min(1.0, MAX_SIDE / max(img.size))
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.BILINEAR)
    px = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = px.shape[:2]
    m = homography([(0, 0), (8, 0), (8, 8), (0, 8)], [(x * s, y * s) for x, y in corners])

    u = (np.arange(W_IN) + 0.5) / W_IN * (1 + 2 * SIDE) - SIDE
    v = (np.arange(H_IN) + 0.5) / H_IN * (1 + UP) - UP
    rr, cc = np.divmod(np.arange(64), 8)
    bx = cc[:, None, None] + u[None, None, :] + 0 * v[None, :, None]
    by = rr[:, None, None] + v[None, :, None] + 0 * u[None, None, :]
    d = m[2, 0] * bx + m[2, 1] * by + m[2, 2]
    x = (m[0, 0] * bx + m[0, 1] * by + m[0, 2]) / d - 0.5
    y = (m[1, 0] * bx + m[1, 1] * by + m[1, 2]) / d - 0.5

    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    out = np.zeros(x.shape + (3,), dtype=np.float32)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi = x0 + dx; yi = y0 + dy
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            out += np.where(ok[..., None], px[yi.clip(0, h - 1), xi.clip(0, w - 1)], 0) * wx * wy
    return out.round().clip(0, 255).astype(np.uint8)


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
