"""Train the 13-class square classifier (empty + 12 pieces) on the user's own photos.

Starts from chesscog's ResNet18 occupancy weights (MIT; already trained on chess squares).
Data: training-data/real (start positions) and training-data/examples/*.json, which the
app's "Save as training example" button produces.

    ml/.venv/Scripts/python ml/finetune.py --holdout   # leave-one-position-out accuracy
    ml/.venv/Scripts/python ml/finetune.py --export    # train on everything, write public/models/squares.onnx
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from convert_chesscog import DL, load
from crops import CLASSES, H_IN, W_IN, load_examples, square_crops, to_input

ROOT = Path(__file__).parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(examples, jitter=6):
    xs, ys = [], []
    for ex in examples:
        for k in range(jitter):
            cs = ex["corners"] if k == 0 else [[x + random.uniform(-5, 5), y + random.uniform(-5, 5)] for x, y in ex["corners"]]
            xs.append(square_crops(ex["image"], cs))
            ys += [CLASSES.index(l) for l in ex["labels"]]
    return torch.from_numpy(to_input(np.concatenate(xs))), torch.tensor(ys)


def augment(x: torch.Tensor) -> torch.Tensor:
    if random.random() < .5:
        x = x.flip(3)
    b = x.shape[0]
    gain = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - .5) * .5
    bias = (torch.rand(b, 3, 1, 1, device=x.device) - .5) * .4
    return x * gain + bias


ARCH = "mnv3"


def make_model(arch: str) -> nn.Module:
    if arch == "resnet18":  # chesscog's occupancy backbone: accurate but ~6 s per photo in a browser
        model = load(DL / "occupancy_classifier" / "ResNet.pt").model
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        return model
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    return model


def train(examples, epochs=12):
    xt, yt = build(examples)
    xt, yt = xt.to(DEVICE), yt.to(DEVICE)
    model = make_model(ARCH)
    model.to(DEVICE)
    steps = epochs * ((len(xt) + 63) // 64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    counts = torch.bincount(yt, minlength=len(CLASSES)).float().clamp(min=1)
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / counts) ** .5)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), device=DEVICE)
        for i in range(0, len(xt), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss_fn(model(augment(xt[idx])), yt[idx]).backward()
            opt.step(); sched.step()
    return model.eval().cpu()


@torch.no_grad()
def score(model, ex):
    x = torch.from_numpy(to_input(square_crops(ex["image"], ex["corners"])))
    pred = [CLASSES[k] for k in model(x).argmax(1).tolist()]
    truth = ex["labels"]
    pieces = [(a, b) for a, b in zip(pred, truth) if b != "empty"]
    return sum(a == b for a, b in zip(pred, truth)), sum(a == b for a, b in pieces), len(pieces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", nargs="*", metavar="GROUP",
                    help="hold out each position group in turn (all groups if none named)")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--arch", choices=["mnv3", "resnet18"], default="mnv3")
    a = ap.parse_args()
    global ARCH
    ARCH = a.arch
    random.seed(0); torch.manual_seed(0)
    examples = load_examples(ROOT / "training-data")
    print(f"{len(examples)} photos, training on {DEVICE}", flush=True)
    if a.holdout is not None:
        # Hold out a whole position at a time: the same position from another angle would leak.
        groups = a.holdout or sorted({e["group"] for e in examples})
        tot = np.zeros(4)
        for g in groups:
            test = [e for e in examples if e["group"] == g]
            model = train([e for e in examples if e["group"] != g], a.epochs)
            for ex in test:
                sq, pc, n = score(model, ex)
                tot += (sq, pc, n, 1)
                print(f"  held out {g}/{ex['name']}: squares {sq}/64, pieces {pc}/{n}", flush=True)
        print(f"squares {tot[0] / 64 / tot[3]:.1%}, pieces {tot[1] / tot[2]:.1%} over {int(tot[3])} photos")
    if a.export:
        model = train(examples, a.epochs)
        out = ROOT / "public" / "models"
        out.mkdir(parents=True, exist_ok=True)
        fp32 = Path(__file__).parent / "models" / "squares_fp32.onnx"
        fp32.parent.mkdir(exist_ok=True)
        torch.onnx.export(model, torch.randn(1, 3, H_IN, W_IN), fp32, input_names=["input"], output_names=["logits"],
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
        dst = out / "squares.onnx"
        if ARCH == "resnet18":  # big enough that 8-bit weights are worth it
            from onnxruntime.quantization import QuantType, quantize_dynamic
            quantize_dynamic(str(fp32), str(dst), weight_type=QuantType.QUInt8)
        else:
            dst.write_bytes(fp32.read_bytes())
        print("wrote", dst, dst.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
