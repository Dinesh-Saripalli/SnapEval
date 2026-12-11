"""Fine-tune the 13-class square classifier (empty + 12 pieces) on our labeled photos.

The network and its starting weights are ChessLens's square CNN (github.com/zeljko1611/ChessLens,
MIT), already trained on many plastic tournament sets; the weights are downloaded on the first run.
Data: training-data/real (start positions) and training-data/examples/*.json, which the app's
"Save as training example" button produces.

    ml/.venv/Scripts/python ml/finetune.py --holdout "K*" I   # accuracy on groups left out of training
    ml/.venv/Scripts/python ml/finetune.py --export           # train on everything, write the app's two models
    ml/.venv/Scripts/python ml/finetune.py --holdout --size 48  # accuracy with the GPU model's bigger crops
"""
import argparse
import random
import urllib.request
from fnmatch import fnmatchcase as fnmatch
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import crops
from crops import CLASSES, MEAN, STD, load_examples, square_crops

ROOT = Path(__file__).parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS_URL = "https://raw.githubusercontent.com/zeljko1611/ChessLens/HEAD/models/square_cnn.pt"
WEIGHTS = Path(__file__).parent / "downloads" / "chesslens_square_cnn.pt"


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class SquareNet(nn.Module):
    """ChessLens's small VGG-like network (~0.84M parameters), from its training/train_cnn.py."""

    def __init__(self, num_classes: int = len(CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), nn.MaxPool2d(2), conv_block(32, 64), nn.MaxPool2d(2),
            conv_block(64, 128), nn.MaxPool2d(2), conv_block(128, 192),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def pretrained() -> SquareNet:
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(exist_ok=True)
        print(f"downloading {WEIGHTS_URL}", flush=True)
        urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS)
    model = SquareNet()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))  # its classes are in our CLASSES order
    return model


def build(examples, jitter=4):
    """uint8 crops (N, 3, H, W) and labels; extra copies with the corners moved a few pixels."""
    xs, ys = [], []
    for ex in examples:
        for k in range(jitter):
            cs = ex["corners"] if k == 0 else [[x + random.uniform(-5, 5), y + random.uniform(-5, 5)] for x, y in ex["corners"]]
            xs.append(square_crops(ex["image"], cs).transpose(0, 3, 1, 2))
            ys += [CLASSES.index(l) for l in ex["labels"]]
    return torch.from_numpy(np.concatenate(xs)), torch.tensor(ys)


def augment(x: torch.Tensor) -> torch.Tensor:
    """ChessLens's augmentation on [0, 1] RGB: flips, small shifts, light, colour, greyscale, blur, noise."""
    b, dev = x.shape[0], x.device
    u = lambda *shape, lo, hi: torch.empty(*shape, device=dev).uniform_(lo, hi)
    pick = lambda p: (torch.rand(b, device=dev) < p).view(b, 1, 1, 1)
    x = torch.where(pick(.5), x.flip(-1), x)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = theta[:, 1, 1] = u(b, lo=.92, hi=1.08)
    theta[:, 0, 2] = u(b, lo=-.1, hi=.1)
    theta[:, 1, 2] = u(b, lo=-.06, hi=.06)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), padding_mode="border", align_corners=False)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * u(b, 1, 1, 1, lo=.6, hi=1.4) + mean
    x = x * u(b, 1, 1, 1, lo=.65, hi=1.35) * u(b, 3, 1, 1, lo=.8, hi=1.2) + u(b, 3, 1, 1, lo=-.06, hi=.06)
    x = torch.where(pick(.2), x.mean(1, keepdim=True).expand_as(x), x)
    x = torch.where(pick(.3), F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1), x)
    x = x + torch.randn_like(x) * u(b, 1, 1, 1, lo=0, hi=.05)
    return x.clamp(0, 1)


def train(examples, epochs=15, lr=5e-4):
    xt, yt = build(examples)
    xt, yt = xt.to(DEVICE), yt.to(DEVICE)
    model = pretrained().to(DEVICE)
    steps = epochs * ((len(xt) + 127) // 128)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), device=DEVICE)
        for i in range(0, len(xt), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            x = (augment(xt[idx].float() / 255) - MEAN) / STD
            F.cross_entropy(model(x), yt[idx]).backward()
            opt.step(); sched.step()
    return model.eval().cpu()


@torch.no_grad()
def score(model, ex):
    x = (torch.from_numpy(square_crops(ex["image"], ex["corners"]).transpose(0, 3, 1, 2)).float() / 255 - MEAN) / STD
    pred = [CLASSES[k] for k in model(x).argmax(1).tolist()]
    truth = ex["labels"]
    pieces = [(a, b) for a, b in zip(pred, truth) if b != "empty"]
    return sum(a == b for a, b in zip(pred, truth)), sum(a == b for a, b in pieces), len(pieces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", nargs="*", metavar="GROUP",
                    help="hold out each position group in turn (all if none named); a pattern like 'K*' holds out several")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--size", type=int, default=48, help="crop width for --holdout (48 = GPU model, 32 = CPU model)")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    examples = load_examples(ROOT / "training-data")
    print(f"{len(examples)} photos, training on {DEVICE}", flush=True)
    if a.holdout is not None:
        crops.set_size(a.size)
        # Hold out a whole position at a time: the same position from another angle would leak.
        groups = a.holdout or sorted({e["group"] for e in examples})
        tot = np.zeros(4)
        for g in groups:
            test = [e for e in examples if fnmatch(e["group"], g)]
            base, model = pretrained().eval(), train([e for e in examples if not fnmatch(e["group"], g)], a.epochs)
            for name, m in (("before fine-tuning", base), ("after", model)):
                t = np.sum([score(m, ex) for ex in test], 0)
                print(f"  {g}, {name}: squares {t[0] / 64 / len(test):.1%}, pieces {t[1] / t[2]:.1%} ({len(test)} photos)", flush=True)
            tot += (*t, len(test))
        print(f"after fine-tuning: squares {tot[0] / 64 / tot[3]:.1%}, pieces {tot[1] / tot[2]:.1%} over {int(tot[3])} photos")
    if a.export:
        import tempfile
        models = ROOT / "public" / "models"
        models.mkdir(parents=True, exist_ok=True)
        # WebGPU devices: 48 x 96 crops, full precision.
        crops.set_size(48)
        export(train(examples, a.epochs), models / "squares48.onnx")
        # Devices without WebGPU: 32 x 64 crops, 8-bit, to stay fast on the CPU.
        crops.set_size(32)
        with tempfile.TemporaryDirectory() as tmp:
            fp32 = Path(tmp) / "squares32.onnx"
            export(train(examples, a.epochs), fp32)
            quantize(fp32, models / "squares-q8.onnx", examples)


def export(model, out: Path):
    torch.onnx.export(model, torch.zeros(1, 3, crops.H_IN, crops.W_IN), out, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    print(f"wrote {out} {out.stat().st_size // 1024} KB")


def quantize(src: Path, out: Path, examples):
    """8-bit copy for phones without WebGPU: about 1.6x faster in the browser's CPU path, 4x smaller,
    and it picks the same class as the full model on 99.98% of our squares."""
    import tempfile
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from crops import to_input

    class Calibration(CalibrationDataReader):
        def __init__(self):
            self.it = (to_input(square_crops(e["image"], e["corners"])) for e in examples[::4])

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"input": x}

    with tempfile.TemporaryDirectory() as tmp:
        pre = Path(tmp) / "pre.onnx"
        quant_pre_process(str(src), str(pre))
        quantize_static(str(pre), str(out), Calibration(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    print(f"wrote {out} {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
