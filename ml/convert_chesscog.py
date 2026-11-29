"""Convert chesscog's pretrained classifiers (MIT, github.com/georg-wolflein/chesscog) to ONNX.

Loads the .pt files with torch's weights-only unpickler and an explicit allowlist, so no
code inside them runs. chesscog's own wrapper classes are replaced by empty stand-ins.

    ml/.venv/Scripts/python ml/convert_chesscog.py
"""
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torchvision.models import inception, resnet

HERE = Path(__file__).parent
DL = HERE / "downloads"
OUT = HERE / "models"


def stub(module: str, name: str) -> type:
    cls = type(name, (nn.Module,), {"forward": lambda self, x: self.model(x)})
    cls.__module__ = module
    mod = sys.modules.setdefault(module, types.ModuleType(module))
    setattr(mod, name, cls)
    return cls


OccResNet = stub("chesscog.occupancy_classifier.models", "ResNet")
PieceInception = stub("chesscog.piece_classifier.models", "InceptionV3")

nnm = torch.nn.modules
torch.serialization.add_safe_globals([
    set, OccResNet, PieceInception,
    nnm.activation.ReLU, nnm.batchnorm.BatchNorm2d, nnm.container.Sequential, nnm.conv.Conv2d,
    nnm.linear.Linear, nnm.pooling.AdaptiveAvgPool2d, nnm.pooling.MaxPool2d, nnm.dropout.Dropout,
    resnet.BasicBlock, resnet.ResNet,
    inception.BasicConv2d, inception.Inception3, inception.InceptionA, inception.InceptionAux,
    inception.InceptionB, inception.InceptionC, inception.InceptionD, inception.InceptionE,
])


def load(path: Path) -> nn.Module:
    m = torch.load(path, map_location="cpu", weights_only=True)
    m.eval()
    if hasattr(m.model, "aux_logits"):
        m.model.aux_logits = False  # eval mode ignores the aux head; drop it from the graph
        m.model.AuxLogits = None
    return m


def export(model: nn.Module, shape: tuple, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    x = torch.randn(1, *shape)
    torch.onnx.export(
        model, x, OUT / f"{name}.onnx", input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    print(name, (OUT / f"{name}.onnx").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    export(load(DL / "occupancy_classifier" / "ResNet.pt"), (3, 100, 100), "chesscog_occupancy")
    export(load(DL / "piece_classifier" / "InceptionV3.pt"), (3, 299, 299), "chesscog_pieces")
