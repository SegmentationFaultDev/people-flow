"""Pinned YOLOX-m loading and ONNX export for CrowdHuman training."""

import argparse
import subprocess
import sys
from pathlib import Path

import onnx
import torch
from torch import nn

from .assets import sha256

UPSTREAM_REVISION = "6ddff4824372906469a7fae2dc3206c7aa4bbaee"
INITIAL_SHA256 = "60076992b32da82951c90cfa7bd6ab70eba9eda243e08b940a396f60ac2d19b6"


class RGBYOLOX(nn.Module):
    """Keep the application's RGB input while upstream COCO weights expect BGR."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, targets=None):
        bgr = torch.cat((images[:, 2:3], images[:, 1:2], images[:, 0:1]), dim=1)
        return self.model(bgr, targets)


def load_model(source: Path, checkpoint: Path):
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != UPSTREAM_REVISION:
        raise ValueError("Use the pinned upstream YOLOX revision")
    subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD"], check=True)
    sys.path.insert(0, str(source))
    from yolox.exp import get_exp

    if sha256(checkpoint) != INITIAL_SHA256:
        raise ValueError("Initial YOLOX-m checkpoint checksum mismatch")
    model = get_exp(exp_name="yolox-m").get_model()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.head.decode_in_inference = False
    return RGBYOLOX(model)


def export_model(model: RGBYOLOX, destination: Path) -> None:
    model.cpu().eval()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, 640, 640),
        str(destination),
        opset_version=12,
        dynamo=False,
        input_names=["images"],
        output_names=["predictions"],
    )
    graph = onnx.load(str(destination))
    onnx.helper.set_model_props(
        graph,
        {
            "architecture": "YOLOX-m",
            "upstream_revision": UPSTREAM_REVISION,
            "input": "RGB float32 NCHW 0..255; 640x640 top-left letterbox with fill=114",
            "output": "1x8400x85 encoded offsets, objectness and 80 COCO class scores; decoded and NMS-filtered by YOLOXDetector",
        },
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, str(destination))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the original COCO YOLOX-m on CPU")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path to preserve existing weights")
    torch.set_num_threads(2)
    model = load_model(args.source, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_model(model, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
