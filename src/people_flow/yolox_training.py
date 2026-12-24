"""GPU fine-tuning of a pinned upstream YOLOX-m, with the existing ONNX contract."""

import argparse
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .assets import sha256
from .detection import YOLOXDetector
from .evaluation import box_metrics
from .training import evaluate_model, write_csv
from .training_data import DATASET_SHA256, Sample, load_splits, prepare_dataset, read_sample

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


class YOLOXImages(Dataset):
    def __init__(self, samples: list[Sample], augment: bool = True):
        self.samples, self.augment = samples, augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        frame, boxes = read_sample(self.samples[index])
        if self.augment:
            if random.random() < 0.5:
                frame = cv2.flip(frame, 1)
                boxes[:, [0, 2]] = frame.shape[1] - boxes[:, [2, 0]]
            frame = np.clip(frame.astype(np.float32) * random.uniform(0.8, 1.2), 0, 255).astype(
                np.uint8
            )
        blob, _, _, scale = YOLOXDetector.prepare_frame(frame)
        if len(boxes) > 50:
            raise ValueError("Training input exceeds 50 labeled pedestrians")
        labels = np.zeros((50, 5), dtype=np.float32)
        labels[: len(boxes), 1:3] = (boxes[:, :2] + boxes[:, 2:]) * (scale / 2)
        labels[: len(boxes), 3:5] = (boxes[:, 2:] - boxes[:, :2]) * scale
        return torch.from_numpy(blob[0]), torch.from_numpy(labels)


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


def validate(
    model: RGBYOLOX, decoder: YOLOXDetector, samples: list[Sample], device: torch.device
) -> dict:
    model.eval()
    predictions, targets = [], []
    with torch.inference_mode():
        for sample in samples:
            frame, boxes = read_sample(sample)
            blob, width, height, scale = YOLOXDetector.prepare_frame(frame)
            raw = model(torch.from_numpy(blob).to(device)).float().cpu().numpy()[0]
            predictions.append(decoder.decode(raw, width, height, scale))
            targets.append(boxes)
    return box_metrics(predictions, targets)


def train(
    data: Path,
    source: Path,
    checkpoint: Path,
    output: Path,
    epochs: int = 20,
    batch_size: int = 4,
    learning_rate: float = 0.0002,
) -> dict:
    if not torch.cuda.is_available():
        raise ValueError("CUDA GPU required; select the free T4 runtime in Colab")
    if not 1 <= epochs <= 100 or not 1 <= batch_size <= 16 or not 0 < learning_rate <= 0.01:
        raise ValueError("Invalid training hyperparameters")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty experiment directory")
    splits = load_splits(data)
    output.mkdir(parents=True, exist_ok=True)
    seed = 42
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    model = load_model(source, checkpoint)
    baseline = output / "baseline.onnx"
    trained = output / "yolox-m.onnx"
    export_model(model, baseline)
    decoder = YOLOXDetector(baseline, threshold=0.001)
    model.to(device)
    baseline_val_gpu = validate(model, decoder, splits["val"], device)
    from yolox.utils import ModelEMA

    ema = ModelEMA(model)
    loader = DataLoader(
        YOLOXImages(splits["train"]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, nesterov=True, weight_decay=0.0005
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=learning_rate * 0.1
    )
    scaler = torch.amp.GradScaler("cuda")
    best_ap, best_epoch = -1.0, 0
    history = []
    print(
        json.dumps({"baseline_validation": baseline_val_gpu, "gpu": torch.cuda.get_device_name(0)}),
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        losses = []
        lr = optimizer.param_groups[0]["lr"]
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(images, labels)["total_loss"]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            losses.append(float(loss.detach()))
        metrics = validate(ema.ema, decoder, splits["val"], device)
        if metrics["ap50_95"] > best_ap:
            best_ap, best_epoch = metrics["ap50_95"], epoch
            torch.save(
                {key: value.detach().cpu() for key, value in ema.ema.state_dict().items()},
                output / "best.pt",
            )
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "learning_rate": lr,
                "val_ap50": metrics["ap50"],
                "val_ap50_95": metrics["ap50_95"],
                "val_count_mae": metrics["count_mae"],
            }
        )
        write_csv(output / "history.csv", history)
        print(json.dumps(history[-1]), flush=True)
        scheduler.step()
    model.cpu()
    model.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=True))
    export_model(model, trained)
    baseline_val, _ = evaluate_model(baseline, splits["val"], "yolox")
    final_val, _ = evaluate_model(trained, splits["val"], "yolox")
    initial_test, initial_rows = evaluate_model(baseline, splits["test"], "yolox")
    final_test, final_rows = evaluate_model(trained, splits["test"], "yolox")
    write_csv(output / "baseline-test.csv", initial_rows)
    write_csv(output / "finetuned-test.csv", final_rows)
    parity_frame, _ = read_sample(splits["val"][0])
    blob, _, _, _ = YOLOXDetector.prepare_frame(parity_frame)
    with torch.inference_mode():
        expected = model(torch.from_numpy(blob)).numpy()
    net = YOLOXDetector(trained, threshold=0.001).net
    net.setInput(blob)
    actual = net.forward()
    np.testing.assert_allclose(actual, expected, rtol=0.003, atol=0.003)
    result = {
        "architecture": "YOLOX-m, 640x640, 80 COCO classes; person=0",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "upstream_revision": UPSTREAM_REVISION,
        "initial_checkpoint_sha256": sha256(checkpoint),
        "dataset": "Penn-Fudan",
        "dataset_sha256": DATASET_SHA256,
        "split_sha256": sha256(data / "split.json"),
        "splits": {key: [item.name for item in values] for key, values in splits.items()},
        "training": {
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "best_epoch": best_epoch,
            "selection": "highest validation AP50:95 among trained EMA checkpoints; no test-based tuning",
            "optimizer": "SGD momentum=0.9 nesterov=True weight_decay=0.0005; cosine decay to 0.1 initial LR",
            "trainable": "all network parameters; BatchNorm running statistics frozen",
            "augmentation": "horizontal flip p=0.5, brightness multiplier U(0.8,1.2)",
            "precision": "CUDA AMP float16 with float32 parameters; validation/export float32",
            "ema": "upstream ModelEMA defaults",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "onnx": onnx.__version__,
        },
        "selection_validation": {
            "backend": "PyTorch CUDA float32 + CPU decoder",
            "baseline": baseline_val_gpu,
            "best_trained_ap50_95": best_ap,
        },
        "validation": {"baseline": baseline_val, "finetuned": final_val},
        "test": {"baseline": initial_test, "finetuned": final_test},
        "weights": {
            "baseline": {"filename": baseline.name, "sha256": sha256(baseline)},
            "finetuned": {"filename": trained.name, "sha256": sha256(trained)},
        },
        "export_parity": {
            "rtol": 0.003,
            "atol": 0.003,
            "max_abs_difference": float(np.abs(actual - expected).max()),
            "samples": 1,
        },
        "limitations": [
            "Only 72 training images and 24 validation images, all from Penn. Fudan test contains 74 images from a separate collection.",
            "The test set was already used to report the earlier SSDLite experiment; it was not used for selecting this run's epoch or hyperparameters.",
            "No crowded/low-light validation and no ground-truth video crossings. A larger model does not itself establish improved counting on arbitrary videos.",
        ],
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"test": result["test"], "weights": result["weights"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    args = parser.parse_args()
    prepare_dataset(args.data, args.archive)
    train(
        args.data,
        args.source,
        args.checkpoint,
        args.output,
        args.epochs,
        args.batch_size,
        args.learning_rate,
    )


if __name__ == "__main__":
    main()
