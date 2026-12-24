"""A GPU pilot on the complete CrowdHuman training split, without replacing app weights."""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .assets import sha256
from .crowdhuman import (
    FILES,
    MIRROR_REVISION,
    crowd_metrics,
    evaluation_splits,
    load_annotations,
    prepare_images,
    read_image,
)
from .detection import YOLOXDetector
from .training import write_csv
from .yolox_training import export_model, load_model


class CrowdImages(Dataset):
    def __init__(self, samples, augment=True):
        self.samples, self.augment = samples, augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        frame, boxes, ignored = read_image(self.samples[index])
        if self.augment:
            if random.random() < 0.5:
                frame = cv2.flip(frame, 1)
                for values in (boxes, ignored):
                    values[:, [0, 2]] = frame.shape[1] - values[:, [2, 0]]
            frame = np.clip(frame.astype(np.float32) * random.uniform(0.8, 1.2), 0, 255).astype(
                np.uint8
            )
        blob, _, _, scale = YOLOXDetector.prepare_frame(frame)
        labels = np.zeros((len(boxes), 5), dtype=np.float32)
        labels[:, 1:3] = (boxes[:, :2] + boxes[:, 2:]) * (scale / 2)
        labels[:, 3:5] = (boxes[:, 2:] - boxes[:, :2]) * scale
        return (
            torch.from_numpy(blob[0]),
            torch.from_numpy(labels),
            torch.from_numpy(ignored * scale),
        )


def collate_images(batch):
    images, labels, ignored = zip(*batch, strict=True)
    targets = torch.zeros(len(batch), max(1, max(map(len, labels))), 5)
    for index, values in enumerate(labels):
        targets[index, : len(values)] = values
    return torch.stack(images), targets, ignored


def anchor_centers(device):
    centers = []
    size = YOLOXDetector.size
    for stride in (8, 16, 32):
        y, x = torch.meshgrid(
            torch.arange(size // stride, device=device),
            torch.arange(size // stride, device=device),
            indexing="ij",
        )
        centers.append((torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5) * stride)
    return torch.cat(centers)


def ignored_anchor_mask(regions, centers):
    masks = []
    for boxes in regions:
        boxes = boxes.to(device=centers.device)
        inside = (
            (centers[:, None] >= boxes[None, :, :2]) & (centers[:, None] < boxes[None, :, 2:])
        ).all(dim=-1)
        masks.append(inside.any(dim=1))
    return torch.stack(masks).reshape(-1, 1)


class IgnoreObjectness(nn.Module):
    """Exclude negative anchors inside ignored regions; retain every positive match."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.excluded = None

    def forward(self, logits, targets):
        losses = self.base(logits, targets)
        if self.excluded is not None and logits.shape == self.excluded.shape:
            losses = losses.masked_fill(self.excluded & (targets == 0), 0)
        return losses


def infer(model, decoder, samples, device):
    model.eval()
    predictions, targets, ignored = [], [], []
    with torch.inference_mode():
        for sample in samples:
            frame, boxes, excluded = read_image(sample)
            blob, width, height, scale = YOLOXDetector.prepare_frame(frame)
            raw = model(torch.from_numpy(blob).to(device)).float().cpu().numpy()[0]
            predictions.append(decoder.decode(raw, width, height, scale))
            targets.append(boxes)
            ignored.append(excluded)
    return predictions, targets, ignored


def evaluate(model, decoder, samples, device):
    return crowd_metrics(*infer(model, decoder, samples, device))


def train(data, source, checkpoint, output, epochs=3, batch_size=4, learning_rate=0.0005):
    if not torch.cuda.is_available():
        raise ValueError("A CUDA GPU is required")
    if not 1 <= epochs <= 20 or not 1 <= batch_size <= 8 or not 0 < learning_rate <= 0.002:
        raise ValueError("Invalid training hyperparameters")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty experiment directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    prepare_images(data)
    training = load_annotations(data, "train")
    official_val = load_annotations(data, "val")
    validation, test = evaluation_splits(official_val)
    if {sample.name for sample in training} & {sample.name for sample in official_val}:
        raise ValueError("Training and validation image identifiers overlap")
    output.mkdir(parents=True, exist_ok=True)
    split = {
        "train": [sample.name for sample in training],
        "selection_val": [sample.name for sample in validation],
        "heldout_test": [sample.name for sample in test],
    }
    (output / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    device = torch.device("cuda")
    model = load_model(source, checkpoint)
    export_model(model, output / "baseline.onnx")
    decoder = YOLOXDetector(output / "baseline.onnx", threshold=0.001)
    model.to(device)
    baseline_val = evaluate(model, decoder, validation, device)
    best_ap, best_epoch = baseline_val["ap50_95"], 0
    torch.save(
        {key: value.detach().cpu() for key, value in model.state_dict().items()}, output / "best.pt"
    )
    criterion = IgnoreObjectness(model.model.head.bcewithlog_loss)
    model.model.head.bcewithlog_loss = criterion
    from yolox.utils import ModelEMA

    ema = ModelEMA(model)
    centers = anchor_centers(device)
    loader = DataLoader(
        CrowdImages(training),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_images,
        pin_memory=True,
        generator=torch.Generator().manual_seed(42),
    )
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, nesterov=True, weight_decay=0.0005
    )
    scaler = torch.amp.GradScaler("cuda")
    accumulation = 2
    total_steps = epochs * len(loader)
    history = []
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "train_images": len(training),
                "baseline_validation": baseline_val,
            }
        ),
        flush=True,
    )
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        losses = []
        optimizer.zero_grad(set_to_none=True)
        for step, (images, labels, ignored) in enumerate(loader):
            global_step = (epoch - 1) * len(loader) + step
            warmup = min(1.0, (global_step + 1) / 100)
            lr = (
                learning_rate
                * warmup
                * (0.1 + 0.9 * (1 + math.cos(math.pi * global_step / total_steps)) / 2)
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            images, labels = (
                images.to(device, non_blocking=True),
                labels.to(device, non_blocking=True),
            )
            criterion.excluded = ignored_anchor_mask(ignored, centers)
            group_size = min(accumulation, len(loader) - (step // accumulation) * accumulation)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(images, labels)["total_loss"]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            scaler.scale(loss / group_size).backward()
            if (step + 1) % accumulation == 0 or step + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
            losses.append(float(loss.detach()))
            if (step + 1) % 100 == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "step": step + 1,
                            "steps": len(loader),
                            "loss": float(np.mean(losses[-100:])),
                            "elapsed_seconds": round(time.monotonic() - started),
                        }
                    ),
                    flush=True,
                )
        metrics = evaluate(ema.ema, decoder, validation, device)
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
                "val_ap50_95": metrics["ap50_95"],
                "val_ap50": metrics["ap50"],
            }
        )
        write_csv(output / "history.csv", history)
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "ema": ema.ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
            },
            output / "last.pt",
        )
        print(json.dumps(history[-1]), flush=True)
    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    selected_val = evaluate(model, decoder, validation, device)
    selected_test = evaluate(model, decoder, test, device)
    baseline = load_model(source, checkpoint).to(device)
    baseline_test = evaluate(baseline, decoder, test, device)
    model.cpu()
    export_model(model, output / "yolox-crowdhuman.onnx")
    blob, _, _, _ = YOLOXDetector.prepare_frame(read_image(validation[0])[0])
    with torch.inference_mode():
        expected = model(torch.from_numpy(blob)).numpy()
    net = YOLOXDetector(output / "yolox-crowdhuman.onnx", threshold=0.001).net
    net.setInput(blob)
    actual = net.forward()
    np.testing.assert_allclose(actual, expected, rtol=0.003, atol=0.003)
    report = {
        "dataset": "CrowdHuman",
        "source": "https://www.crowdhuman.org/download.html",
        "mirror_revision": MIRROR_REVISION,
        "file_checksums": {name: checksum for name, (_, checksum) in FILES.items()},
        "initial_checkpoint_sha256": sha256(checkpoint),
        "split_sha256": sha256(output / "split.json"),
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "accumulation": accumulation,
            "learning_rate": learning_rate,
            "best_epoch": best_epoch,
            "selection": "highest selection-val COCO bbox AP including epoch zero",
            "trainable": "all parameters; BatchNorm running statistics frozen",
            "ignored_regions": "negative objectness anchors whose centers lie inside ignored full-body boxes are excluded; positive matches retained",
            "augmentation": "horizontal flip p=0.5 and brightness U(0.8,1.2)",
            "optimizer": "SGD momentum .9, Nesterov, weight decay .0005; 100-step warmup then cosine to .1 initial LR; upstream EMA",
            "seed": 42,
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "validation": {"baseline": baseline_val, "selected": selected_val},
        "heldout_test": {"baseline": baseline_test, "selected": selected_test},
        "thresholds_selected_on_validation": {
            "baseline": max(baseline_val["operating_points"], key=lambda item: item["f1"])[
                "confidence"
            ],
            "selected": max(selected_val["operating_points"], key=lambda item: item["f1"])[
                "confidence"
            ],
        },
        "onnx_sha256": sha256(output / "yolox-crowdhuman.onnx"),
        "export_parity_max_abs_difference": float(np.abs(actual - expected).max()),
        "limitations": [
            "Three-epoch pilot on all 15000 training images; 300 official-val images select epoch and thresholds, 500 different official-val images are held out for final evaluation. Remaining official-val images unused.",
            "Clipped full-body boxes and COCO ignored-region matching, not official CrowdHuman AP/MR. The app caps predictions at 100 per image.",
            "Image detection metrics do not establish video tracking or crossing accuracy.",
            "Dataset restricted to non-commercial research and educational use; no dataset images redistributed.",
        ],
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "heldout_test": report["heldout_test"],
                "onnx_sha256": report["onnx_sha256"],
            }
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("data", "source", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    args = parser.parse_args()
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
