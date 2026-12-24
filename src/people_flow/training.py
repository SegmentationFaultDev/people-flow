"""CPU head fine-tuning, validation-only selection and ONNX evaluation."""

import csv
import json
import platform
import random
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import onnx
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.image_list import ImageList

from .assets import sha256
from .detection import make_detector
from .evaluation import box_metrics
from .training_data import DATASET_SHA256, Sample, load_splits, read_sample


class Pedestrians(Dataset):
    def __init__(self, samples: list[Sample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, boxes = read_sample(self.samples[index])
        image = (
            torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        )
        boxes = torch.from_numpy(boxes)
        if torch.rand(()) < 0.5:
            image = image.flip(-1)
            boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]
        return image, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)}


def collate(batch):
    return tuple(zip(*batch, strict=True))


class RawSSDLite(nn.Module):
    """Export boxes and person scores; leave NMS to the OpenCV runtime."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head
        self.box_coder = model.box_coder
        dummy = torch.zeros(1, 3, 320, 320)
        with torch.no_grad():
            features = list(self.backbone(dummy).values())
            anchors = model.anchor_generator(ImageList(dummy, [(320, 320)]), features)[0]
        self.register_buffer("anchors", anchors)

    def forward(self, images):
        features = list(self.backbone(images).values())
        raw = self.head(features)
        boxes = self.box_coder.decode_single(raw["bbox_regression"][0], self.anchors).clamp(0, 320)
        scores = raw["cls_logits"][0].softmax(-1)[:, 1:2]
        return torch.cat((boxes, scores), dim=-1).unsqueeze(0)


def export_model(model, destination: Path) -> None:
    model.eval()
    wrapper = RawSSDLite(model).eval()
    torch.onnx.export(
        wrapper,
        torch.zeros(1, 3, 320, 320),
        str(destination),
        input_names=["images"],
        output_names=["boxes_and_person_scores"],
        opset_version=12,
        dynamo=False,
    )
    graph = onnx.load(str(destination))
    onnx.helper.set_model_props(
        graph,
        {
            "detector": "people-flow-ssdlite320",
            "input": "RGB NCHW float32, (pixel-127.5)/127.5, stretch to 320x320",
            "output": "3234 xyxy boxes in 320x320 coordinates and COCO person softmax score; external NMS",
        },
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, str(destination))


def evaluate_model(
    weights: Path, samples: list[Sample], detector_name: str = "ssdlite"
) -> tuple[dict, list[dict]]:
    detector = make_detector(detector_name, weights, threshold=0.001)
    predictions, targets, rows = [], [], []
    for sample in samples:
        image, boxes = read_sample(sample)
        start = perf_counter_ns()
        found = detector.detect(image)
        duration = perf_counter_ns() - start
        predictions.append(found)
        targets.append(boxes)
        rows.append(
            {
                "image": sample.name,
                "annotated": len(boxes),
                "detected": sum(item.score >= 0.35 for item in found),
                "duration_ns": duration,
            }
        )
    metrics = box_metrics(predictions, targets)
    observations = [row["duration_ns"] / 1e6 for row in rows[5:]]
    metrics["latency"] = {
        "percentiles_ms": dict(
            zip(
                ("p50", "p90", "p95", "p98", "p99"),
                np.percentile(observations, (50, 90, 95, 98, 99)).tolist(),
                strict=True,
            )
        )
        if observations
        else {},
        "observations": len(observations),
        "warmup_images": min(5, len(rows)),
        "scope": f"{detector_name} detect, including preprocessing, CPU OpenCV inference, decode and NMS; excludes image loading",
        "method": "numpy.percentile, linear interpolation, individual images",
        "tail_limit": len(observations) < 1000,
    }
    return metrics, rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(
    data: Path, output: Path, epochs: int = 8, batch_size: int = 4, learning_rate: float = 0.001
) -> dict:
    if not 1 <= epochs <= 100 or not 2 <= batch_size <= 16 or not 0 < learning_rate <= 0.1:
        raise ValueError("Use 1–100 epochs, batch size 2–16 and learning rate in (0, 0.1]")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty training output directory")
    splits = load_splits(data)
    output.mkdir(parents=True, exist_ok=True)
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    torch.use_deterministic_algorithms(True)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights, trainable_backbone_layers=0)
    model.backbone.requires_grad_(False)
    baseline = output / "baseline.onnx"
    candidate = output / "candidate.onnx"
    best = output / "pedestrian.onnx"
    export_model(model, baseline)
    baseline_val, _ = evaluate_model(baseline, splits["val"])
    loader = DataLoader(
        Pedestrians(splits["train"]),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    if not len(loader):
        raise ValueError("Training split is smaller than the batch size")
    optimizer = torch.optim.SGD(
        model.head.parameters(), lr=learning_rate, momentum=0.9, weight_decay=0.0005
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.3)
    history = []
    best_ap = -1.0
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        model.backbone.eval()
        for module in model.head.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        losses = []
        lr = optimizer.param_groups[0]["lr"]
        for images, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = sum(model(list(images), list(targets)).values())
            if not torch.isfinite(loss):
                raise ValueError("Training loss became non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 10)
            optimizer.step()
            losses.append(float(loss.detach()))
        export_model(model, candidate)
        metrics, _ = evaluate_model(candidate, splits["val"])
        if metrics["ap50_95"] > best_ap:
            best_ap, best_epoch = metrics["ap50_95"], epoch
            best.write_bytes(candidate.read_bytes())
            torch.save(model.state_dict(), output / "best.pt")
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "learning_rate": lr,
            "val_ap50": metrics["ap50"],
            "val_ap50_95": metrics["ap50_95"],
            "val_count_mae": metrics["count_mae"],
        }
        history.append(row)
        write_csv(output / "history.csv", history)
        print(json.dumps(row), flush=True)
        scheduler.step()
    candidate.unlink()
    final_val, _ = evaluate_model(best, splits["val"])
    baseline_test, baseline_rows = evaluate_model(baseline, splits["test"])
    trained_test, trained_rows = evaluate_model(best, splits["test"])
    write_csv(output / "baseline-test.csv", baseline_rows)
    write_csv(output / "finetuned-test.csv", trained_rows)
    result = {
        "dataset": "Penn-Fudan",
        "dataset_sha256": DATASET_SHA256,
        "split_sha256": sha256(data / "split.json"),
        "splits": {key: [sample.name for sample in values] for key, values in splits.items()},
        "architecture": "torchvision SSDLite320 MobileNetV3 Large, COCO 91-class head; person class 1",
        "initial_weights": weights.url,
        "training": {
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "optimizer": "SGD momentum=0.9 weight_decay=0.0005; StepLR step=4 gamma=0.3",
            "augmentation": "random horizontal flip p=0.5",
            "trainable": "SSD classification and box regression heads; backbone and all batch-normalization statistics frozen",
            "device": "cpu",
            "torch_threads": 4,
            "selection": "maximum validation AP50:95 among trained epochs; test unused for selection",
            "best_epoch": best_epoch,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "onnx": onnx.__version__,
        },
        "weights": {
            "baseline": {"filename": baseline.name, "sha256": sha256(baseline)},
            "finetuned": {"filename": best.name, "sha256": sha256(best)},
        },
        "validation": {"baseline": baseline_val, "finetuned": final_val},
        "test": {"baseline": baseline_test, "finetuned": trained_test},
        "limitations": [
            "Only 72 training and 24 validation images from Penn; 74 test images from the held-out Fudan collection.",
            "The dataset contains upright, relatively large pedestrians and no negative-only images; it does not establish performance in crowds, at night, or on arbitrary cameras.",
            "Image detection/count metrics do not measure video tracking or entry/exit accuracy. Video smoke tests without annotations are not an accuracy benchmark.",
            "Latency observations are a single sequential run with fewer than 1000 images; tail percentiles are descriptive only.",
        ],
    }
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
