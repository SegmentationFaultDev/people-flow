"""Train on normal images, calibrate on held-out normals, evaluate once on the test set."""

from importlib.metadata import version
from pathlib import Path
import csv
import hashlib
import json
import platform
import time

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from .data import IMAGE_SIZE, manifest, read_image, split_normal, test_samples
from .models import create_model, image_score, load_model


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def train(root: Path, output: Path, model_names: list[str], seed: int = 42) -> None:
    cv2.setNumThreads(2)
    training, calibration = split_normal(root, seed)
    split = manifest(root, training, calibration)
    write_json(output / "split.json", split)
    source = (
        json.loads((root / "dataset.json").read_text()) if (root / "dataset.json").exists() else {}
    )
    for name in model_names:
        start = time.perf_counter()
        model = create_model(name)
        model.fit(training, seed)
        maps = [model.predict(read_image(p)) for p in calibration]
        scores = [image_score(heatmap) for heatmap in maps]
        metadata = {
            "model": name,
            "seed": seed,
            "image_size": IMAGE_SIZE,
            "training_images": len(training),
            "calibration_images": len(calibration),
            "image_threshold": float(np.quantile(scores, 0.95, method="higher")),
            "pixel_threshold": float(np.quantile(np.stack(maps), 0.999, method="higher")),
            "calibration": "Normal images only; image q=0.95, pixel q=0.999, method=higher",
            "training_seconds": time.perf_counter() - start,
            "dataset": source,
        }
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        model.save(folder)
        write_json(folder / "metadata.json", metadata)
        print(f"Fitted {name}: {len(training)} train, {len(calibration)} calibration")


def evaluate(root: Path, output: Path, reports: Path) -> dict:
    cv2.setNumThreads(2)
    split = json.loads((output / "split.json").read_text())
    for entries in split.values():
        for entry in entries:
            if hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Dataset changed since fitting: {entry['path']}")
    samples = test_samples(root)
    if {str(s.path.relative_to(root)) for s in samples} != {x["path"] for x in split["test"]}:
        raise ValueError("Test membership changed since fitting")
    reports.mkdir(parents=True, exist_ok=True)
    results = {}
    for folder in sorted(output.iterdir()):
        if not (folder / "metadata.json").exists():
            continue
        model, metadata = load_model(folder)
        first = read_image(samples[0].path)
        for _ in range(5):
            image_score(model.predict(first))
        records, truth, scores, pixel_truth, pixel_scores = [], [], [], [], []
        for sample in samples:
            image = read_image(sample.path)
            start = time.perf_counter()
            heatmap = model.predict(image)
            score = image_score(heatmap)
            elapsed = (time.perf_counter() - start) * 1000
            label = int(sample.defect != "good")
            predicted = int(score > metadata["image_threshold"])
            truth.append(label)
            scores.append(score)
            mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
            if sample.mask is not None:
                mask = cv2.imread(str(sample.mask), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"Cannot decode mask: {sample.mask}")
                mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
            pixel_truth.append((mask > 0).ravel())
            pixel_scores.append(heatmap.ravel())
            records.append(
                {
                    "path": str(sample.path.relative_to(root)),
                    "defect": sample.defect,
                    "label": label,
                    "prediction": predicted,
                    "score": score,
                    "latency_ms": elapsed,
                }
            )
        predictions = [r["prediction"] for r in records]
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predictions, average="binary", zero_division=0
        )
        times = np.array([r["latency_ms"] for r in records])
        normal = [r for r in records if r["label"] == 0]
        metrics = {
            "image_auroc": float(roc_auc_score(truth, scores)),
            "image_average_precision": float(average_precision_score(truth, scores)),
            "image_precision": float(precision),
            "image_recall": float(recall),
            "image_f1": float(f1),
            "test_normal_false_positive_rate": sum(r["prediction"] for r in normal) / len(normal),
            "pixel_auroc": float(
                roc_auc_score(np.concatenate(pixel_truth), np.concatenate(pixel_scores))
            ),
            "test_images": len(samples),
            "test_defects": sum(truth),
            "latency_ms": {
                f"p{p}": float(np.percentile(times, p, method="linear"))
                for p in (50, 90, 95, 98, 99)
            },
            "latency_protocol": {
                "observations": len(times),
                "warmup": 5,
                "percentile_method": "numpy.percentile, linear",
                "boundary": "model.predict + image_score; excludes I/O and rendering",
                "parallel_requests": 1,
                "opencv_threads": 2,
                "torch_threads": 2 if metadata["model"] == "resnet18-knn" else None,
            },
            "fit": metadata,
        }
        results[metadata["model"]] = metrics
        with (reports / f"{metadata['model']}-predictions.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(f"{metadata['model']}: AUROC={metrics['image_auroc']:.4f}, F1={f1:.4f}")
    report = {
        "models": results,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "packages": {
                p: version(p)
                for p in ("numpy", "opencv-python-headless", "torch", "torchvision", "scikit-learn")
            },
        },
    }
    write_json(reports / "metrics.json", report)
    write_json(reports / "split.json", split)
    return report


def benchmark(root: Path, output: Path, reports: Path, observations: int = 1000) -> dict:
    if observations < 1000:
        raise ValueError("Use at least 1000 observations for the dedicated p99 benchmark")
    cv2.setNumThreads(2)
    samples = test_samples(root)
    images = [read_image(sample.path) for sample in samples]
    report = {
        "observations_per_model": observations,
        "warmup": 20,
        "boundary": "model.predict + image_score; images predecoded, no rendering or model loading",
        "workload": "Test images repeated cyclically; one sequential request, CPU, no GPU",
        "percentile_method": "numpy.percentile, linear, individual operations",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "models": {},
    }
    reports.mkdir(parents=True, exist_ok=True)
    for folder in sorted(output.iterdir()):
        if not (folder / "metadata.json").exists():
            continue
        model, metadata = load_model(folder)
        for i in range(20):
            image_score(model.predict(images[i % len(images)]))
        records = []
        for i in range(observations):
            index = i % len(images)
            start = time.perf_counter()
            image_score(model.predict(images[index]))
            records.append(
                {
                    "operation": i,
                    "path": str(samples[index].path.relative_to(root)),
                    "latency_ms": (time.perf_counter() - start) * 1000,
                }
            )
        times = np.array([r["latency_ms"] for r in records])
        report["models"][metadata["model"]] = {
            f"p{p}": float(np.percentile(times, p, method="linear")) for p in (50, 90, 95, 98, 99)
        }
        with (reports / f"{metadata['model']}-latency.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["operation", "path", "latency_ms"], lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(records)
    write_json(reports / "latency.json", report)
    return report
