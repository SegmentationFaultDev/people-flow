"""Pinned CrowdHuman annotations, ignored regions and reproducible evaluation."""

import contextlib
import io
import json
import random
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .assets import sha256
from .evaluation import overlap
from .tracking import Detection

MIRROR_REVISION = "d97203da87e348ea69f7a7633a57c21a956120a6"
FILES = {
    "CrowdHuman_train01.zip": (
        2970597373,
        "7ba340163cff0f2446027af95dc96bcb9c66be18506eabb57822c400a7efd3b8",
    ),
    "CrowdHuman_train02.zip": (
        3092749718,
        "d9ecfb43eaf8381ddd4d1ff4e9a0877b694dbfba7a7a33ed3966ee2c2a628663",
    ),
    "CrowdHuman_train03.zip": (
        2306357030,
        "9cac171914c4f5c7371e3d42d20b50858caa1602811ae573aa35bbfe672dc29f",
    ),
    "CrowdHuman_val.zip": (
        2488658160,
        "c0ab99bb80ac162cd3efdf94a1a6100c4f059a61d69596412c6b44ebc20d1363",
    ),
    "annotation_train.odgt": (
        80017502,
        "6bf241a79f19e30cf52681eab3392368bd5a534164be9272e7a808cb284d9f77",
    ),
    "annotation_val.odgt": (
        23323139,
        "be422c79a190ff7e30fe5cbd74cbf45a2dadda6c5af58c6ec11a038ba2993c04",
    ),
}


@dataclass(frozen=True)
class CrowdSample:
    name: str
    image: Path
    boxes: np.ndarray
    ignored: np.ndarray


def parse_annotation(record: dict, directory: Path) -> CrowdSample:
    name = record["ID"]
    if not isinstance(name, str) or not name or Path(name).name != name or "\\" in name:
        raise ValueError("Invalid CrowdHuman image identifier")
    boxes, ignored = [], []
    for annotation in record["gtboxes"]:
        box = np.asarray(annotation["fbox"], dtype=np.float32)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= 0):
            raise ValueError("Invalid CrowdHuman full-body box")
        box[2:] += box[:2]
        is_ignored = annotation["tag"] != "person" or annotation.get("extra", {}).get("ignore", 0)
        (ignored if is_ignored else boxes).append(box)
    return CrowdSample(
        name,
        directory / "Images" / f"{name}.jpg",
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(ignored, dtype=np.float32).reshape(-1, 4),
    )


def load_annotations(directory: Path, split: str) -> list[CrowdSample]:
    if split not in {"train", "val"}:
        raise ValueError("Expected the official train or val annotations")
    path = directory / f"annotation_{split}.odgt"
    size, checksum = FILES[path.name]
    if path.stat().st_size != size or sha256(path) != checksum:
        raise ValueError("CrowdHuman annotation checksum mismatch")
    with path.open() as stream:
        samples = [parse_annotation(json.loads(line), directory) for line in stream if line.strip()]
    expected = 15000 if split == "train" else 4370
    if len(samples) != expected or len({sample.name for sample in samples}) != expected:
        raise ValueError("Unexpected CrowdHuman annotation count or duplicate identifiers")
    return samples


def prepare_images(directory: Path) -> None:
    marker = directory / "images-verified.json"
    if marker.is_file():
        metadata = json.loads(marker.read_text())
        if metadata.get("mirror_revision") != MIRROR_REVISION:
            raise ValueError("Unexpected prepared CrowdHuman revision")
        samples = load_annotations(directory, "train") + load_annotations(directory, "val")
        if all(sample.image.is_file() for sample in samples):
            return
        raise ValueError("Prepared CrowdHuman images are missing")
    images = directory / "Images"
    images.mkdir(exist_ok=True)
    names = set()
    for name, (size, checksum) in FILES.items():
        if not name.endswith(".zip"):
            continue
        path = directory / name
        if path.stat().st_size != size or sha256(path) != checksum:
            raise ValueError(f"CrowdHuman archive checksum mismatch: {name}")
        with zipfile.ZipFile(path) as archive:
            members = [item for item in archive.infolist() if not item.is_dir()]
            if sum(item.file_size for item in members) > 16 * 1024**3:
                raise ValueError("Unexpected uncompressed CrowdHuman archive size")
            for item in members:
                parts = Path(item.filename).parts
                if len(parts) != 2 or parts[0] != "Images" or Path(parts[1]).suffix != ".jpg":
                    raise ValueError("Unexpected CrowdHuman archive path")
                if parts[1] in names:
                    raise ValueError("Duplicate CrowdHuman image across archives")
                names.add(parts[1])
                with archive.open(item) as source, (images / parts[1]).open("wb") as target:
                    shutil.copyfileobj(source, target)
        print(f"Extracted and verified {name}", flush=True)
    samples = load_annotations(directory, "train") + load_annotations(directory, "val")
    if names != {sample.image.name for sample in samples}:
        raise ValueError("CrowdHuman images and annotations differ")
    marker.write_text(json.dumps({"mirror_revision": MIRROR_REVISION, "images": len(names)}) + "\n")


def evaluation_splits(samples: list[CrowdSample]) -> tuple[list[CrowdSample], list[CrowdSample]]:
    if len(samples) < 800 or len({sample.name for sample in samples}) != len(samples):
        raise ValueError("Expected at least 800 distinct validation images")
    shuffled = sorted(samples, key=lambda sample: sample.name)
    random.Random(42).shuffle(shuffled)
    return shuffled[:300], shuffled[300:800]


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = boxes.copy()
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0, width)
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0, height)
    return clipped[(clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])]


def read_image(sample: CrowdSample) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = cv2.imread(str(sample.image))
    if frame is None:
        raise ValueError(f"Cannot read CrowdHuman image: {sample.name}")
    height, width = frame.shape[:2]
    return frame, clip_boxes(sample.boxes, width, height), clip_boxes(sample.ignored, width, height)


def operating_point(predictions, targets, ignored, confidence: float) -> dict:
    hits = false_positives = ground_truth = 0
    errors = []
    for detections, boxes, excluded in zip(predictions, targets, ignored, strict=True):
        matched = np.zeros(len(boxes), dtype=bool)
        accepted = 0
        ground_truth += len(boxes)
        for detection in sorted(detections, key=lambda value: -value.score):
            if detection.score < confidence:
                continue
            ious = overlap(detection.box, boxes)
            ious[matched] = -1
            best = int(ious.argmax()) if len(ious) else -1
            if best >= 0 and ious[best] >= 0.5:
                matched[best] = True
                hits += 1
                accepted += 1
                continue
            box = np.asarray(detection.box)
            intersection = np.maximum(
                0, np.minimum(box[2:], excluded[:, 2:]) - np.maximum(box[:2], excluded[:, :2])
            ).prod(axis=1)
            area = np.maximum(0, box[2:] - box[:2]).prod()
            if len(excluded) and np.any(intersection / max(area, 1e-12) >= 0.5):
                continue
            false_positives += 1
            accepted += 1
        errors.append(accepted - len(boxes))
    precision = hits / max(hits + false_positives, 1)
    recall = hits / max(ground_truth, 1)
    return {
        "confidence": confidence,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "true_positives": hits,
        "false_positives": false_positives,
        "false_negatives": ground_truth - hits,
        "count_mae": float(np.mean(np.abs(errors))),
    }


def crowd_metrics(predictions: list[list[Detection]], targets, ignored) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not targets or len(predictions) != len(targets) or len(ignored) != len(targets):
        raise ValueError("Nonempty prediction, target and ignored-region lists must match")
    annotations, results = [], []
    for image_id, (detections, boxes, excluded) in enumerate(
        zip(predictions, targets, ignored, strict=True)
    ):
        for group, is_crowd in [(boxes, 0), (excluded, 1)]:
            for box in group:
                x, y, right, bottom = map(float, box)
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": [x, y, right - x, bottom - y],
                        "area": (right - x) * (bottom - y),
                        "iscrowd": is_crowd,
                    }
                )
        for detection in detections:
            x, y, right, bottom = detection.box
            results.append(
                {
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x, y, right - x, bottom - y],
                    "score": detection.score,
                }
            )
    ground_truth = COCO()
    ground_truth.dataset = {
        "info": {},
        "images": [{"id": index} for index in range(len(targets))],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": annotations,
    }
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth.createIndex()
        detections = ground_truth.loadRes(results) if results else COCO()
        if not results:
            detections.dataset = {**ground_truth.dataset, "annotations": []}
            detections.createIndex()
        evaluator = COCOeval(ground_truth, detections, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, 0, 0, -1]

    def mean(values):
        valid = values[values >= 0]
        return float(valid.mean()) if len(valid) else 0.0

    return {
        "images": len(targets),
        "people": sum(map(len, targets)),
        "ap50_95": mean(precision),
        "ap50": mean(precision[0]),
        "operating_points": [
            operating_point(predictions, targets, ignored, threshold)
            for threshold in (0.1, 0.2, 0.35, 0.5, 0.65)
        ],
        "metric_definition": "COCO bbox AP, clipped full-body boxes; ignored regions use iscrowd/IoA matching; max 100 post-NMS boxes per image as in the app. Not official CrowdHuman AP/MR. Count MAE counts detections, not video crossings.",
    }
