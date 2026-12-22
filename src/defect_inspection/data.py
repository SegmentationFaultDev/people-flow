"""MVTec-style directory reader and a deterministic, explicitly synthetic demo."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np

IMAGE_SIZE = 224


@dataclass(frozen=True)
class Sample:
    path: Path
    defect: str
    mask: Path | None


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def resize(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGR image with three channels")
    if not image.size:
        raise ValueError("Image is empty")
    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def split_normal(root: Path, seed: int) -> tuple[list[Path], list[Path]]:
    paths = sorted((root / "train" / "good").glob("*.png"))
    if len(paths) < 10:
        raise ValueError("Need at least 10 normal PNG images in train/good")
    order = np.random.default_rng(seed).permutation(len(paths))
    count = max(5, int(np.ceil(len(paths) * 0.2)))
    calibration = [paths[i] for i in order[:count]]
    training = [paths[i] for i in order[count:]]
    return training, calibration


def test_samples(root: Path) -> list[Sample]:
    samples = []
    for path in sorted((root / "test").glob("*/*.png")):
        defect = path.parent.name
        mask = None
        if defect != "good":
            mask = root / "ground_truth" / defect / f"{path.stem}_mask.png"
            if not mask.is_file():
                raise ValueError(f"Missing ground-truth mask: {mask}")
        samples.append(Sample(path, defect, mask))
    if not samples or not any(s.defect == "good" for s in samples):
        raise ValueError("Test set must contain good and defective images")
    if not any(s.defect != "good" for s in samples):
        raise ValueError("Test set must contain defects")
    return samples


def manifest(root: Path, training: list[Path], calibration: list[Path]) -> dict:
    groups = {"train": training, "calibration": calibration}
    groups["test"] = [s.path for s in test_samples(root)]
    result = {}
    seen = {}
    for group, paths in groups.items():
        entries = []
        for path in paths:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen and seen[digest] != group:
                raise ValueError(f"Image content overlaps {seen[digest]} and {group}: {path}")
            seen[digest] = group
            entries.append({"path": str(path.relative_to(root)), "sha256": digest})
        result[group] = entries
    result["masks"] = [
        {
            "path": str(s.mask.relative_to(root)),
            "sha256": hashlib.sha256(s.mask.read_bytes()).hexdigest(),
        }
        for s in test_samples(root)
        if s.mask is not None
    ]
    return result


def synthetic_image(seed: int, defect: str = "good") -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    size = IMAGE_SIZE
    image = np.full((size, size, 3), 36 + rng.integers(-3, 4), dtype=np.uint8)
    center = (size // 2 + int(rng.integers(-2, 3)), size // 2 + int(rng.integers(-2, 3)))
    color = int(rng.integers(158, 168))
    cv2.circle(image, center, 75, (color, color, color), -1, cv2.LINE_AA)
    cv2.circle(image, center, 31, (38, 38, 38), -1, cv2.LINE_AA)
    cv2.circle(image, center, 69, (145, 145, 145), 2, cv2.LINE_AA)
    cv2.rectangle(image, (104, 45), (116, 51), (105, 105, 105), -1)
    mask = np.zeros((size, size), np.uint8)
    angle = float(rng.uniform(0, 2 * np.pi))
    position = (int(center[0] + 52 * np.cos(angle)), int(center[1] + 52 * np.sin(angle)))
    if defect == "scratch":
        end = (position[0] + int(rng.integers(12, 24)), position[1] + 8)
        cv2.line(mask, position, end, 255, 4)
        image[mask > 0] = 224
    elif defect == "contamination":
        cv2.circle(mask, position, int(rng.integers(7, 12)), 255, -1)
        image[mask > 0] = (35, 55, 85)
    elif defect == "chip":
        point = (int(center[0] + 74 * np.cos(angle)), int(center[1] + 74 * np.sin(angle)))
        cv2.circle(mask, point, 12, 255, -1)
        metal = np.zeros_like(mask)
        cv2.circle(metal, center, 75, 255, -1)
        mask = cv2.bitwise_and(mask, metal)
        image[mask > 0] = 36
    elif defect != "good":
        raise ValueError(f"Unknown synthetic defect: {defect}")
    noise = rng.normal(0, 1.1, image.shape)
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return image, mask


def generate_synthetic(root: Path, seed: int = 42) -> None:
    if root.exists() and any(root.iterdir()):
        raise ValueError("Synthetic dataset destination must be empty")
    groups = [("train", "good", 80), ("test", "good", 30)]
    groups += [("test", name, 25) for name in ("scratch", "contamination", "chip")]
    offset = seed * 10000
    for split, defect, count in groups:
        folder = root / split / defect
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            image, mask = synthetic_image(offset, defect)
            offset += 1
            cv2.imwrite(str(folder / f"{i:03}.png"), image)
            if defect != "good":
                target = root / "ground_truth" / defect
                target.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target / f"{i:03}_mask.png"), mask)
    (root / "dataset.json").write_text(json.dumps({"type": "synthetic", "seed": seed}))
