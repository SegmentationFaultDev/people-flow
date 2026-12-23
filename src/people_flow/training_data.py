"""Pinned pedestrian images and an explicit, site-held-out split."""

import hashlib
import json
import random
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .assets import sha256

DATASET_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
DATASET_SHA256 = "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2"
SPLIT_SEED = 42


@dataclass(frozen=True)
class Sample:
    name: str
    image: Path
    mask: Path


def prepare_dataset(destination: Path, local_archive: Path | None = None) -> Path:
    manifest_path = destination / "split.json"
    if manifest_path.exists():
        load_splits(destination)
        return manifest_path
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Use an empty dataset directory")
    destination.mkdir(parents=True, exist_ok=True)
    with local_archive.open("rb") if local_archive else tempfile.TemporaryFile() as archive_file:
        if local_archive:
            if sha256(local_archive) != DATASET_SHA256:
                raise ValueError("Penn-Fudan archive checksum mismatch")
        else:
            request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "people-flow/0.3"})
            hasher = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(request, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 100 * 1024 * 1024:
                        raise ValueError("Dataset download exceeds 100 MiB")
                    hasher.update(chunk)
                    archive_file.write(chunk)
            if hasher.hexdigest() != DATASET_SHA256:
                raise ValueError("Penn-Fudan archive checksum mismatch")
        archive_file.seek(0)
        with zipfile.ZipFile(archive_file) as archive:
            members = [
                item
                for item in archive.infolist()
                if len(Path(item.filename).parts) == 3
                and Path(item.filename).parts[0] == "PennFudanPed"
                and Path(item.filename).parts[1] in {"PNGImages", "PedMasks"}
                and Path(item.filename).suffix == ".png"
            ]
            if len(members) != 340 or sum(item.file_size for item in members) > 128 * 1024 * 1024:
                raise ValueError("Unexpected Penn-Fudan archive contents")
            for item in members:
                target = destination.joinpath(*Path(item.filename).parts[1:])
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(archive.read(item))
    names = sorted(path.stem for path in (destination / "PNGImages").glob("*.png"))
    penn = [name for name in names if name.startswith("PennPed")]
    fudan = [name for name in names if name.startswith("FudanPed")]
    if len(penn) != 96 or len(fudan) != 74:
        raise ValueError("Unexpected Penn-Fudan image counts")
    random.Random(SPLIT_SEED).shuffle(penn)
    splits = {"train": sorted(penn[:72]), "val": sorted(penn[72:]), "test": fudan}
    checksums = {}
    for name in names:
        for path in (
            destination / "PNGImages" / f"{name}.png",
            destination / "PedMasks" / f"{name}_mask.png",
        ):
            checksums[str(path.relative_to(destination))] = sha256(path)
    manifest = {
        "dataset": "Penn-Fudan",
        "source": DATASET_URL,
        "archive_sha256": DATASET_SHA256,
        "seed": SPLIT_SEED,
        "splits": splits,
        "checksums": checksums,
        "policy": "Penn: 72 train / 24 validation; all 74 Fudan images held out for test. No test-based selection.",
        "limitations": "Small image dataset of upright pedestrians; camera and person independence within Penn are not established. No video crossing annotations.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    load_splits(destination)
    return manifest_path


def load_splits(directory: Path) -> dict[str, list[Sample]]:
    manifest = json.loads((directory / "split.json").read_text())
    if manifest["archive_sha256"] != DATASET_SHA256:
        raise ValueError("Unknown dataset revision")
    splits = manifest["splits"]
    if set(splits) != {"train", "val", "test"} or any(not values for values in splits.values()):
        raise ValueError("Expected non-empty train, val and test splits")
    names = [name for values in splits.values() for name in values]
    if len(names) != len(set(names)):
        raise ValueError("Dataset splits overlap")
    expected_sizes = {"train": 72, "val": 24, "test": 74}
    for split, values in splits.items():
        prefix = "FudanPed" if split == "test" else "PennPed"
        if len(values) != expected_sizes[split] or any(
            not name.startswith(prefix) for name in values
        ):
            raise ValueError("Expected the documented Penn/Fudan site-held-out split")
    result = {}
    for split, values in splits.items():
        result[split] = []
        for name in values:
            if not name.isalnum() or not name.startswith(("PennPed", "FudanPed")):
                raise ValueError("Invalid image identifier")
            image = directory / "PNGImages" / f"{name}.png"
            mask = directory / "PedMasks" / f"{name}_mask.png"
            for path in (image, mask):
                if sha256(path) != manifest["checksums"][str(path.relative_to(directory))]:
                    raise ValueError(f"Dataset file changed: {path.name}")
            result[split].append(Sample(name, image, mask))
    return result


def read_sample(sample: Sample) -> tuple[np.ndarray, np.ndarray]:
    image = cv2.imread(str(sample.image))
    mask = cv2.imread(str(sample.mask), cv2.IMREAD_UNCHANGED)
    if image is None or mask is None or mask.ndim != 2 or mask.shape != image.shape[:2]:
        raise ValueError(f"Invalid image or mask: {sample.name}")
    boxes = []
    for identity in np.unique(mask):
        if identity == 0:
            continue
        y, x = np.where(mask == identity)
        boxes.append((x.min(), y.min(), x.max() + 1, y.max() + 1))
    return image, np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
