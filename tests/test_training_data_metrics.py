import json

import cv2
import numpy as np
import pytest

from people_flow.assets import sha256
from people_flow.evaluation import box_metrics
from people_flow.tracking import Detection
from people_flow.training_data import (
    DATASET_SHA256,
    load_splits,
    prepare_dataset,
    read_sample,
)


def test_box_metrics_match_once_and_penalize_high_scoring_false_positive():
    targets = [np.array([[0, 0, 10, 10]], dtype=float)]
    predictions = [
        [
            Detection((20, 20, 30, 30), 0.99),
            Detection((0, 0, 10, 10), 0.9),
            Detection((0, 0, 10, 10), 0.8),
        ]
    ]
    metrics = box_metrics(predictions, targets)
    assert metrics["ap50"] == pytest.approx(0.5)
    assert metrics["ap50_95"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(1 / 3)
    assert metrics["recall"] == 1
    assert metrics["count_mae"] == 2
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 2


def test_metrics_include_missed_images_and_confidence_operating_point():
    targets = [np.array([[0, 0, 10, 10]], dtype=float), np.array([[0, 0, 10, 10]], dtype=float)]
    metrics = box_metrics([[Detection((0, 0, 10, 10), 0.2)], []], targets)
    assert metrics["ap50"] == pytest.approx(51 / 101)
    assert metrics["precision"] == metrics["recall"] == 0
    assert metrics["count_mae"] == 1
    assert metrics["count_bias"] == -1
    assert box_metrics([[], []], targets)["ap50_95"] == 0
    with pytest.raises(ValueError):
        box_metrics([], targets)


def test_iou_thresholds_and_empty_negative_image():
    targets = [np.array([[0, 0, 10, 10]], dtype=float), np.empty((0, 4))]
    result = box_metrics([[Detection((0, 0, 10, 5), 0.9)], []], targets)
    assert result["ap50"] == 1
    assert result["ap50_95"] == pytest.approx(0.1)
    assert result["count_mae"] == 0


def dataset_fixture(directory):
    checksums = {}
    penn = [f"PennPed{index:05}" for index in range(1, 97)]
    fudan = [f"FudanPed{index:05}" for index in range(1, 75)]
    for name in penn + fudan:
        image = directory / "PNGImages" / f"{name}.png"
        mask = directory / "PedMasks" / f"{name}_mask.png"
        image.parent.mkdir(exist_ok=True)
        mask.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(image), np.zeros((20, 30, 3), dtype=np.uint8))
        labels = np.zeros((20, 30), dtype=np.uint8)
        labels[2:10, 3:8] = 1
        labels[5:20, 15:30] = 2
        cv2.imwrite(str(mask), labels)
        for path in [image, mask]:
            checksums[str(path.relative_to(directory))] = sha256(path)
    manifest = {
        "archive_sha256": DATASET_SHA256,
        "splits": {"train": penn[:72], "val": penn[72:], "test": fudan},
        "checksums": checksums,
    }
    path = directory / "split.json"
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_mask_boxes_and_dataset_integrity(tmp_path):
    dataset_fixture(tmp_path)
    splits = load_splits(tmp_path)
    assert len(splits["test"]) == 74
    assert splits["test"][0].name == "FudanPed00001"
    sample = splits["train"][0]
    image, boxes = read_sample(sample)
    assert image.shape == (20, 30, 3)
    np.testing.assert_array_equal(boxes, [[3, 2, 8, 10], [15, 5, 30, 20]])
    sample.image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_splits(tmp_path)


def test_rejects_split_overlap_and_changed_archive(tmp_path):
    path, manifest = dataset_fixture(tmp_path)
    manifest["splits"]["test"] = manifest["splits"]["train"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="overlap"):
        load_splits(tmp_path)
    other = tmp_path / "archive.zip"
    other.write_bytes(b"not the pinned dataset")
    with pytest.raises(ValueError, match="checksum"):
        prepare_dataset(tmp_path / "new", other)


def test_rejects_site_leakage_even_without_shared_images(tmp_path):
    path, manifest = dataset_fixture(tmp_path)
    manifest["splits"]["train"][0], manifest["splits"]["test"][0] = (
        manifest["splits"]["test"][0],
        manifest["splits"]["train"][0],
    )
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="site-held-out"):
        load_splits(tmp_path)
