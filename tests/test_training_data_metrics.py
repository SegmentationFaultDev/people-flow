import numpy as np
import pytest

from people_flow.evaluation import box_metrics
from people_flow.tracking import Detection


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
