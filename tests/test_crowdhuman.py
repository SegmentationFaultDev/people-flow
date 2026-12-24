from pathlib import Path

import numpy as np
import pytest

from people_flow.crowdhuman import (
    CrowdSample,
    clip_boxes,
    crowd_metrics,
    evaluation_splits,
    operating_point,
    parse_annotation,
)
from people_flow.tracking import Detection


def test_full_body_annotations_and_ignored_regions(tmp_path):
    sample = parse_annotation(
        {
            "ID": "123,example",
            "gtboxes": [
                {"tag": "person", "fbox": [-1, 2, 5, 6]},
                {"tag": "person", "fbox": [10, 20, 3, 4], "extra": {"ignore": 1}},
                {"tag": "mask", "fbox": [30, 40, 2, 2]},
            ],
        },
        tmp_path,
    )
    assert sample.image == tmp_path / "Images" / "123,example.jpg"
    np.testing.assert_array_equal(sample.boxes, [[-1, 2, 4, 8]])
    np.testing.assert_array_equal(sample.ignored, [[10, 20, 13, 24], [30, 40, 32, 42]])
    with pytest.raises(ValueError, match="identifier"):
        parse_annotation({"ID": "../other", "gtboxes": []}, tmp_path)


def test_clipping_preserves_source_and_drops_boxes_outside_image():
    boxes = np.array([[-2, 1, 4, 8], [12, 0, 15, 5]], dtype=np.float32)
    original = boxes.copy()
    np.testing.assert_array_equal(clip_boxes(boxes, 10, 6), [[0, 1, 4, 6]])
    np.testing.assert_array_equal(boxes, original)


def test_evaluation_splits_are_disjoint_and_independent_of_input_order():
    samples = [
        CrowdSample(str(i), Path(str(i)), np.empty((0, 4)), np.empty((0, 4))) for i in range(900)
    ]
    validation, test = evaluation_splits(samples)
    validation_reversed, test_reversed = evaluation_splits(samples[::-1])
    assert [sample.name for sample in validation] == [sample.name for sample in validation_reversed]
    assert [sample.name for sample in test] == [sample.name for sample in test_reversed]
    assert len(validation) == 300 and len(test) == 500
    assert not {sample.name for sample in validation} & {sample.name for sample in test}


def example():
    predictions = [
        [
            Detection((0, 0, 10, 10), 0.95),
            Detection((20, 0, 30, 10), 0.9),
            Detection((40, 0, 50, 10), 0.8),
        ]
    ]
    targets = [np.array([[0, 0, 10, 10]], dtype=np.float32)]
    ignored = [np.array([[20, 0, 30, 10]], dtype=np.float32)]
    return predictions, targets, ignored


def test_operating_point_ignores_uncertain_detections_but_keeps_real_false_positives():
    result = operating_point(*example(), 0.35)
    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 0
    assert result["count_mae"] == 1
    assert result["precision"] == 0.5


def test_coco_evaluation_respects_ignore_and_handles_empty_predictions():
    pytest.importorskip("pycocotools")
    predictions, targets, ignored = example()
    result = crowd_metrics(predictions, targets, ignored)
    assert result["ap50_95"] == pytest.approx(1.0)
    assert crowd_metrics([[]], targets, ignored)["ap50_95"] == 0
