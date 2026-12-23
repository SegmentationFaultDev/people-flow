"""Single-class box metrics on held-out images, without training dependencies."""

import numpy as np

from .tracking import Detection


def overlap(box: tuple[float, ...], targets: np.ndarray) -> np.ndarray:
    intersection = np.maximum(
        0, np.minimum(box[2:], targets[:, 2:]) - np.maximum(box[:2], targets[:, :2])
    ).prod(axis=1)
    area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    target_area = np.maximum(0, targets[:, 2:] - targets[:, :2]).prod(axis=1)
    return intersection / np.maximum(area + target_area - intersection, 1e-12)


def box_metrics(
    predictions: list[list[Detection]], targets: list[np.ndarray], confidence: float = 0.35
) -> dict:
    if not targets or len(predictions) != len(targets):
        raise ValueError("Prediction and target image counts must match and be non-empty")
    ground_truth = sum(len(boxes) for boxes in targets)
    if not ground_truth:
        raise ValueError("Evaluation requires at least one annotated pedestrian")
    ranked = sorted(
        (
            (prediction.score, image, prediction.box)
            for image, values in enumerate(predictions)
            for prediction in values
        ),
        key=lambda item: -item[0],
    )
    average_precisions = []
    operating_point = None
    for threshold in np.linspace(0.5, 0.95, 10):
        matched = [np.zeros(len(boxes), dtype=bool) for boxes in targets]
        true_positives = []
        for _, image, box in ranked:
            ious = overlap(box, targets[image])
            ious[matched[image]] = -1
            best = int(ious.argmax()) if len(ious) else -1
            valid = best >= 0 and ious[best] >= threshold
            if valid:
                matched[image][best] = True
            true_positives.append(int(valid))
        positives = np.asarray(true_positives, dtype=np.int64)
        cumulative = np.cumsum(positives)
        precision = cumulative / np.arange(1, len(ranked) + 1)
        recall = cumulative / ground_truth
        interpolated = [
            precision[recall >= level].max(initial=0) for level in np.linspace(0, 1, 101)
        ]
        average_precisions.append(float(np.mean(interpolated)))
        if threshold == 0.5:
            accepted = np.array([score >= confidence for score, _, _ in ranked], dtype=bool)
            count = int(accepted.sum())
            hits = int(positives[accepted].sum())
            operating_point = {
                "precision": hits / count if count else 0.0,
                "recall": hits / ground_truth,
                "true_positives": hits,
                "false_positives": count - hits,
                "false_negatives": ground_truth - hits,
            }
    errors = [
        sum(prediction.score >= confidence for prediction in values) - len(boxes)
        for values, boxes in zip(predictions, targets, strict=True)
    ]
    return {
        "images": len(targets),
        "people": ground_truth,
        "ap50": average_precisions[0],
        "ap50_95": float(np.mean(average_precisions)),
        "confidence": confidence,
        "iou_for_precision_recall": 0.5,
        **operating_point,
        "count_mae": float(np.mean(np.abs(errors))),
        "count_bias": float(np.mean(errors)),
        "metric_definition": "Single-class, 101-point interpolated box AP, IoU 0.50:0.05:0.95, max 100 post-NMS boxes per image; no area/crowd evaluation. Not an official COCO score. Count MAE counts detections per image, not video crossings.",
    }
