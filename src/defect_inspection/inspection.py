"""Shared inference output for the CLI and web demo."""

import time

import cv2
import numpy as np

from .data import IMAGE_SIZE, resize
from .models import image_score


def inspect(image: np.ndarray, model, metadata: dict) -> dict:
    start = time.perf_counter()
    heatmap = model.predict(image)
    score = image_score(heatmap)
    elapsed = (time.perf_counter() - start) * 1000
    defective = score > metadata["image_threshold"]
    mask = (heatmap > metadata["pixel_threshold"]).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if not defective:
        mask[:] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area < 12:
            mask[labels == label] = 0
        else:
            boxes.append([x, y, width, height])
    intensity = np.clip(heatmap / max(metadata["pixel_threshold"] * 2, 1e-6), 0, 1)
    colors = cv2.applyColorMap((intensity * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(resize(image), 0.6, colors, 0.4, 0)
    for x, y, width, height in boxes:
        cv2.rectangle(overlay, (x, y), (x + width, y + height), (40, 40, 255), 2)
    return {
        "defective": bool(defective),
        "score": score,
        "threshold": metadata["image_threshold"],
        "latency_ms": elapsed,
        "boxes": boxes,
        "coordinate_size": [IMAGE_SIZE, IMAGE_SIZE],
        "overlay": overlay,
        "mask": mask,
    }
