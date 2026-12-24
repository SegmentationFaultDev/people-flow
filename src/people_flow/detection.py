"""CPU ONNX pedestrian detection with original and CrowdHuman YOLOX."""

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .tracking import Detection

DETECTOR_NAMES = ("yolox", "yolox-crowdhuman")


class Detector(Protocol):
    name: str

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class YOLOXDetector:
    name = "yolox"
    size = 640

    def __init__(self, weights: Path, threshold: float = 0.35):
        if not weights.is_file():
            raise FileNotFoundError("YOLOX weights are missing; run people-flow setup first")
        self.threshold = threshold
        self.net = cv2.dnn.readNetFromONNX(str(weights))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        grids, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.mgrid[: self.size // stride, : self.size // stride]
            grid = np.stack((x, y), axis=-1).reshape(-1, 2)
            grids.append(grid)
            strides.append(np.full((len(grid), 1), stride, dtype=np.float32))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides)

    @classmethod
    def prepare_frame(cls, frame: np.ndarray) -> tuple[np.ndarray, int, int, float]:
        height, width = frame.shape[:2]
        scale = min(cls.size / width, cls.size / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        padded = np.full((cls.size, cls.size, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = cv2.dnn.blobFromImage(padded, swapRB=True)
        return blob, width, height, scale

    def detect(self, frame: np.ndarray) -> list[Detection]:
        blob, width, height, scale = self.prepare_frame(frame)
        self.net.setInput(blob)
        raw = self.net.forward()[0]
        return self.decode(raw, width, height, scale)

    def decode(self, raw: np.ndarray, width: int, height: int, scale: float) -> list[Detection]:
        if raw.shape != (len(self.grids), 85):
            raise ValueError("Unexpected YOLOX output; use the documented People Flow weights")
        scores = raw[:, 4] * raw[:, 5]
        selected = np.flatnonzero((scores >= self.threshold) & (np.argmax(raw[:, 5:], axis=1) == 0))
        if not len(selected):
            return []
        predictions = raw[selected]
        centers = (predictions[:, :2] + self.grids[selected]) * self.strides[selected]
        sizes = np.exp(np.clip(predictions[:, 2:4], -20, 20)) * self.strides[selected]
        xywh = np.column_stack((centers - sizes / 2, sizes)) / scale
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores[selected].tolist(), self.threshold, 0.45)
        result = []
        for index in np.asarray(keep).reshape(-1).astype(int)[:100]:
            x, y, box_width, box_height = xywh[index]
            box = (
                max(0.0, float(x)),
                max(0.0, float(y)),
                min(float(width), float(x + box_width)),
                min(float(height), float(y + box_height)),
            )
            if box[2] > box[0] and box[3] > box[1]:
                result.append(Detection(box, float(scores[selected[index]])))
        return result


def make_detector(name: str, weights: Path, threshold: float = 0.35) -> Detector:
    if name in DETECTOR_NAMES:
        detector = YOLOXDetector(weights, threshold)
        detector.name = name
        return detector
    raise ValueError("Unknown detector")
