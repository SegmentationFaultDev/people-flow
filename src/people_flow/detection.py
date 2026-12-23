"""OpenCV HOG baseline and the pinned OpenCV Zoo YOLOX-s ONNX detector."""

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .tracking import Detection


class Detector(Protocol):
    name: str

    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class HOGDetector:
    name = "hog"

    def __init__(self, threshold: float = 0.35):
        self.threshold = threshold
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame.shape[0] < 128 or frame.shape[1] < 64:
            return []
        boxes, weights = self.hog.detectMultiScale(
            frame, winStride=(8, 8), padding=(8, 8), scale=1.05
        )
        scores = [float(1 / (1 + np.exp(-float(weight)))) for weight in weights]
        keep = cv2.dnn.NMSBoxes(list(boxes), scores, self.threshold, 0.45)
        return [
            Detection(
                (
                    float(boxes[i][0]),
                    float(boxes[i][1]),
                    float(boxes[i][0] + boxes[i][2]),
                    float(boxes[i][1] + boxes[i][3]),
                ),
                scores[i],
            )
            for i in np.asarray(keep).reshape(-1).astype(int)[:100]
        ]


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

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        scale = min(self.size / width, self.size / height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        padded = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        padded[: resized.shape[0], : resized.shape[1]] = resized
        blob = cv2.dnn.blobFromImage(padded, swapRB=True)
        self.net.setInput(blob)
        raw = self.net.forward()[0]
        return self.decode(raw, width, height, scale)

    def decode(self, raw: np.ndarray, width: int, height: int, scale: float) -> list[Detection]:
        if raw.shape != (len(self.grids), 85):
            raise ValueError("Unexpected YOLOX output; use the documented OpenCV Zoo weights")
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
    if name == "yolox":
        return YOLOXDetector(weights, threshold)
    if name == "hog":
        return HOGDetector(threshold)
    raise ValueError("Unknown detector")
