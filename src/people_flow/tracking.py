"""Motion-gated centroid association for anonymous, per-video track identifiers."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float

    @property
    def center(self) -> np.ndarray:
        x1, y1, x2, y2 = self.box
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float64)


@dataclass(frozen=True)
class Track:
    track_id: int
    box: tuple[float, float, float, float]
    score: float

    @property
    def anchor(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.box
        return (x1 + x2) / 2, y2


@dataclass
class _State:
    detection: Detection
    last_seen: int
    hits: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))


class CentroidTracker:
    def __init__(self, max_distance: float, max_age: int = 15, min_hits: int = 2):
        if max_distance <= 0 or max_age < 0 or min_hits < 1:
            raise ValueError("Invalid tracker configuration")
        self.max_distance = max_distance
        self.max_age = max_age
        self.min_hits = min_hits
        self._states: dict[int, _State] = {}
        self._next_id = 1
        self._frame = -1
        self.confirmed_tracks = 0

    @property
    def active_ids(self) -> set[int]:
        return set(self._states)

    def update(self, detections: list[Detection]) -> list[Track]:
        self._frame += 1
        self._states = {
            key: state
            for key, state in self._states.items()
            if self._frame - state.last_seen <= self.max_age + 1
        }
        matched_detections = self._associate(detections)

        observed: list[Track] = []
        for index, detection in enumerate(detections):
            key = matched_detections.get(index)
            if key is None:
                key = self._next_id
                self._next_id += 1
                state = _State(detection, self._frame)
                self._states[key] = state
            else:
                state = self._states[key]
                elapsed = self._frame - state.last_seen
                measured_velocity = (detection.center - state.detection.center) / elapsed
                state.velocity = 0.5 * state.velocity + 0.5 * measured_velocity
                state.detection = detection
                state.last_seen = self._frame
                state.hits += 1
            if state.hits == self.min_hits:
                self.confirmed_tracks += 1
            if state.hits >= self.min_hits:
                observed.append(Track(key, detection.box, detection.score))
        return observed

    def _associate(self, detections: list[Detection]) -> dict[int, int]:
        ids = list(self._states)
        if not ids or not detections:
            return {}
        predicted = np.array(
            [
                np.array(state.detection.box)
                + np.tile(state.velocity * (self._frame - state.last_seen), 2)
                for state in self._states.values()
            ]
        )
        boxes = np.array([detection.box for detection in detections])
        sizes = np.maximum(predicted[:, 2:] - predicted[:, :2], 1)
        new_sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
        centers = (predicted[:, :2] + predicted[:, 2:]) / 2
        new_centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        distances = np.linalg.norm(centers[:, None] - new_centers[None, :], axis=2)
        gates = np.minimum(
            self.max_distance, 0.75 * np.minimum(sizes[:, None, 1], new_sizes[None, :, 1])
        )
        ratios = sizes[:, None, :] / new_sizes[None, :, :]
        similar_size = np.maximum(ratios, 1 / ratios).max(axis=2) <= 2.5
        valid = (distances <= gates) & similar_size
        intersection_sizes = np.maximum(
            0,
            np.minimum(predicted[:, None, 2:], boxes[None, :, 2:])
            - np.maximum(predicted[:, None, :2], boxes[None, :, :2]),
        )
        intersection = intersection_sizes.prod(axis=2)
        union = sizes.prod(axis=1)[:, None] + new_sizes.prod(axis=1)[None, :] - intersection
        overlap = intersection / np.maximum(union, 1)
        costs = np.where(valid, distances / gates + 1 - overlap, 1e9)
        rows, columns = linear_sum_assignment(costs)
        return {
            int(column): ids[int(row)]
            for row, column in zip(rows, columns, strict=True)
            if valid[row, column]
        }
