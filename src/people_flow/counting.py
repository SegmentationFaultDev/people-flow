"""Count observed transitions across line and polygon boundaries."""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .geometry import validate_region

from .tracking import Track


@dataclass(frozen=True)
class Crossing:
    frame: int
    time_seconds: float
    track_id: int
    direction: str


@dataclass
class _Position:
    stable_side: int = 0
    candidate_side: int = 0
    consecutive: int = 0
    last_frame: int = -2


class LineCounter:
    def __init__(self, line_y: float = 0.5, dead_band: float = 0.02, stable_frames: int = 2):
        if not 0 < line_y < 1 or not 0 <= dead_band < min(line_y, 1 - line_y):
            raise ValueError("The counting line and its dead band must lie inside the image")
        if stable_frames < 1:
            raise ValueError("stable_frames must be positive")
        self.line_y = line_y
        self.dead_band = dead_band
        self.stable_frames = stable_frames
        self.events: list[Crossing] = []
        self.counts = {"up": 0, "down": 0}
        self._positions: dict[int, _Position] = {}

    def update(
        self,
        tracks: list[Track],
        active_ids: set[int],
        frame: int,
        height: int,
        fps: float,
        *,
        width: int | None = None,
    ) -> None:
        self._positions = {
            key: value for key, value in self._positions.items() if key in active_ids
        }
        for track in tracks:
            position = self._positions.setdefault(track.track_id, _Position())
            if position.last_frame != frame - 1:
                position.candidate_side = 0
                position.consecutive = 0
            position.last_frame = frame
            relative_y = track.anchor[1] / height
            if abs(relative_y - self.line_y) <= self.dead_band:
                position.candidate_side = 0
                position.consecutive = 0
                continue
            side = 1 if relative_y > self.line_y else -1
            if side != position.candidate_side:
                position.candidate_side = side
                position.consecutive = 0
            position.consecutive += 1
            if position.consecutive < self.stable_frames or side == position.stable_side:
                continue
            if position.stable_side:
                direction = "down" if side == 1 else "up"
                self.counts[direction] += 1
                self.events.append(Crossing(frame, frame / fps, track.track_id, direction))
            position.stable_side = side

    def report(self) -> dict:
        return {"counts": dict(self.counts), "events": [asdict(event) for event in self.events]}


class AreaCounter:
    """Count confirmed transitions and observed occupancy of a polygon."""

    def __init__(self, region, dead_band: float = 0.02, stable_frames: int = 2):
        if not 0 <= dead_band < 0.5 or stable_frames < 1:
            raise ValueError("Invalid area counter configuration")
        self.region = validate_region(region)
        self.dead_band = dead_band
        self.stable_frames = stable_frames
        self.events: list[Crossing] = []
        self.counts = {"entered": 0, "exited": 0}
        self.inside_ids: set[int] = set()
        self.maximum_inside = 0
        self._positions: dict[int, _Position] = {}

    def update(self, tracks, active_ids, frame, height, fps, *, width):
        contour = np.array(self.region, dtype=np.float32) * np.array(
            (width, height), dtype=np.float32
        )
        band = self.dead_band * min(width, height)
        self._positions = {key: p for key, p in self._positions.items() if key in active_ids}
        self.inside_ids = set()
        for track in tracks:
            position = self._positions.setdefault(track.track_id, _Position())
            if position.last_frame != frame - 1:
                position.candidate_side = 0
                position.consecutive = 0
            position.last_frame = frame
            distance = cv2.pointPolygonTest(contour, track.anchor, True)
            if abs(distance) <= band:
                position.candidate_side = 0
                position.consecutive = 0
            else:
                side = 1 if distance > 0 else -1
                if side != position.candidate_side:
                    position.candidate_side = side
                    position.consecutive = 0
                position.consecutive += 1
                if position.consecutive >= self.stable_frames and side != position.stable_side:
                    if position.stable_side:
                        direction = "enter" if side == 1 else "exit"
                        self.counts["entered" if side == 1 else "exited"] += 1
                        self.events.append(Crossing(frame, frame / fps, track.track_id, direction))
                    position.stable_side = side
            if position.stable_side == 1:
                self.inside_ids.add(track.track_id)
        self.maximum_inside = max(self.maximum_inside, len(self.inside_ids))

    def report(self) -> dict:
        return {
            "counts": dict(self.counts),
            "events": [asdict(event) for event in self.events],
            "occupancy": {"current": len(self.inside_ids), "maximum": self.maximum_inside},
        }
