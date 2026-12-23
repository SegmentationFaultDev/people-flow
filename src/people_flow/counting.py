"""Count observed crossings of a horizontal image line with a dead band."""

from dataclasses import asdict, dataclass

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
        self, tracks: list[Track], active_ids: set[int], frame: int, height: int, fps: float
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
