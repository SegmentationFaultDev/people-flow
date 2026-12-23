"""Bounded video processing and reproducible counting reports."""

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, perf_counter_ns

import cv2
import numpy as np

from .counting import AreaCounter, LineCounter
from .geometry import validate_region
from .detection import Detector
from .tracking import CentroidTracker, Track


@dataclass(frozen=True)
class VideoConfig:
    line_y: float = 0.72
    dead_band: float = 0.02
    max_frames: int = 900
    max_width: int = 960
    region: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self):
        if not 1 <= self.max_frames <= 3600 or not 128 <= self.max_width <= 1280:
            raise ValueError("Use 1–3600 frames and a processing width of 128–1280 pixels")
        if self.region is None:
            LineCounter(self.line_y, self.dead_band)
        else:
            if not 0 <= self.dead_band < 0.5:
                raise ValueError("Invalid area dead band")
            object.__setattr__(self, "region", validate_region(self.region))


def annotate(
    frame: np.ndarray, tracks: list[Track], counter: LineCounter | AreaCounter
) -> np.ndarray:
    result = frame.copy()
    height, width = frame.shape[:2]
    if isinstance(counter, AreaCounter):
        polygon = np.rint(np.array(counter.region) * (width, height)).astype(np.int32)
        overlay = result.copy()
        cv2.fillPoly(overlay, [polygon], (70, 180, 90))
        result = cv2.addWeighted(overlay, 0.15, result, 0.85, 0)
        cv2.polylines(result, [polygon], True, (70, 210, 100), 2)
    else:
        y = round(counter.line_y * height)
        cv2.line(result, (0, y), (width - 1, y), (30, 210, 250), 2)
    for track in tracks:
        x1, y1, x2, y2 = (round(value) for value in track.box)
        color = ((track.track_id * 67) % 180 + 75, 200, (track.track_id * 29) % 180 + 75)
        if isinstance(counter, AreaCounter):
            color = (70, 210, 100) if track.track_id in counter.inside_ids else (150, 150, 150)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        cv2.circle(result, tuple(round(value) for value in track.anchor), 3, color, -1)
        cv2.putText(
            result,
            f"ID {track.track_id}",
            (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    if isinstance(counter, AreaCounter):
        label = f"ENTER {counter.counts['entered']}    EXIT {counter.counts['exited']}    INSIDE {len(counter.inside_ids)}"
    else:
        label = (
            f"DOWN {counter.counts['down']}    UP {counter.counts['up']}    VISIBLE {len(tracks)}"
        )
    cv2.rectangle(result, (0, 0), (width, 35), (24, 28, 35), -1)
    cv2.putText(
        result, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA
    )
    return result


def process_video(source: Path, output: Path, detector: Detector, config: VideoConfig) -> dict:
    counter = (
        AreaCounter(config.region, config.dead_band)
        if config.region is not None
        else LineCounter(config.line_y, config.dead_band)
    )
    output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    writer = None
    latencies = []
    frame_index = 0
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not capture.isOpened() or not math.isfinite(fps) or not 0 < fps <= 240:
            raise ValueError("Cannot decode the video or read a supported frame rate")
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError("The video contains no decodable frames")
        if frame.shape[0] * frame.shape[1] > 16_000_000:
            raise ValueError("The maximum input frame size is 16 megapixels")
        scale = min(1.0, config.max_width / frame.shape[1])
        width = max(2, round(frame.shape[1] * scale) // 2 * 2)
        height = max(2, round(frame.shape[0] * scale) // 2 * 2)
        tracker = CentroidTracker(max_distance=math.hypot(width, height) * 0.12)
        writer = cv2.VideoWriter(
            str(output / "annotated.webm"), cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError("The installed OpenCV build cannot encode VP8/WebM")
        started = perf_counter()
        while success and frame_index < config.max_frames:
            frame = cv2.resize(frame, (width, height))
            measured = perf_counter_ns()
            tracks = tracker.update(detector.detect(frame))
            counter.update(tracks, tracker.active_ids, frame_index, height, fps, width=width)
            writer.write(annotate(frame, tracks, counter))
            latencies.append(perf_counter_ns() - measured)
            frame_index += 1
            success, frame = capture.read()
        writer.release()
        writer = None
        elapsed = perf_counter() - started
        warmup = min(20, len(latencies))
        observations = latencies[warmup:]
        percentiles = (
            {
                f"p{percentile}": float(np.percentile(observations, percentile) / 1e6)
                for percentile in (50, 90, 95, 98, 99)
            }
            if observations
            else {}
        )
        report = {
            **counter.report(),
            "detector": detector.name,
            "frames_processed": frame_index,
            "source_fps": fps,
            "duration_seconds": frame_index / fps,
            "width": width,
            "height": height,
            "mode": "area" if config.region is not None else "line",
            "region": [list(point) for point in config.region]
            if config.region is not None
            else None,
            "line_y": config.line_y if config.region is None else None,
            "dead_band": config.dead_band,
            "anchor": "bounding_box_bottom_center",
            "confirmed_track_ids": tracker.confirmed_tracks,
            "truncated": bool(success),
            "processing_seconds": elapsed,
            "processing_fps": frame_index / elapsed,
            "latency": {
                "percentiles_ms": percentiles,
                "warmup_frames": warmup,
                "observations": len(observations),
                "method": "numpy.percentile, linear interpolation, individual frame operations",
                "scope": "detection, tracking, counting, drawing and writer.write; excludes decoding and final encoder flush",
                "tail_limit": len(observations) < 1000,
            },
        }
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        with (output / "events.csv").open("w", newline="") as stream:
            csv_writer = csv.DictWriter(
                stream, fieldnames=("frame", "time_seconds", "track_id", "direction")
            )
            csv_writer.writeheader()
            csv_writer.writerows(report["events"])
        with (output / "latency.csv").open("w", newline="") as stream:
            csv_writer = csv.writer(stream)
            csv_writer.writerow(("frame", "duration_ns", "warmup"))
            csv_writer.writerows(
                (index, duration, index < warmup) for index, duration in enumerate(latencies)
            )
        return report
    finally:
        capture.release()
        if writer is not None:
            writer.release()
