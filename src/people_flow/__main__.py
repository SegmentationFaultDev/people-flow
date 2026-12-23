"""Command-line model setup and video analysis."""

import argparse
import json
from pathlib import Path

import cv2

from .assets import model_path, prepare_model
from .detection import make_detector
from .pipeline import VideoConfig, process_video


def main() -> None:
    parser = argparse.ArgumentParser(prog="people-flow")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Download and verify the Apache-2.0 YOLOX weights")
    setup.add_argument("--weights", type=Path)
    setup.add_argument("--detector", choices=("yolox", "ssdlite"), default="yolox")
    prepare = commands.add_parser(
        "prepare-data", help="Download pinned Penn-Fudan and prepare held-out splits"
    )
    prepare.add_argument("--data", type=Path, default=Path("data/pennfudan"))
    prepare.add_argument(
        "--archive", type=Path, help="Use an already downloaded, checksum-verified archive"
    )
    training = commands.add_parser(
        "train", help="Fine-tune SSDLite heads; requires the training extra"
    )
    training.add_argument("--data", type=Path, default=Path("data/pennfudan"))
    training.add_argument("--output", type=Path, default=Path("artifacts/pedestrian"))
    training.add_argument("--epochs", type=int, default=8)
    training.add_argument("--batch-size", type=int, default=4)
    training.add_argument("--learning-rate", type=float, default=0.001)
    analyze = commands.add_parser("analyze", help="Track people and count line or area transitions")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--output", type=Path, default=Path("outputs/analysis"))
    analyze.add_argument("--detector", choices=("yolox", "hog", "ssdlite"), default="yolox")
    analyze.add_argument("--weights", type=Path)
    analyze.add_argument("--line-y", type=float, default=0.72)
    analyze.add_argument("--region", type=Path, help="JSON file with normalized polygon vertices")
    analyze.add_argument("--confidence", type=float, default=0.35)
    analyze.add_argument("--max-frames", type=int, default=900)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    try:
        if args.command == "setup":
            print(prepare_model(args.weights or model_path(args.detector), args.detector))
            return
        if args.command == "prepare-data":
            from .training_data import prepare_dataset

            print(prepare_dataset(args.data, args.archive))
            return
        if args.command == "train":
            try:
                from .training import train
            except ImportError:
                raise ValueError(
                    "Install training dependencies: uv sync --extra training"
                ) from None
            report = train(args.data, args.output, args.epochs, args.batch_size, args.learning_rate)
            print(json.dumps(report["test"], indent=2))
            return
        if not 0 < args.confidence < 1:
            raise ValueError("Confidence must be between zero and one")
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Use an empty output directory to preserve previous reports")
        detector = make_detector(
            args.detector, args.weights or model_path(args.detector), args.confidence
        )
        region = json.loads(args.region.read_text()) if args.region else None
        if args.region and region is None:
            raise ValueError("Region must contain polygon vertices")
        config = VideoConfig(line_y=args.line_y, max_frames=args.max_frames, region=region)
        report = process_video(args.video, args.output, detector, config)
        print(
            json.dumps(
                {key: report[key] for key in ("counts", "frames_processed", "truncated")}, indent=2
            )
        )
    except (ValueError, FileNotFoundError, RuntimeError, cv2.error, OSError) as error:
        parser.exit(2, f"people-flow: {error}\n")


if __name__ == "__main__":
    main()
