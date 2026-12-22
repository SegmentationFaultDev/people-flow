import argparse
from pathlib import Path

import cv2

from .data import generate_synthetic, read_image
from .download import download_bottle
from .experiment import benchmark, evaluate, train
from .inspection import inspect
from .models import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial defect inspection")
    commands = parser.add_subparsers(dest="command", required=True)
    synthetic = commands.add_parser(
        "synthetic", help="Generate an explicitly synthetic demo dataset"
    )
    synthetic.add_argument("--data", type=Path, default=Path("data/synthetic"))
    download = commands.add_parser("download", help="Download pinned MVTec AD bottle images")
    download.add_argument("--data", type=Path, default=Path("data/bottle"))
    fit = commands.add_parser("train")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument(
        "--models",
        nargs="+",
        choices=["opencv", "resnet18-knn"],
        default=["opencv", "resnet18-knn"],
    )
    fit.add_argument("--seed", type=int, default=42)
    score = commands.add_parser("evaluate")
    score.add_argument("--data", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--reports", type=Path, required=True)
    latency = commands.add_parser("benchmark")
    latency.add_argument("--data", type=Path, required=True)
    latency.add_argument("--output", type=Path, required=True)
    latency.add_argument("--reports", type=Path, required=True)
    latency.add_argument("--observations", type=int, default=1000)
    predict = commands.add_parser("predict")
    predict.add_argument("image", type=Path)
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--save", type=Path, default=Path("prediction.png"))
    args = parser.parse_args()
    if args.command == "synthetic":
        generate_synthetic(args.data)
    elif args.command == "download":
        download_bottle(args.data)
    elif args.command == "train":
        train(args.data, args.output, args.models, args.seed)
    elif args.command == "evaluate":
        evaluate(args.data, args.output, args.reports)
    elif args.command == "benchmark":
        benchmark(args.data, args.output, args.reports, args.observations)
    elif args.command == "predict":
        model, metadata = load_model(args.model)
        result = inspect(read_image(args.image), model, metadata)
        args.save.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.save), result["overlay"]):
            raise ValueError("Cannot write output image")
        print({k: v for k, v in result.items() if k not in {"overlay", "mask"}})


if __name__ == "__main__":
    main()
