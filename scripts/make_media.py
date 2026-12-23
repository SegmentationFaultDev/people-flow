"""Render real model predictions on attributed MVTec photos or synthetic parts."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from defect_inspection.data import read_image, resize, synthetic_image
from defect_inspection.inspection import inspect
from defect_inspection.models import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["bottle", "synthetic"], default="bottle")
    args = parser.parse_args()
    model, metadata = load_model(Path("artifacts") / args.dataset / "opencv")
    output = Path("docs")
    output.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)
    frames = []
    if args.dataset == "bottle":
        source = Path("src/defect_inspection/web/examples")
        manifest = json.loads((source / "manifest.json").read_text())
        examples = []
        for defect, entry in manifest["examples"].items():
            image = read_image(source / entry["file"])
            mask = np.zeros(image.shape[:2], np.uint8)
            if "mask_file" in entry:
                mask = cv2.imread(str(source / entry["mask_file"]), cv2.IMREAD_GRAYSCALE)
            examples.append((defect, image, mask))
    else:
        examples = [
            (defect, *synthetic_image(99971, defect))
            for defect in ("good", "scratch", "chip", "contamination")
        ]
    for defect, image, mask in examples:
        result = inspect(image, model, metadata)
        panel = Image.new("RGB", (784, 384), "#101827")
        draw = ImageDraw.Draw(panel)
        draw.text((24, 16), "INDUSTRIAL DEFECT INSPECTION", font=font, fill="#7ee6c4")
        description = (
            "MVTec AD bottle / real photo" if args.dataset == "bottle" else "Synthetic part"
        )
        draw.text((24, 48), f"{description} / {defect}", font=small, fill="#a3b3c9")
        mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        images = [resize(image), result["overlay"], cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]
        labels = ["INPUT", "OPENCV ANOMALY MAP", "GROUND TRUTH"]
        for i, (array, label) in enumerate(zip(images, labels, strict=True)):
            x = 24 + i * 252
            panel.paste(Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB)), (x, 99))
            draw.text((x, 76), label, font=small, fill="#a3b3c9")
        verdict = "DEFECT" if result["defective"] else "NORMAL"
        draw.text(
            (24, 332),
            f"{verdict}  |  score {result['score']:.3f}  |  threshold {result['threshold']:.3f}",
            font=small,
            fill="#ffb886" if result["defective"] else "#7ee6c4",
        )
        if args.dataset == "bottle":
            draw.text(
                (24, 358),
                "Photo: MVTec Software GmbH / CC BY-NC-SA 4.0",
                font=small,
                fill="#a3b3c9",
            )
        frames.append(panel)
    prefix = "" if args.dataset == "bottle" else "synthetic-"
    frames[1].save(output / f"{prefix}preview.png")
    frames[0].save(
        output / f"{prefix}demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=1800,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    main()
