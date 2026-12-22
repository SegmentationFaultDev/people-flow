"""Render actual offline demo predictions; all pictured parts are synthetic."""

from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from defect_inspection.data import synthetic_image
from defect_inspection.inspection import inspect
from defect_inspection.models import load_model


def main() -> None:
    model, metadata = load_model(Path("artifacts/synthetic/opencv"))
    output = Path("docs")
    output.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=14)
    frames = []
    for defect in ("good", "scratch", "chip", "contamination"):
        image, mask = synthetic_image(99971, defect)
        result = inspect(image, model, metadata)
        panel = Image.new("RGB", (784, 360), "#101827")
        draw = ImageDraw.Draw(panel)
        draw.text((24, 16), "INDUSTRIAL DEFECT INSPECTION", font=font, fill="#7ee6c4")
        draw.text((24, 48), f"Synthetic part / {defect}", font=small, fill="#a3b3c9")
        images = [image, result["overlay"], cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]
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
        frames.append(panel)
    frames[1].save(output / "preview.png")
    frames[0].save(
        output / "demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=1800,
        loop=0,
        optimize=True,
    )


if __name__ == "__main__":
    main()
