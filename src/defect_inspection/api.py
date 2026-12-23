"""Local-only-by-default FastAPI demo with bounded uploads and ready-made examples."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import base64
import os

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError

from .data import synthetic_image
from .inspection import inspect
from .models import load_model

app = FastAPI(title="Industrial Defect Inspection", version="0.1.0")
cv2.setNumThreads(2)
ROOT = Path(__file__).parent
REAL_EXAMPLES = ("good", "broken", "contamination")
MODEL_IDS = ("synthetic/opencv", "synthetic/resnet18-knn", "bottle/opencv", "bottle/resnet18-knn")
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000


def artifacts_root() -> Path:
    return Path(os.environ.get("DEFECT_ARTIFACTS_DIR", "artifacts"))


@lru_cache(maxsize=4)
def get_model(root: str, model_id: str):
    return load_model(Path(root) / model_id)


def png(image: np.ndarray) -> bytes:
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Cannot encode output image")
    return buffer.tobytes()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ready_models": [
            m for m in MODEL_IDS if (artifacts_root() / m / "metadata.json").is_file()
        ],
    }


@app.get("/example/{defect}", include_in_schema=False)
def example(defect: str):
    if defect not in {"good", "scratch", "chip", "contamination"}:
        raise HTTPException(404, "Unknown example")
    image, _ = synthetic_image(99971, defect)
    return Response(png(image), media_type="image/png")


@app.get("/example/real/{defect}", include_in_schema=False)
def real_example(defect: str):
    if defect not in REAL_EXAMPLES:
        raise HTTPException(404, "Unknown real example")
    return FileResponse(ROOT / "web" / "examples" / f"{defect}.png", media_type="image/png")


@app.post("/predict")
def predict(file: UploadFile = File(...), model: str = Form("synthetic/opencv")):
    if model not in MODEL_IDS:
        raise HTTPException(400, "Unknown model")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Maximum file size is 8 MiB")
    try:
        with Image.open(BytesIO(content)) as probe:
            if probe.width * probe.height > MAX_PIXELS:
                raise HTTPException(413, "Maximum image size is 16 megapixels")
            if probe.format not in {"PNG", "JPEG"}:
                raise HTTPException(415, "Use PNG or JPEG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Cannot decode image") from None
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Cannot decode image")
    try:
        fitted, metadata = get_model(str(artifacts_root()), model)
    except FileNotFoundError:
        raise HTTPException(503, "Fit or download the selected model first; see README") from None
    result = inspect(image, fitted, metadata)
    result["overlay"] = base64.b64encode(png(result["overlay"])).decode("ascii")
    result["mask"] = base64.b64encode(png(result["mask"])).decode("ascii")
    result["model"] = model
    return result
