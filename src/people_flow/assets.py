"""Retrieve the documented model without downloading anything during inference."""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

MODEL_REVISION = "a74cdfad334b102cbd8daed769fbe1d4cb1c327a"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    + MODEL_REVISION
    + "/models/object_detection_yolox/object_detection_yolox_2022nov.onnx"
)
MODEL_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"


def model_path() -> Path:
    return Path(os.environ.get("PEOPLE_FLOW_MODEL", "models/yolox.onnx"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_model(destination: Path) -> Path:
    if destination.exists():
        if sha256(destination) != MODEL_SHA256:
            raise ValueError("An existing model has a different checksum; use another output path")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "people-flow/0.2"})
            with urllib.request.urlopen(request, timeout=60) as response:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 100 * 1024 * 1024:
                        raise ValueError("The model download exceeds 100 MiB")
                    temporary.write(chunk)
        if sha256(temporary_path) != MODEL_SHA256:
            raise ValueError("Downloaded model checksum does not match the pinned weights")
        temporary_path.replace(destination)
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
