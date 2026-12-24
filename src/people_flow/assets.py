"""Retrieve the documented model without downloading anything during inference."""

import hashlib
import os
import subprocess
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


PEDESTRIAN_URL = "https://github.com/SegmentationFaultDev/people-flow/releases/download/pedestrian-v1/pedestrian.onnx"
PEDESTRIAN_SHA256 = "8f95c8258dd93f4a78774f1d4b58dde58f37332eb40446621f4a2f2e75aa7c4f"


YOLOX_M_SHA256 = "b5110f371c5614e822cf9cc8b3ec02d802ecd8547e921c50c5301f75d5679104"


def model_path(detector: str = "yolox") -> Path:
    if detector == "yolox-m":
        return Path(os.environ.get("PEOPLE_FLOW_YOLOX_M_MODEL", "models/yolox-m.onnx"))
    if detector == "ssdlite":
        return Path(os.environ.get("PEOPLE_FLOW_PEDESTRIAN_MODEL", "models/pedestrian.onnx"))
    return Path(os.environ.get("PEOPLE_FLOW_MODEL", "models/yolox.onnx"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_model(destination: Path, detector: str = "yolox") -> Path:
    if detector == "yolox":
        checksum = MODEL_SHA256
    elif detector == "ssdlite":
        checksum = PEDESTRIAN_SHA256
    elif detector == "yolox-m":
        checksum = YOLOX_M_SHA256
    else:
        raise ValueError("No downloadable weights for this detector")
    if destination.exists():
        if sha256(destination) != checksum:
            raise ValueError("An existing model has a different checksum; use another output path")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            if detector in {"ssdlite", "yolox-m"}:
                release, filename = (
                    ("yolox-m-v1", "yolox-m.onnx")
                    if detector == "yolox-m"
                    else ("pedestrian-v1", "pedestrian.onnx")
                )
                try:
                    subprocess.run(
                        [
                            "gh",
                            "release",
                            "download",
                            release,
                            "--repo",
                            "SegmentationFaultDev/people-flow",
                            "--pattern",
                            filename,
                            "--output",
                            str(temporary_path),
                            "--clobber",
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        timeout=120,
                    )
                except (OSError, subprocess.SubprocessError):
                    raise RuntimeError(
                        "Private model download requires GitHub CLI (gh) authenticated with access to SegmentationFaultDev/people-flow"
                    ) from None
                if temporary_path.stat().st_size > 100 * 1024 * 1024:
                    raise ValueError("The model download exceeds 100 MiB")
            else:
                request = urllib.request.Request(
                    MODEL_URL, headers={"User-Agent": "people-flow/0.2"}
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    size = 0
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > 100 * 1024 * 1024:
                            raise ValueError("The model download exceeds 100 MiB")
                        temporary.write(chunk)
        if sha256(temporary_path) != checksum:
            raise ValueError("Downloaded model checksum does not match the pinned weights")
        temporary_path.replace(destination)
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
