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


def model_path(detector: str = "yolox") -> Path:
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
    if detector not in {"yolox", "ssdlite"}:
        raise ValueError("No downloadable weights for this detector")
    url, checksum = (
        (PEDESTRIAN_URL, PEDESTRIAN_SHA256) if detector == "ssdlite" else (MODEL_URL, MODEL_SHA256)
    )
    if destination.exists():
        if sha256(destination) != checksum:
            raise ValueError("An existing model has a different checksum; use another output path")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            if detector == "ssdlite":
                try:
                    subprocess.run(
                        [
                            "gh",
                            "release",
                            "download",
                            "pedestrian-v1",
                            "--repo",
                            "SegmentationFaultDev/people-flow",
                            "--pattern",
                            "pedestrian.onnx",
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
                request = urllib.request.Request(url, headers={"User-Agent": "people-flow/0.2"})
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
