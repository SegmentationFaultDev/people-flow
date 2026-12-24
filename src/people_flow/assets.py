"""Retrieve the documented models without downloading anything during inference."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

MODEL_REPOSITORY = "SegmentationFaultDev/people-flow"
MODEL_RELEASE = "models-v1"
MAX_MODEL_BYTES = 100 * 1024 * 1024
MODEL_FILENAME = "yolox.onnx"
CROWDHUMAN_FILENAME = "yolox-crowdhuman.onnx"
MODEL_SHA256 = "8969f3af79b3cf9a9f0ff2ffc1749b06196000b705fcaf5dbc2153e06126035c"
CROWDHUMAN_SHA256 = "3840e8ae93ac312e42486c0c445594160060e1e6fc8f07126a570704b31a575a"


def model_path(detector: str = "yolox") -> Path:
    if detector == "yolox-crowdhuman":
        return Path(os.environ.get("PEOPLE_FLOW_CROWDHUMAN_MODEL", f"models/{CROWDHUMAN_FILENAME}"))
    if detector == "yolox":
        return Path(os.environ.get("PEOPLE_FLOW_MODEL", f"models/{MODEL_FILENAME}"))
    raise ValueError("Unknown detector")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _download_model(destination: Path, filename: str) -> None:
    url = f"https://github.com/{MODEL_REPOSITORY}/releases/download/{MODEL_RELEASE}/{filename}"
    try:
        with urlopen(url, timeout=30) as response, destination.open("wb") as stream:
            size = 0
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_MODEL_BYTES:
                    raise ValueError("The model download exceeds 100 MiB")
                stream.write(chunk)
        return
    except HTTPError as error:
        if error.code not in (401, 403, 404):
            raise RuntimeError(
                "Could not download the model release; check GitHub availability"
            ) from None
    except (URLError, TimeoutError):
        raise RuntimeError(
            "Could not download the model release; check your network connection"
        ) from None
    try:
        subprocess.run(
            [
                "gh",
                "release",
                "download",
                MODEL_RELEASE,
                "--repo",
                MODEL_REPOSITORY,
                "--pattern",
                filename,
                "--output",
                str(destination),
                "--clobber",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError(
            "The model release is unavailable. For a private repository, install GitHub CLI (gh), "
            f"run gh auth login and check access to {MODEL_REPOSITORY}"
        ) from None
    if destination.stat().st_size > MAX_MODEL_BYTES:
        raise ValueError("The model download exceeds 100 MiB")


def prepare_model(destination: Path, detector: str = "yolox") -> Path:
    if detector == "yolox":
        filename, checksum = MODEL_FILENAME, MODEL_SHA256
    elif detector == "yolox-crowdhuman":
        filename, checksum = CROWDHUMAN_FILENAME, CROWDHUMAN_SHA256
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
        _download_model(temporary_path, filename)
        if sha256(temporary_path) != checksum:
            raise ValueError("Downloaded model checksum does not match the pinned weights")
        temporary_path.replace(destination)
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
