import hashlib
import io
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from people_flow import assets
from people_flow.__main__ import main

MODEL_CASES = [
    ("yolox", "yolox.onnx", "MODEL_SHA256"),
    ("yolox-crowdhuman", "yolox-crowdhuman.onnx", "CROWDHUMAN_SHA256"),
]


@pytest.mark.parametrize("detector, filename, checksum_name", MODEL_CASES)
def test_public_download_integrity_existing_and_mismatch(
    tmp_path, monkeypatch, detector, filename, checksum_name
):
    content = b"model fixture"
    monkeypatch.setattr(assets, checksum_name, hashlib.sha256(content).hexdigest())
    calls = []

    def download(url, **kwargs):
        calls.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(assets, "urlopen", download)
    monkeypatch.setattr(assets.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected gh call"))
    target = tmp_path / "weights" / filename
    assert assets.prepare_model(target, detector) == target
    assert target.read_bytes() == content
    assert calls == [
        f"https://github.com/SegmentationFaultDev/people-flow/releases/download/models-v1/{filename}"
    ]
    assert assets.prepare_model(target, detector) == target
    assert len(calls) == 1
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="different checksum"):
        assets.prepare_model(target, detector)
    assert target.read_bytes() == b"corrupt"
    assert len(calls) == 1


@pytest.mark.parametrize("detector, filename, checksum_name", MODEL_CASES)
@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("rejection", ["checksum", "size"])
def test_rejected_download_leaves_no_partial_file(
    tmp_path, monkeypatch, detector, filename, checksum_name, private, rejection
):
    content = b"exported pedestrian weights"
    checksum = hashlib.sha256(content).hexdigest() if rejection == "size" else "incorrect"
    monkeypatch.setattr(assets, checksum_name, checksum)
    if rejection == "size":
        monkeypatch.setattr(assets, "MAX_MODEL_BYTES", len(content) - 1)

    def download(url, **kwargs):
        if private:
            raise HTTPError(url, 404, "Not Found", None, None)
        return io.BytesIO(content)

    def private_download(arguments, **kwargs):
        Path(arguments[arguments.index("--output") + 1]).write_bytes(content)

    monkeypatch.setattr(assets, "urlopen", download)
    monkeypatch.setattr(assets.subprocess, "run", private_download)
    target = tmp_path / "weights" / filename
    message = "exceeds" if rejection == "size" else "does not match"
    with pytest.raises(ValueError, match=message):
        assets.prepare_model(target, detector)
    assert list(target.parent.iterdir()) == []


@pytest.mark.parametrize("detector, filename, checksum_name", MODEL_CASES)
@pytest.mark.parametrize("status", [401, 403, 404])
def test_private_release_fallback(tmp_path, monkeypatch, detector, filename, checksum_name, status):
    content = b"exported pedestrian weights"
    monkeypatch.setattr(assets, checksum_name, hashlib.sha256(content).hexdigest())
    calls = []

    def download(url, **kwargs):
        raise HTTPError(url, status, "Unavailable", None, None)

    def private_download(arguments, **kwargs):
        calls.append(arguments)
        Path(arguments[arguments.index("--output") + 1]).write_bytes(content)

    monkeypatch.setattr(assets, "urlopen", download)
    monkeypatch.setattr(assets.subprocess, "run", private_download)
    destination = tmp_path / filename
    assert assets.prepare_model(destination, detector) == destination
    assert destination.read_bytes() == content
    assert calls[0][:4] == ["gh", "release", "download", "models-v1"]
    assert calls[0][calls[0].index("--repo") + 1] == "SegmentationFaultDev/people-flow"
    assert calls[0][calls[0].index("--pattern") + 1] == filename
    assert assets.model_path(detector).name == filename


@pytest.mark.parametrize(
    "failure", [FileNotFoundError("gh"), subprocess.CalledProcessError(1, ["gh"])]
)
def test_private_download_failure_leaves_no_partial_file(tmp_path, monkeypatch, failure):
    def download(url, **kwargs):
        raise HTTPError(url, 404, "Not Found", None, None)

    def missing(arguments, **kwargs):
        Path(arguments[arguments.index("--output") + 1]).write_bytes(b"partial")
        raise failure

    monkeypatch.setattr(assets, "urlopen", download)
    monkeypatch.setattr(assets.subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="GitHub CLI"):
        assets.prepare_model(tmp_path / "yolox-crowdhuman.onnx", "yolox-crowdhuman")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "failure", [URLError("offline"), HTTPError("https://github.com", 500, "Error", None, None)]
)
def test_network_failure_does_not_attempt_authentication(tmp_path, monkeypatch, failure):
    def download(url, **kwargs):
        raise failure

    monkeypatch.setattr(assets, "urlopen", download)
    monkeypatch.setattr(assets.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected gh call"))
    with pytest.raises(RuntimeError, match="Could not download"):
        assets.prepare_model(tmp_path / "yolox.onnx")
    assert list(tmp_path.iterdir()) == []


def test_cli_detector_selection_and_existing_output(video, tmp_path, monkeypatch, capsys):
    import people_flow.__main__ as cli

    class EmptyDetector:
        name = "yolox-crowdhuman"

        def detect(self, frame):
            return []

    selected = []

    def detector(name, weights, confidence):
        selected.append(name)
        return EmptyDetector()

    monkeypatch.setattr(cli, "make_detector", detector)
    output = tmp_path / "analysis"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "people-flow",
            "analyze",
            str(video),
            "--detector",
            "yolox-crowdhuman",
            "--output",
            str(output),
        ],
    )
    main()
    assert '"frames_processed": 12' in capsys.readouterr().out
    assert selected == ["yolox-crowdhuman"]
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "empty output directory" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["ssdlite", "yolox-m"])
def test_removed_detectors_do_not_fall_back_to_original_weights(tmp_path, name):
    with pytest.raises(ValueError, match="Unknown detector"):
        assets.model_path(name)
    target = tmp_path / "model.onnx"
    with pytest.raises(ValueError, match="No downloadable weights"):
        assets.prepare_model(target, name)
    assert not target.exists()
