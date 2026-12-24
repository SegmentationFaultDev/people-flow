import hashlib
import io
import sys

import pytest

from people_flow import assets
from people_flow.__main__ import main


def test_model_download_integrity_existing_and_mismatch(tmp_path, monkeypatch):
    content = b"model fixture"
    monkeypatch.setattr(assets, "MODEL_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(
        assets.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(content)
    )
    target = tmp_path / "weights" / "model.onnx"
    assert assets.prepare_model(target) == target
    assert target.read_bytes() == content
    assert assets.prepare_model(target) == target
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="different checksum"):
        assets.prepare_model(target)
    target.unlink()
    monkeypatch.setattr(assets, "MODEL_SHA256", "incorrect")
    with pytest.raises(ValueError, match="does not match"):
        assets.prepare_model(target)
    assert list(target.parent.iterdir()) == []


def test_cli_detector_selection_and_existing_output(video, tmp_path, monkeypatch, capsys):
    import people_flow.__main__ as cli

    class EmptyDetector:
        name = "ssdlite"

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
        ["people-flow", "analyze", str(video), "--detector", "ssdlite", "--output", str(output)],
    )
    main()
    assert '"frames_processed": 12' in capsys.readouterr().out
    assert selected == ["ssdlite"]
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "empty output directory" in capsys.readouterr().err


@pytest.mark.parametrize(
    "detector, release, filename, checksum_name",
    [
        ("ssdlite", "pedestrian-v1", "pedestrian.onnx", "PEDESTRIAN_SHA256"),
        ("yolox-m", "yolox-m-v1", "yolox-m.onnx", "YOLOX_M_SHA256"),
    ],
)
def test_private_model_download_and_checksum(
    tmp_path, monkeypatch, detector, release, filename, checksum_name
):
    from pathlib import Path

    content = b"exported pedestrian weights"
    monkeypatch.setattr(assets, checksum_name, hashlib.sha256(content).hexdigest())
    calls = []

    def download(arguments, **kwargs):
        calls.append(arguments)
        Path(arguments[arguments.index("--output") + 1]).write_bytes(content)

    monkeypatch.setattr(assets.subprocess, "run", download)
    destination = tmp_path / filename
    assert assets.prepare_model(destination, detector) == destination
    assert destination.read_bytes() == content
    assert calls[0][:4] == ["gh", "release", "download", release]
    assert calls[0][calls[0].index("--pattern") + 1] == filename
    assert assets.model_path(detector).name == filename


def test_private_download_failure_leaves_no_partial_file(tmp_path, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("gh")

    monkeypatch.setattr(assets.subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="GitHub CLI"):
        assets.prepare_model(tmp_path / "pedestrian.onnx", "ssdlite")
    assert list(tmp_path.iterdir()) == []
