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


def test_cli_hog_and_existing_output(video, tmp_path, monkeypatch, capsys):
    output = tmp_path / "analysis"
    monkeypatch.setattr(
        sys,
        "argv",
        ["people-flow", "analyze", str(video), "--detector", "hog", "--output", str(output)],
    )
    main()
    assert '"frames_processed": 12' in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "empty output directory" in capsys.readouterr().err
