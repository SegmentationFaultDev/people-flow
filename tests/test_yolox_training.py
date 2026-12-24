from pathlib import Path

import pytest


def training_module():
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from people_flow import yolox_training

    return yolox_training


def test_rgb_adapter_preserves_target_and_reverses_channels():
    module = training_module()
    torch = module.torch

    class Recorder(torch.nn.Module):
        def forward(self, image, target):
            self.target = target
            return image

    recorder = Recorder()
    target = torch.tensor([4])
    image = torch.tensor([1, 2, 3]).reshape(1, 3, 1, 1)
    actual = module.RGBYOLOX(recorder)(image, target)
    assert actual.flatten().tolist() == [3, 2, 1]
    assert recorder.target is target


def test_rejects_unpinned_upstream_before_loading_weights(tmp_path, monkeypatch):
    module = training_module()
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *args, **kwargs: "different-revision"
    )
    with pytest.raises(ValueError, match="pinned upstream"):
        module.load_model(tmp_path, Path("missing"))
