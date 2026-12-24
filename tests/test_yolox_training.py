from pathlib import Path

import cv2
import numpy as np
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


def test_yolox_training_geometry_matches_runtime(tmp_path):
    module = training_module()
    from people_flow.training_data import Sample

    image = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(image), np.full((20, 40, 3), (10, 20, 30), dtype=np.uint8))
    labels = np.zeros((20, 40), dtype=np.uint8)
    labels[2:18, 5:15] = 1
    cv2.imwrite(str(mask), labels)
    tensor, target = module.YOLOXImages([Sample("person", image, mask)], augment=False)[0]
    assert tensor.shape == (3, 640, 640)
    assert tensor[:, 100, 100].tolist() == [30, 20, 10]
    assert tensor[:, 500, 100].tolist() == [114, 114, 114]
    np.testing.assert_array_equal(target[0].numpy(), [0, 160, 160, 160, 256])
    assert target[1:].count_nonzero() == 0


def test_yolox_training_requires_cuda_before_reading_data(tmp_path, monkeypatch):
    module = training_module()
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA GPU"):
        module.train(tmp_path, tmp_path, Path("missing"), tmp_path / "result")
    assert not (tmp_path / "result").exists()


def test_rejects_unpinned_upstream_before_loading_weights(tmp_path, monkeypatch):
    module = training_module()
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *args, **kwargs: "different-revision"
    )
    with pytest.raises(ValueError, match="pinned upstream"):
        module.load_model(tmp_path, Path("missing"))
