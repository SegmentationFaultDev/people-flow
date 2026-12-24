import cv2
import numpy as np
import pytest

from people_flow.detection import YOLOXDetector


@pytest.fixture
def detector(tmp_path, monkeypatch):
    class Network:
        def setPreferableBackend(self, value):
            pass

        def setPreferableTarget(self, value):
            pass

    weights = tmp_path / "model.onnx"
    weights.touch()
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: Network())
    return YOLOXDetector(weights)


def prediction(raw, index, center, size, score=0.9, category=0):
    grid_y, grid_x = divmod(index, 80)
    raw[index, :2] = np.array(center) / 8 - (grid_x, grid_y)
    raw[index, 2:4] = np.log(np.array(size) / 8)
    raw[index, 4] = score
    raw[index, 5 + category] = 1


def test_person_class_nms_clipping_and_coordinate_scaling(detector):
    raw = np.zeros((8400, 85), dtype=np.float32)
    prediction(raw, 0, (160, 160), (80, 160))
    prediction(raw, 1, (161, 161), (80, 160), 0.8)
    prediction(raw, 2, (400, 160), (80, 160), category=2)
    prediction(raw, 3, (20, 200), (80, 160), 0.7)
    prediction(raw, 4, (550, 160), (80, 160), 0.1)
    detections = detector.decode(raw, width=320, height=160, scale=2)
    assert len(detections) == 2
    assert detections[0].box == pytest.approx((60, 40, 100, 120))
    assert detections[1].box == pytest.approx((0, 60, 30, 140))
    assert detections[0].score == pytest.approx(0.9)


def test_empty_and_unexpected_model_output(detector):
    assert detector.decode(np.zeros((8400, 85)), 640, 640, 1) == []
    with pytest.raises(ValueError, match="Unexpected YOLOX"):
        detector.decode(np.zeros((1, 85)), 640, 640, 1)


def test_rgb_top_left_letterbox(detector):
    class Network:
        def setInput(self, blob):
            assert blob.shape == (1, 3, 640, 640)
            assert list(blob[0, :, 100, 100]) == [30, 20, 10]
            assert list(blob[0, :, 500, 100]) == [114, 114, 114]

        def forward(self):
            return np.zeros((1, 8400, 85), dtype=np.float32)

    detector.net = Network()
    assert detector.detect(np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)) == []


def test_ssdlite_decoding_nms_clipping_and_bad_output(tmp_path, monkeypatch):
    from people_flow.detection import SSDLiteDetector

    class Network:
        def setPreferableBackend(self, _):
            pass

        def setPreferableTarget(self, _):
            pass

    weights = tmp_path / "ssd.onnx"
    weights.touch()
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda _: Network())
    detector = SSDLiteDetector(weights)
    raw = np.zeros((3234, 5), dtype=np.float32)
    raw[0] = [32, 32, 96, 160, 0.9]
    raw[1] = [33, 33, 97, 161, 0.8]
    raw[2] = [-10, 200, 400, 400, 0.7]
    raw[3] = [0, 0, 20, 20, 0.1]
    raw[4] = [0, 0, np.nan, 20, 0.9]
    found = detector.decode(raw, 640, 160)
    assert len(found) == 2
    assert found[0].box == pytest.approx((64, 16, 192, 80))
    assert found[1].box == pytest.approx((0, 100, 640, 160))
    assert detector.decode(np.zeros_like(raw), 640, 160) == []
    with pytest.raises(ValueError, match="Unexpected SSDLite"):
        detector.decode(np.zeros((1, 5)), 640, 160)


@pytest.mark.parametrize("name", ["yolox", "yolox-m"])
def test_yolox_variants_preserve_reported_name(detector, tmp_path, name):
    from people_flow.detection import make_detector

    selected = make_detector(name, tmp_path / "model.onnx")
    assert isinstance(selected, YOLOXDetector)
    assert selected.name == name
