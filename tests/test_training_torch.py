import cv2
import numpy as np
import pytest


from people_flow.detection import SSDLiteDetector


def test_export_matches_torch_and_decodes_in_opencv(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    from people_flow.training import RawSSDLite, export_model

    torch.set_num_threads(2)
    torch.manual_seed(7)
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None).eval()
    destination = tmp_path / "model.onnx"
    export_model(model, destination)
    frame = np.full((80, 160, 3), (10, 80, 160), dtype=np.uint8)
    blob = cv2.dnn.blobFromImage(frame, 1 / 127.5, (320, 320), (127.5, 127.5, 127.5), swapRB=True)
    with torch.inference_mode():
        expected = RawSSDLite(model)(torch.from_numpy(blob)).numpy()
    detector = SSDLiteDetector(destination, threshold=0.001)
    detector.net.setInput(blob)
    actual = detector.net.forward()
    np.testing.assert_allclose(actual, expected, rtol=0.0003, atol=0.0003)
    assert actual.shape == (1, 3234, 5)
    assert detector.detect(frame)
