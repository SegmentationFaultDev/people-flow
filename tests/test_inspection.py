from io import BytesIO
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from defect_inspection.api import MAX_BYTES, app, get_model
from defect_inspection.data import generate_synthetic, manifest, split_normal, synthetic_image
from defect_inspection.experiment import evaluate, train
from defect_inspection.inspection import inspect
from defect_inspection.models import FeatureModel, TemplateModel, image_score, load_model


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    root = tmp_path_factory.mktemp("inspection")
    data, output = root / "data", root / "artifacts" / "synthetic"
    generate_synthetic(data)
    train(data, output, ["opencv"])
    return data, output


def test_learned_detector_localizes_unseen_contamination(fitted):
    _, output = fitted
    model, metadata = load_model(output / "opencv")
    normal, _ = synthetic_image(991271)
    defective, truth = synthetic_image(991271, "contamination")
    good = inspect(normal, model, metadata)
    bad = inspect(defective, model, metadata)
    assert not good["defective"]
    assert bad["defective"]
    assert bad["score"] > good["score"]
    intersection = np.logical_and(bad["mask"] > 0, truth > 0).sum()
    assert intersection / (truth > 0).sum() > 0.6
    assert bad["boxes"]


def test_serialization_preserves_predictions(fitted, tmp_path):
    _, output = fitted
    model, _ = load_model(output / "opencv")
    image, _ = synthetic_image(1526, "scratch")
    expected = model.predict(image)
    model.save(tmp_path)
    restored = TemplateModel()
    restored.load(tmp_path)
    np.testing.assert_allclose(restored.predict(image), expected, atol=1e-5)


def test_train_calibration_test_are_disjoint_and_duplicates_rejected(fitted):
    data, _ = fitted
    training, calibration = split_normal(data, 42)
    assert not set(training) & set(calibration)
    assert split_normal(data, 42) == (training, calibration)
    with pytest.raises(ValueError, match="overlaps"):
        manifest(data, training, calibration + [training[0]])


def test_threshold_does_not_depend_on_test_defects(fitted, tmp_path):
    data, output = fitted
    original = json.loads((output / "opencv" / "metadata.json").read_text())
    image, _ = synthetic_image(88422, "chip")
    extra = data / "test" / "chip" / "extra.png"
    cv2.imwrite(str(extra), image)
    mask = data / "ground_truth" / "chip" / "extra_mask.png"
    cv2.imwrite(str(mask), np.ones((224, 224), np.uint8) * 255)
    try:
        train(data, tmp_path, ["opencv"])
        repeated = json.loads((tmp_path / "opencv" / "metadata.json").read_text())
        assert repeated["image_threshold"] == original["image_threshold"]
        assert repeated["pixel_threshold"] == original["pixel_threshold"]
    finally:
        extra.unlink()
        mask.unlink()


def test_evaluation_saves_individual_observations_and_rejects_changed_data(fitted, tmp_path):
    data, output = fitted
    report = evaluate(data, output, tmp_path)
    result = report["models"]["opencv"]
    assert result["test_images"] == 105
    assert result["latency_protocol"]["observations"] == 105
    assert set(result["latency_ms"]) == {"p50", "p90", "p95", "p98", "p99"}
    assert len((tmp_path / "opencv-predictions.csv").read_text().splitlines()) == 106
    path = data / "test" / "good" / "000.png"
    original = path.read_bytes()
    try:
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="changed"):
            evaluate(data, output, tmp_path)
    finally:
        path.write_bytes(original)


def test_input_validation():
    model = TemplateModel()
    with pytest.raises(ValueError, match="uint8 BGR"):
        model.predict(np.ones((16, 16), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8 BGR"):
        model.predict(np.ones((16, 16, 3), dtype=np.float32))
    assert image_score(np.full((4, 4), 3.2)) == pytest.approx(3.2)


def test_feature_pipeline_and_numpy_artifact_roundtrip_without_network(
    fitted, tmp_path, monkeypatch
):
    import torch
    import torchvision.models

    torch.manual_seed(42)
    network = torchvision.models.resnet18(weights=None)
    monkeypatch.setattr(torchvision.models, "resnet18", lambda weights: network)
    data, _ = fitted
    model = FeatureModel()
    model.fit(sorted((data / "train" / "good").glob("*.png"))[:3])
    image, _ = synthetic_image(449122, "contamination")
    expected = model.predict(image)
    assert expected.shape == (224, 224)
    assert np.isfinite(expected).all()
    assert expected.min() >= 0 and expected.std() > 0
    model.save(tmp_path)
    restored = FeatureModel()
    restored.load(tmp_path)
    np.testing.assert_allclose(restored.predict(image), expected, atol=1e-5)


@pytest.fixture
def client(fitted, monkeypatch):
    _, output = fitted
    monkeypatch.setenv("DEFECT_ARTIFACTS_DIR", str(output.parent))
    get_model.cache_clear()
    with TestClient(app) as client:
        yield client
    get_model.cache_clear()


def test_api_accepts_png_and_returns_localization(client):
    example = client.get("/example/contamination")
    response = client.post("/predict", files={"file": ("part.png", example.content, "image/png")})
    assert response.status_code == 200
    payload = response.json()
    assert payload["defective"]
    assert payload["coordinate_size"] == [224, 224]
    assert payload["boxes"] and payload["overlay"]
    assert "synthetic/opencv" in client.get("/health").json()["ready_models"]
    assert client.get("/").status_code == 200


@pytest.mark.parametrize("kind", ["good", "broken", "contamination"])
def test_real_examples_are_unchanged_images_from_the_published_test(client, kind):
    from defect_inspection.api import ROOT

    source = ROOT / "web" / "examples"
    entry = json.loads((source / "manifest.json").read_text())["examples"][kind]
    split = json.loads((Path(__file__).parents[1] / "reports/bottle/split.json").read_text())
    test_hashes = {item["path"]: item["sha256"] for item in split["test"]}
    response = client.get(f"/example/real/{kind}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    digest = hashlib.sha256(response.content).hexdigest()
    assert digest == entry["sha256"] == test_hashes[entry["source_path"]]
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (900, 900, 3)
    if "mask_file" in entry:
        mask_hashes = {item["path"]: item["sha256"] for item in split["masks"]}
        digest = hashlib.sha256((source / entry["mask_file"]).read_bytes()).hexdigest()
        assert digest == entry["mask_sha256"] == mask_hashes[entry["mask_source_path"]]


@pytest.mark.parametrize("content,status", [(b"not an image", 400), (b"x" * (MAX_BYTES + 1), 413)])
def test_api_rejects_bad_uploads(client, content, status):
    assert client.post("/predict", files={"file": ("x.png", content)}).status_code == status


def test_api_rejects_large_dimensions_and_unsupported_formats(client):
    buffer = BytesIO()
    Image.new("L", (4001, 4000)).save(buffer, format="PNG")
    response = client.post("/predict", files={"file": ("large.png", buffer.getvalue())})
    assert response.status_code == 413
    buffer = BytesIO()
    Image.new("RGB", (5, 5)).save(buffer, format="BMP")
    assert client.post("/predict", files={"file": ("x.bmp", buffer.getvalue())}).status_code == 415


def test_api_model_errors_are_explicit(client):
    content = client.get("/example/good").content
    assert client.post("/predict").status_code == 422
    assert client.get("/example/unknown").status_code == 404
    assert client.get("/example/real/unknown").status_code == 404
    for model, status in [("../secret", 400), ("bottle/opencv", 503)]:
        response = client.post(
            "/predict", data={"model": model}, files={"file": ("x.png", content)}
        )
        assert response.status_code == status
