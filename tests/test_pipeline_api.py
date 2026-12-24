import csv
import json
import re

import cv2
import pytest
from fastapi.testclient import TestClient

from people_flow import api
from people_flow.pipeline import VideoConfig, process_video
from people_flow.tracking import Detection


class MovingPerson:
    name = "test-sequence"

    def __init__(self):
        self.frame = 0

    def detect(self, frame):
        bottom = 35 + self.frame * 5
        self.frame += 1
        return [Detection((60, bottom - 25, 80, bottom), 0.9)]


def test_video_outputs_and_crossing(video, tmp_path):
    output = tmp_path / "result"
    report = process_video(video, output, MovingPerson(), VideoConfig(line_y=0.5))
    assert report["counts"] == {"up": 0, "down": 1}
    assert report["confirmed_track_ids"] == 1
    assert report["frames_processed"] == 12
    assert report["truncated"] is False
    assert json.loads((output / "report.json").read_text()) == report
    assert len(list(csv.DictReader((output / "events.csv").open()))) == 1
    assert len(list(csv.DictReader((output / "latency.csv").open()))) == 12
    capture = cv2.VideoCapture(str(output / "annotated.webm"))
    frames = 0
    while capture.read()[0]:
        frames += 1
    capture.release()
    assert frames == 12


def test_truncation_and_latency_sample_count(video, tmp_path):
    report = process_video(video, tmp_path / "out", MovingPerson(), VideoConfig(max_frames=5))
    assert report["frames_processed"] == 5
    assert report["truncated"] is True
    assert report["latency"]["warmup_frames"] == 5
    assert report["latency"]["percentiles_ms"] == {}


def test_invalid_video_and_config(tmp_path):
    with pytest.raises(ValueError, match="Cannot decode"):
        process_video(tmp_path / "absent", tmp_path / "out", MovingPerson(), VideoConfig())
    with pytest.raises(ValueError):
        VideoConfig(max_frames=0)


def test_latency_uses_individual_samples_after_warmup(longer_video, tmp_path):
    output = tmp_path / "timing"
    report = process_video(longer_video, output, MovingPerson(), VideoConfig())
    samples = list(csv.DictReader((output / "latency.csv").open()))
    assert len(samples) == 40
    assert sum(row["warmup"] == "True" for row in samples) == 20
    latency = report["latency"]
    assert latency["observations"] == 20
    assert latency["tail_limit"] is True
    values = latency["percentiles_ms"]
    assert 0 < values["p50"] <= values["p90"] <= values["p95"] <= values["p98"] <= values["p99"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PEOPLE_FLOW_RESULTS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setattr(api, "make_detector", lambda *args: MovingPerson())
    with TestClient(api.app) as client:
        yield client


def upload(client, video, **data):
    with video.open("rb") as stream:
        return client.post(
            f"{api.BASE_PATH}/analyze", files={"file": ("video.avi", stream)}, data=data
        )


def test_api_real_video_and_download_allowlist(client, video):
    response = upload(client, video, line_y=0.5)
    assert response.status_code == 200
    body = response.json()
    assert body["counts"]["down"] == 1
    for name, url in body["files"].items():
        assert url.startswith(f"{api.BASE_PATH}/results/")
        result = client.get(url)
        assert result.status_code == 200
        assert result.content
    assert client.get(f"{api.BASE_PATH}/results/{body['result_id']}/input.video").status_code == 404
    assert client.get(f"{api.BASE_PATH}/results/not-a-uuid/report.json").status_code == 404
    assert client.get(f"{api.BASE_PATH}/").status_code == 200
    assert client.get(f"{api.BASE_PATH}/health").status_code == 200


@pytest.mark.parametrize(
    "data",
    [
        {"detector": "other"},
        {"detector": "hog"},
        {"line_y": 0},
        {"confidence": 2},
        {"max_frames": 0},
    ],
)
def test_api_invalid_parameters(client, video, data):
    assert upload(client, video, **data).status_code == 400


def test_api_empty_invalid_oversized_and_missing_model(client, video, monkeypatch):
    assert (
        client.post(f"{api.BASE_PATH}/analyze", files={"file": ("empty", b"")}).status_code == 400
    )
    assert (
        client.post(f"{api.BASE_PATH}/analyze", files={"file": ("bad", b"not video")}).status_code
        == 422
    )
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert upload(client, video).status_code == 413
    monkeypatch.setattr(api, "MAX_BYTES", 128 * 1024 * 1024)

    def missing(*args):
        raise FileNotFoundError()

    monkeypatch.setattr(api, "make_detector", missing)
    assert upload(client, video).status_code == 503
    assert list(api.results_root().iterdir()) == []


def test_busy_and_result_retention(client, video):
    api.CAPACITY.acquire()
    api.CAPACITY.acquire()
    try:
        assert upload(client, video).status_code == 503
    finally:
        api.CAPACITY.release()
        api.CAPACITY.release()
    for _ in range(10):
        key, _ = api.create_job()
        api.ACTIVE.remove(key)
    assert len(list(api.results_root().iterdir())) == 8


def test_api_area_analysis(client, video):
    region = [[0.3, 0.4], [0.7, 0.4], [0.7, 0.65], [0.3, 0.65]]
    response = upload(client, video, region=json.dumps(region))
    assert response.status_code == 200
    report = response.json()
    assert report["mode"] == "area"
    assert report["counts"] == {"entered": 1, "exited": 1}
    assert report["occupancy"]["maximum"] == 1


def test_web_build_and_assets(client):
    response = client.get(f"{api.BASE_PATH}/")
    assert response.status_code == 200
    assert '<div id="root"></div>' in response.text
    assets = re.findall(rf'(?:src|href)="({api.BASE_PATH}/assets/[^"]+)"', response.text)
    assert assets
    for url in assets:
        asset = client.get(url)
        assert asset.status_code == 200
        assert asset.content
    assert client.get(f"{api.BASE_PATH}/fonts/InterVariable.ttf").status_code == 200


def test_missing_web_build_has_actionable_error(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "WEB_APP", tmp_path)
    response = client.get(f"{api.BASE_PATH}/")
    assert response.status_code == 503
    assert "npm run build" in response.json()["detail"]


@pytest.mark.parametrize(
    "region",
    [
        "null",
        "{}",
        "not json",
        " " * 8193,
        "[[0,0],[1,1],[0,1],[1,0]]",
        "[[0,0],[1,0],[1,2]]",
    ],
)
def test_api_rejects_invalid_area(client, video, region):
    assert upload(client, video, region=region).status_code == 400


@pytest.mark.parametrize("max_frames", [5, 40])
@pytest.mark.parametrize("area", [False, True])
def test_response_model_preserves_complete_report(client, longer_video, max_frames, area):
    data = {"line_y": 0.5, "max_frames": max_frames}
    if area:
        data["region"] = json.dumps([[0.3, 0.4], [0.7, 0.4], [0.7, 0.65], [0.3, 0.65]])
    response = upload(client, longer_video, **data)
    assert response.status_code == 200
    body = response.json()
    saved_report = client.get(body["files"]["report.json"]).json()
    assert {
        key: value for key, value in body.items() if key not in {"result_id", "files"}
    } == saved_report
    assert set(body["files"]) == set(api.RESULT_FILES)
    assert ("occupancy" in body) is area
    assert (body["line_y"] is None) is area
    assert (body["region"] is not None) is area
    percentiles = body["latency"]["percentiles_ms"]
    assert set(percentiles) == ({"p50", "p90", "p95", "p98", "p99"} if max_frames > 20 else set())


def test_openapi_documents_both_analysis_responses(client):
    document = client.get(f"{api.BASE_PATH}/openapi.json").json()
    success = document["paths"][f"{api.BASE_PATH}/analyze"]["post"]["responses"]["200"]
    response_schema = success["content"]["application/json"]["schema"]
    assert response_schema["discriminator"]["propertyName"] == "mode"
    assert response_schema["discriminator"]["mapping"] == {
        "area": "#/components/schemas/AreaAnalysisResponse",
        "line": "#/components/schemas/LineAnalysisResponse",
    }
    assert len(response_schema["oneOf"]) == 2
    schemas = document["components"]["schemas"]
    area = schemas["AreaAnalysisResponse"]
    line = schemas["LineAnalysisResponse"]
    assert "occupancy" in area["required"]
    assert "occupancy" not in line["properties"]
    assert area["properties"]["line_y"]["type"] == "null"
    assert line["properties"]["region"]["type"] == "null"
    assert set(schemas["ResultFiles"]["required"]) == set(api.RESULT_FILES)
    assert set(schemas["AreaCounts"]["required"]) == {"entered", "exited"}
    assert set(schemas["LineCounts"]["required"]) == {"up", "down"}
    assert schemas["AreaEvent"]["properties"]["direction"]["enum"] == ["enter", "exit"]
    assert schemas["LineEvent"]["properties"]["direction"]["enum"] == ["up", "down"]


@pytest.mark.parametrize("area", [False, True])
def test_response_schema_rejects_counts_from_other_mode(client, video, area):
    from pydantic import TypeAdapter, ValidationError

    from people_flow.api_models import AnalysisResponse

    data = {"line_y": 0.5}
    if area:
        data["region"] = json.dumps([[0.3, 0.4], [0.7, 0.4], [0.7, 0.65], [0.3, 0.65]])
    response = upload(client, video, **data)
    assert response.status_code == 200
    body = response.json()
    body["counts"] = {"up": 0, "down": 0} if area else {"entered": 0, "exited": 0}
    with pytest.raises(ValidationError):
        TypeAdapter(AnalysisResponse).validate_python(body)


def test_application_base_path_and_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == f"{api.BASE_PATH}/"
    response = client.get(api.BASE_PATH, follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"].endswith(f"{api.BASE_PATH}/")
    docs = client.get(f"{api.BASE_PATH}/docs")
    assert docs.status_code == 200
    assert f"{api.BASE_PATH}/openapi.json" in docs.text
    assert client.get(f"{api.BASE_PATH}/redoc").status_code == 200
    schema = client.get(f"{api.BASE_PATH}/openapi.json").json()
    assert set(schema["paths"]) == {f"{api.BASE_PATH}/health", f"{api.BASE_PATH}/analyze"}
    assert client.get("/health").status_code == 404
    assert client.post("/analyze").status_code == 404


@pytest.mark.parametrize(
    "detector, environment, health_key",
    [
        ("yolox", "PEOPLE_FLOW_MODEL", "yolox_ready"),
        ("yolox-crowdhuman", "PEOPLE_FLOW_CROWDHUMAN_MODEL", "crowdhuman_ready"),
    ],
)
def test_trained_detector_selection_health_and_missing_weights(
    client, video, monkeypatch, tmp_path, detector, environment, health_key
):
    weights = tmp_path / "model.onnx"
    weights.touch()
    monkeypatch.setenv(environment, str(weights))
    health = client.get(f"{api.BASE_PATH}/health").json()
    assert health[health_key] is True
    assert health["detectors"] == ["yolox", "yolox-crowdhuman"]
    seen = []

    def create(name, path, confidence):
        seen.append((name, path, confidence))
        return MovingPerson()

    monkeypatch.setattr(api, "make_detector", create)
    assert upload(client, video, detector=detector).status_code == 200
    assert seen == [(detector, weights, 0.35)]

    def missing(*_):
        raise FileNotFoundError()

    monkeypatch.setattr(api, "make_detector", missing)
    response = upload(client, video, detector=detector)
    assert response.status_code == 503
    assert f"setup --detector {detector}" in response.json()["detail"]


@pytest.mark.parametrize("detector", ["ssdlite", "yolox-m"])
def test_removed_detectors_are_rejected_by_api(client, video, detector):
    response = upload(client, video, detector=detector)
    assert response.status_code == 400
    assert response.json()["detail"] == "Unknown detector"
