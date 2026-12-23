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
        return client.post("/analyze", files={"file": ("video.avi", stream)}, data=data)


def test_api_real_video_and_download_allowlist(client, video):
    response = upload(client, video, line_y=0.5)
    assert response.status_code == 200
    body = response.json()
    assert body["counts"]["down"] == 1
    for name, url in body["files"].items():
        result = client.get(url)
        assert result.status_code == 200
        assert result.content
    assert client.get(f"/results/{body['result_id']}/input.video").status_code == 404
    assert client.get("/results/not-a-uuid/report.json").status_code == 404
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/example").status_code == 200


@pytest.mark.parametrize(
    "data", [{"detector": "other"}, {"line_y": 0}, {"confidence": 2}, {"max_frames": 0}]
)
def test_api_invalid_parameters(client, video, data):
    assert upload(client, video, **data).status_code == 400


def test_api_empty_invalid_oversized_and_missing_model(client, video, monkeypatch):
    assert client.post("/analyze", files={"file": ("empty", b"")}).status_code == 400
    assert client.post("/analyze", files={"file": ("bad", b"not video")}).status_code == 422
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
    response = client.get("/")
    assert response.status_code == 200
    assert '<div id="root"></div>' in response.text
    assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', response.text)
    assert assets
    for url in assets:
        asset = client.get(url)
        assert asset.status_code == 200
        assert asset.content
    assert client.get("/fonts/InterVariable.ttf").status_code == 200


def test_missing_web_build_has_actionable_error(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "WEB_APP", tmp_path)
    response = client.get("/")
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
