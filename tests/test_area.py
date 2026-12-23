import json
import math

import pytest

from people_flow.counting import AreaCounter
from people_flow.geometry import validate_region
from people_flow.pipeline import VideoConfig, process_video
from people_flow.tracking import Track

REGION = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))


def observe(counter, points):
    for frame, point in enumerate(points):
        tracks = (
            []
            if point is None
            else [Track(1, (point[0] - 5, point[1] - 20, point[0] + 5, point[1]), 0.9)]
        )
        counter.update(tracks, {1}, frame, 100, 10, width=100)


@pytest.mark.parametrize("region", [REGION, tuple(reversed(REGION))])
def test_enter_exit_and_orientation(region):
    counter = AreaCounter(region)
    observe(counter, [(10, 50)] * 2 + [(30, 50)] * 2 + [(90, 50)] * 2)
    assert counter.report()["counts"] == {"entered": 1, "exited": 1}
    assert [event.direction for event in counter.events] == ["enter", "exit"]
    assert counter.events[0].time_seconds == 0.3
    assert counter.report()["occupancy"] == {"current": 0, "maximum": 1}


def test_initial_inside_is_occupancy_not_an_entry():
    counter = AreaCounter(REGION)
    observe(counter, [(40, 50)] * 2)
    assert counter.counts == {"entered": 0, "exited": 0}
    assert counter.inside_ids == {1}
    counter.update([], {1}, 2, 100, 10, width=100)
    assert counter.report()["occupancy"] == {"current": 0, "maximum": 1}
    assert counter.events == []


def test_boundary_jitter_and_missing_frames():
    counter = AreaCounter(REGION)
    observe(counter, [(10, 50)] * 2 + [(21, 50), (25, 50), None, (25, 50)])
    assert counter.counts["entered"] == 0
    counter.update([Track(1, (20, 30, 30, 50), 0.9)], {1}, 6, 100, 10, width=100)
    assert counter.counts["entered"] == 1
    counter.update([Track(1, (14, 30, 24, 50), 0.9)], {1}, 7, 100, 10, width=100)
    assert counter.inside_ids == {1}
    assert counter.counts["exited"] == 0


def test_concave_region_is_not_its_bounding_rectangle():
    region = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.4), (0.4, 0.4), (0.4, 0.9), (0.1, 0.9))
    counter = AreaCounter(region)
    observe(counter, [(70, 70)] * 2 + [(30, 70)] * 2)
    assert counter.counts == {"entered": 1, "exited": 0}
    assert counter.inside_ids == {1}


def test_peak_and_retirement_do_not_invent_exits():
    counter = AreaCounter(REGION)
    tracks = [Track(i, (20 + i * 10, 30, 30 + i * 10, 50), 0.9) for i in (1, 2)]
    for frame in (0, 1):
        counter.update(tracks, {1, 2}, frame, 100, 10, width=100)
    assert counter.report()["occupancy"] == {"current": 2, "maximum": 2}
    counter.update(tracks[:1], {1}, 2, 100, 10, width=100)
    assert counter.inside_ids == {1}
    assert counter.counts["exited"] == 0


@pytest.mark.parametrize(
    "region",
    [
        None,
        [],
        [[0, 0], [1, 1]],
        [[0, 0], [1, 0], [1, 0]],
        [[0, 0], [0.5, 0], [1, 0]],
        [[0, 0], [2, 0], [1, 1]],
        [[False, 0], [1, 0], [1, 1]],
        [[0, 0], [1, 0], [1, float("nan")]],
        [[0, 0], [0.02, 0.02], [0, 0.02], [0.02, 0], [0.03, 0.01]],
        [[0, 0], [1, 0], [1, 1], [0.5, 0], [0, 1]],
    ],
)
def test_invalid_regions(region):
    with pytest.raises(ValueError):
        validate_region(region)


def test_vertex_limit():
    circle = [
        (0.5 + 0.4 * math.cos(i * 2 * math.pi / 32), 0.5 + 0.4 * math.sin(i * 2 * math.pi / 32))
        for i in range(32)
    ]
    assert len(validate_region(circle)) == 32
    with pytest.raises(ValueError):
        validate_region(circle + [(0.5, 0.5)])


def test_area_video_report(video, tmp_path):
    from test_pipeline_api import MovingPerson

    region = [[0.3, 0.4], [0.7, 0.4], [0.7, 0.65], [0.3, 0.65]]
    output = tmp_path / "area"
    report = process_video(video, output, MovingPerson(), VideoConfig(region=region))
    assert report["mode"] == "area"
    assert report["region"] == region
    assert report["counts"] == {"entered": 1, "exited": 1}
    assert report["occupancy"] == {"current": 0, "maximum": 1}
    assert json.loads((output / "report.json").read_text()) == report
