import pytest

from people_flow.counting import LineCounter
from people_flow.tracking import Track


def observe(counter, ys):
    for frame, y in enumerate(ys):
        tracks = [] if y is None else [Track(1, (10, y - 20, 30, y), 0.9)]
        counter.update(tracks, {1}, frame, 100, 10)


@pytest.mark.parametrize(
    ("ys", "expected"),
    [
        ([30, 30, 70, 70], {"up": 0, "down": 1}),
        ([70, 70, 30, 30], {"up": 1, "down": 0}),
        ([30, 30, 70, 70, 30, 30], {"up": 1, "down": 1}),
        ([50, 50, 70, 70], {"up": 0, "down": 0}),
        ([30, 30, 49, 51, 49, 51], {"up": 0, "down": 0}),
        ([30, 30, 70, None, 70], {"up": 0, "down": 0}),
        ([30, 30, 70, None, 70, 70], {"up": 0, "down": 1}),
    ],
)
def test_direction_initialization_jitter_and_missing_frames(ys, expected):
    counter = LineCounter()
    observe(counter, ys)
    assert counter.counts == expected
    assert len(counter.events) == sum(expected.values())
    if counter.events:
        event = counter.report()["events"][0]
        assert event["track_id"] == 1
        assert event["time_seconds"] == event["frame"] / 10


def test_retired_track_does_not_cause_a_crossing():
    counter = LineCounter()
    observe(counter, [30, 30])
    counter.update([], set(), 2, 100, 10)
    counter.update([Track(1, (10, 50, 30, 70), 0.9)], {1}, 3, 100, 10)
    counter.update([Track(1, (10, 50, 30, 70), 0.9)], {1}, 4, 100, 10)
    assert counter.events == []


@pytest.mark.parametrize("line,band", [(0, 0), (1, 0), (0.5, 0.5), (0.5, -0.1)])
def test_invalid_line(line, band):
    with pytest.raises(ValueError):
        LineCounter(line, band)
