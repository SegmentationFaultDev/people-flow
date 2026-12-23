from people_flow.tracking import CentroidTracker, Detection


def detection(x, y=20):
    return Detection((x - 5, y - 10, x + 5, y + 10), 0.9)


def test_association_ignores_detection_order():
    tracker = CentroidTracker(30)
    assert tracker.update([detection(10), detection(100)]) == []
    tracks = tracker.update([detection(98), detection(12)])
    assert [track.track_id for track in tracks] == [2, 1]
    assert tracker.confirmed_tracks == 2
    assert tracker.update([]) == []
    assert tracker.active_ids == {1, 2}


def test_short_occlusion_keeps_id_without_drawing_predictions():
    tracker = CentroidTracker(20, max_age=2, min_hits=1)
    assert tracker.update([detection(10)])[0].track_id == 1
    tracker.update([detection(14)])
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    assert tracker.update([detection(24)])[0].track_id == 1
    assert tracker.confirmed_tracks == 1


def test_expired_or_distant_person_gets_new_id():
    tracker = CentroidTracker(10, max_age=1, min_hits=1)
    tracker.update([detection(10)])
    tracker.update([])
    tracker.update([])
    assert tracker.update([detection(10)])[0].track_id == 2
    assert tracker.update([detection(100)])[0].track_id == 3


def test_assignment_does_not_merge_two_people():
    tracker = CentroidTracker(30, min_hits=1)
    tracker.update([detection(10), detection(20)])
    tracks = tracker.update([detection(15)])
    assert len(tracks) == 1
    assert len(tracker.active_ids) == 2


def test_nearby_person_with_different_scale_does_not_take_an_old_id():
    tracker = CentroidTracker(100, min_hits=1)
    tracker.update([Detection((40, 40, 60, 80), 0.9)])
    tracks = tracker.update([Detection((10, 0, 90, 120), 0.9)])
    assert tracks[0].track_id == 2


def test_overlap_preserves_ids_for_two_people_moving_apart():
    tracker = CentroidTracker(100, min_hits=1)
    tracker.update([detection(10), detection(30)])
    tracker.update([detection(15), detection(25)])
    tracks = tracker.update([detection(20), detection(20)])
    assert {track.track_id for track in tracks} == {1, 2}
    tracks = tracker.update([detection(15), detection(25)])
    assert [track.track_id for track in tracks] == [2, 1]
