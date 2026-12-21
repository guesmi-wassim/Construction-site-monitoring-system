from app.services.tracking import TrackManager, smooth_bbox


def make_detection(tracker_id: int, bbox: list[float]) -> dict:
    return {
        "tracker_id": tracker_id,
        "class_name": "person",
        "bbox": bbox,
    }


def test_track_is_confirmed_from_rolling_hits_and_survives_short_gap():
    manager = TrackManager(
        min_hits=3,
        stability_window=4,
        min_stability=0.5,
        smoothing_alpha=0.35,
        lost_timeout_seconds=1.0,
    )
    initial_bbox = [0.0, 0.0, 10.0, 10.0]

    first = manager.update([make_detection(7, initial_bbox)], 0.0)[0]
    assert first is not None
    first_confirmed = first.confirmed
    second = manager.update([make_detection(7, initial_bbox)], 0.1)[0]
    assert second is not None
    second_confirmed = second.confirmed
    third = manager.update([make_detection(7, initial_bbox)], 0.2)[0]
    assert third is not None
    third_confirmed = third.confirmed

    assert first_confirmed is False
    assert second_confirmed is False
    assert third_confirmed is True
    assert len({first.instance_id, second.instance_id, third.instance_id}) == 1

    manager.update([], 0.3)
    retained = manager.states[0]
    assert retained.missed_frames == 1
    assert retained.stability_score == 0.75

    resumed = manager.update([make_detection(7, initial_bbox)], 0.4)[0]
    assert resumed is retained
    assert resumed.missed_frames == 0


def test_expired_tracker_id_starts_a_new_instance():
    manager = TrackManager(
        min_hits=1,
        stability_window=3,
        min_stability=0.5,
        smoothing_alpha=0.35,
        lost_timeout_seconds=0.5,
    )
    detection = make_detection(4, [0.0, 0.0, 10.0, 10.0])

    first = manager.update([detection], 0.0)[0]
    second = manager.update([detection], 1.0)[0]

    assert first is not None
    assert second is not None
    assert second.instance_id != first.instance_id


def test_bbox_smoothing_uses_per_track_ema():
    assert smooth_bbox([0.0, 0.0, 10.0, 10.0], [10.0, 10.0, 20.0, 20.0], 0.35) == [
        3.5,
        3.5,
        13.5,
        13.5,
    ]
