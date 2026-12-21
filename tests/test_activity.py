from app.services.activity import ZoneActivityMonitor, classify_zone_activity


def classify(**overrides):
    data = {
        "analysis_type": "video",
        "sample_count": 10,
        "duration_seconds": 12.0,
        "worker_count": 0,
        "machinery_count": 0,
        "moving_worker_count": 0,
        "moving_machinery_count": 0,
        "minimum_observations": 5,
        "minimum_duration_seconds": 5.0,
    }
    data.update(overrides)
    return classify_zone_activity(**data)


def test_single_image_is_unknown():
    result = classify(analysis_type="image", sample_count=1, duration_seconds=0)
    assert result["status"] == "UNKNOWN"


def test_short_video_is_unknown():
    result = classify(sample_count=2, duration_seconds=1)
    assert result["status"] == "UNKNOWN"


def test_moving_worker_is_active():
    result = classify(worker_count=8, moving_worker_count=3)
    assert result["status"] == "ACTIVE"
    assert result["confidence"] > 0


def test_no_relevant_objects_over_sufficient_window_is_inactive():
    result = classify()
    assert result["status"] == "INACTIVE"


def test_stationary_worker_is_unknown_not_inactive():
    result = classify(worker_count=10)
    assert result["status"] == "UNKNOWN"


def test_activity_monitor_requires_sustained_movement_and_records_transitions_once():
    monitor = ZoneActivityMonitor(
        [3],
        active_threshold=8.0,
        inactive_threshold=4.0,
        active_duration_seconds=0.2,
        inactive_duration_seconds=0.2,
        minimum_observations=3,
        minimum_duration_seconds=0.2,
    )

    events = []
    for timestamp in (0.0, 0.1, 0.2):
        events.extend(monitor.update(timestamp, {3: 10.0}))
    assert [event["status"] for event in events] == ["ACTIVE"]

    assert monitor.update(0.3, {3: 5.0}) == []
    assert monitor.result(
        3,
        worker_detections=1,
        machinery_detections=0,
        moving_workers=1,
        moving_machinery=0,
    )["status"] == "ACTIVE"


def test_activity_monitor_waits_for_sustained_low_movement_before_inactive():
    monitor = ZoneActivityMonitor(
        [1],
        active_threshold=8.0,
        inactive_threshold=4.0,
        active_duration_seconds=0.2,
        inactive_duration_seconds=0.5,
        minimum_observations=3,
        minimum_duration_seconds=0.2,
    )

    for timestamp in (0.0, 0.1, 0.2, 0.3, 0.4):
        monitor.update(timestamp, {1: 0.0})
    assert monitor.result(
        1,
        worker_detections=0,
        machinery_detections=0,
        moving_workers=0,
        moving_machinery=0,
    )["status"] == "UNKNOWN"

    transitions = monitor.update(0.5, {1: 0.0})
    assert transitions == [{
        "type": "zone_activity_changed",
        "zone_id": 1,
        "timestamp_seconds": 0.5,
        "previous_status": "UNKNOWN",
        "status": "INACTIVE",
    }]
