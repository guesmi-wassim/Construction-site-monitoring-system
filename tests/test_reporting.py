from app.services.reporting import _local_report


def test_local_report_summarizes_tracks_zone_transitions_and_limitations():
    report = _local_report(
        {
            "activities": [],
            "pipeline_summary": {
                "unique_worker_tracks": 2,
                "unique_tracks": 3,
                "max_workers_in_frame": 2,
                "average_workers_per_frame": 1.25,
                "detected_classes": {"person": 12, "truck": 2},
                "events": [
                    {
                        "type": "zone_activity_changed",
                        "timestamp_seconds": 4.2,
                        "zone_name": "North Gate",
                        "status": "ACTIVE",
                    }
                ],
            },
        }
    )

    assert any("2 confirmed worker tracks" in item for item in report.observations)
    assert any("North Gate" in item and "ACTIVE" in item for item in report.observations)
    assert any("not guaranteed headcounts" in item for item in report.limitations)
    assert any("Helmet compliance is not inferred" in item for item in report.limitations)
