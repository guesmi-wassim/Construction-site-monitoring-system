import cv2
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models import (
    ActivityAnalysis,
    Analysis,
    Detection,
    Media,
    Site,
    TrackObservation,
    TrackedObject,
    VideoFrame,
    Zone,
)
from app.services.files import relative_storage_path
from app.services import pipeline


class MovingFakeDetector:
    def __init__(self, on_frame=None):
        self.calls = 0
        self.on_frame = on_frame

    def track(self, frame):
        x1 = 5.0 + self.calls * 4.0
        self.calls += 1
        if self.on_frame is not None:
            self.on_frame(self.calls)
        return [
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.95,
                "bbox": [x1, 20.0, x1 + 20.0, 70.0],
                "tracker_id": 7,
            }
        ]


def test_video_pipeline_tracks_movement_and_classifies_active(monkeypatch):
    test_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(test_engine)
    TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    monkeypatch.setattr(pipeline, "SessionLocal", TestSession)
    monkeypatch.setattr(pipeline.settings, "frame_skip", 2)
    monkeypatch.setattr(pipeline.settings, "track_min_hits", 3)
    monkeypatch.setattr(pipeline.settings, "track_stability_window", 10)
    monkeypatch.setattr(pipeline.settings, "track_min_stability", 0.5)
    monkeypatch.setattr(pipeline.settings, "bbox_smoothing_alpha", 0.35)
    monkeypatch.setattr(pipeline.settings, "track_lost_timeout_seconds", 1.5)
    monkeypatch.setattr(pipeline.settings, "observation_interval_seconds", 0.3)
    monkeypatch.setattr(pipeline.settings, "min_video_observations", 5)
    monkeypatch.setattr(pipeline.settings, "min_video_duration_seconds", 0.4)
    monkeypatch.setattr(pipeline.settings, "min_movement_px_per_second", 8.0)
    monkeypatch.setattr(pipeline.settings, "activity_inactive_threshold", 4.0)
    monkeypatch.setattr(pipeline.settings, "activity_active_duration_seconds", 0.2)
    monkeypatch.setattr(pipeline.settings, "activity_inactive_duration_seconds", 3.0)

    video_path = pipeline.settings.upload_path / "pipeline_test_video.mp4"
    annotated_path = pipeline.settings.processed_path / "analysis_1_annotated.mp4"
    crop_path = pipeline.settings.crops_path / "analysis_1_zone_1.jpg"
    report_path = pipeline.settings.reports_path / "analysis_1_report.json"

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (100, 80))
    assert writer.isOpened(), "VideoWriter is not available in this test environment."
    for index in range(51):
        frame = np.full((80, 100, 3), 150, dtype=np.uint8)
        cv2.putText(frame, str(index), (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        writer.write(frame)
    writer.release()

    try:
        with TestSession() as db:
            site = Site(name="Video Pipeline Test Site")
            db.add(site)
            db.flush()
            zone = Zone(site_id=site.id, name="Full Frame", polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])
            db.add(zone)
            db.flush()
            media = Media(
                site_id=site.id,
                original_name="pipeline_test_video.mp4",
                stored_path=relative_storage_path(video_path),
                media_type="video",
                content_type="video/mp4",
                size_bytes=video_path.stat().st_size,
            )
            db.add(media)
            db.flush()
            analysis = Analysis(media_id=media.id, analysis_type="video", status="QUEUED")
            db.add(analysis)
            db.commit()
            analysis_id = analysis.id

        class FailingDetector:
            def track(self, frame):
                raise RuntimeError("simulated detector failure")

        monkeypatch.setattr(pipeline, "ObjectDetector", FailingDetector)
        pipeline.run_analysis_task(analysis_id)

        with TestSession() as db:
            failed = db.get(Analysis, analysis_id)
            assert failed is not None
            assert failed.status == "FAILED"
            assert failed.error_message == "simulated detector failure"
            failed.status = "QUEUED"
            failed.error_message = None
            failed.finished_at = None
            db.commit()

        persisted_counts: list[int] = []

        def verify_batch_visibility(call_count: int) -> None:
            with TestSession() as observer:
                persisted_counts.append(
                    observer.query(VideoFrame)
                    .filter_by(analysis_id=analysis_id)
                    .count()
                )
            expected = max(0, ((call_count - 1) // pipeline.VIDEO_PERSIST_BATCH_SIZE) * pipeline.VIDEO_PERSIST_BATCH_SIZE)
            assert persisted_counts[-1] == expected

        monkeypatch.setattr(
            pipeline,
            "ObjectDetector",
            lambda: MovingFakeDetector(on_frame=verify_batch_visibility),
        )
        pipeline.run_analysis_task(analysis_id)

        assert persisted_counts == [0] * 25 + [25]
        with TestSession() as db:
            result = db.get(Analysis, analysis_id)
            assert result is not None
            assert result.status == "COMPLETED", result.error_message
            assert result.summary["unique_tracks"] == 1
            assert result.summary["unique_worker_tracks"] == 1
            activity_events = [
                event
                for event in result.summary["events"]
                if event["type"] == "zone_activity_changed"
            ]
            assert activity_events
            assert activity_events[0]["zone_name"] == "Full Frame"
            assert activity_events[0]["status"] == "ACTIVE"
            assert db.query(TrackedObject).filter_by(analysis_id=analysis_id).count() == 1
            frames = db.query(VideoFrame).filter_by(analysis_id=analysis_id).all()
            detections = db.query(Detection).filter_by(analysis_id=analysis_id).all()
            observations = db.query(TrackObservation).order_by(TrackObservation.frame_number).all()
            assert len(frames) == 26
            assert len(detections) == 26
            assert all(detection.video_frame_id is not None for detection in detections)
            assert all(detection.tracked_object_id is not None for detection in detections)
            assert len(observations) == 6
            assert [observation.frame_number for observation in observations] == [4, 12, 20, 28, 36, 44]
            assert all(observation.video_frame_id is not None for observation in observations)
            activity = db.query(ActivityAnalysis).filter_by(analysis_id=analysis_id).one()
            assert activity.status == "ACTIVE"
    finally:
        video_path.unlink(missing_ok=True)
        annotated_path.unlink(missing_ok=True)
        crop_path.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)
        test_engine.dispose()
