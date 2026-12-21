from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models import ActivityAnalysis, Analysis, CropImage, Detection, Media, MonitoringReport, Site, VLMAnalysis, VideoFrame, Zone
from app.services.files import relative_storage_path
from app.services import pipeline


class FakeDetector:
    def detect(self, frame):
        return [
            {
                "class_id": 0,
                "class_name": "person",
                "confidence": 0.95,
                "bbox": [10.0, 10.0, 50.0, 55.0],
                "tracker_id": None,
            }
        ]


def test_image_pipeline_persists_results(monkeypatch):
    test_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(test_engine)
    TestSession = sessionmaker(bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    monkeypatch.setattr(pipeline, "SessionLocal", TestSession)
    monkeypatch.setattr(pipeline, "ObjectDetector", FakeDetector)

    upload_path = pipeline.settings.upload_path / "pipeline_test_image.jpg"
    annotated_path = pipeline.settings.processed_path / "analysis_1_annotated.jpg"
    crop_path = pipeline.settings.crops_path / "analysis_1_zone_1.jpg"
    object_crop_path = pipeline.settings.crops_path / "analysis_1_detection_1.jpg"
    report_path = pipeline.settings.reports_path / "analysis_1_report.json"
    image = np.full((80, 100, 3), 200, dtype=np.uint8)
    assert cv2.imwrite(str(upload_path), image)

    try:
        with TestSession() as db:
            site = Site(name="Pipeline Test Site")
            db.add(site)
            db.flush()
            zone = Zone(site_id=site.id, name="Full Frame", polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])
            db.add(zone)
            db.flush()
            media = Media(
                site_id=site.id,
                original_name="pipeline_test_image.jpg",
                stored_path=relative_storage_path(upload_path),
                media_type="image",
                content_type="image/jpeg",
                size_bytes=upload_path.stat().st_size,
            )
            db.add(media)
            db.flush()
            analysis = Analysis(media_id=media.id, analysis_type="image", status="QUEUED")
            db.add(analysis)
            db.commit()
            analysis_id = analysis.id

        pipeline.run_analysis_task(analysis_id)

        with TestSession() as db:
            result = db.get(Analysis, analysis_id)
            assert result is not None
            assert result.status == "COMPLETED"
            assert result.progress == 100
            assert db.query(Detection).filter_by(analysis_id=analysis_id).count() == 1
            assert db.query(VideoFrame).filter_by(analysis_id=analysis_id).count() == 1
            assert db.query(CropImage).filter_by(analysis_id=analysis_id).count() == 2
            activity = db.query(ActivityAnalysis).filter_by(analysis_id=analysis_id).one()
            assert activity.status == "UNKNOWN"
            vlm = db.query(VLMAnalysis).filter_by(analysis_id=analysis_id).one()
            assert vlm.status == "disabled"
            assert db.query(MonitoringReport).filter_by(analysis_id=analysis_id).count() == 1
        assert annotated_path.exists()
        assert crop_path.exists()
        assert object_crop_path.exists()
        assert report_path.exists()
    finally:
        upload_path.unlink(missing_ok=True)
        annotated_path.unlink(missing_ok=True)
        crop_path.unlink(missing_ok=True)
        object_crop_path.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)
        test_engine.dispose()
