from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Site(Base):
    __tablename__ = "sites"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    address: Mapped[str | None] = mapped_column(String(300), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    zones: Mapped[list["Zone"]] = relationship(back_populates="site", cascade="all, delete-orphan")
    media: Mapped[list["Media"]] = relationship(back_populates="site", cascade="all, delete-orphan")


class Zone(Base):
    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    site_id: Mapped[int] = mapped_column(ForeignKey("sites.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    # Polygon points use normalized coordinates: x and y are between 0 and 1.
    polygon: Mapped[list] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    site: Mapped[Site] = relationship(back_populates="zones")
    activities: Mapped[list["ActivityAnalysis"]] = relationship(back_populates="zone")


class Media(Base):
    __tablename__ = "media"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    site_id: Mapped[int] = mapped_column(ForeignKey("sites.id", ondelete="CASCADE"), index=True)
    original_name: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(500), nullable=False)
    media_type: Mapped[str] = mapped_column(String(20), nullable=False)  # image or video
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    site: Mapped[Site] = relationship(back_populates="media")
    analyses: Mapped[list["Analysis"]] = relationship(back_populates="media", cascade="all, delete-orphan")


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    media_id: Mapped[int] = mapped_column(ForeignKey("media.id", ondelete="CASCADE"), index=True)
    analysis_type: Mapped[str] = mapped_column(String(20), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="QUEUED", index=True, nullable=False)
    progress: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    annotated_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    media: Mapped[Media] = relationship(back_populates="analyses")
    frames: Mapped[list["VideoFrame"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    detections: Mapped[list["Detection"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    tracks: Mapped[list["TrackedObject"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    activities: Mapped[list["ActivityAnalysis"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    vlm_results: Mapped[list["VLMAnalysis"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    crops: Mapped[list["CropImage"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    reports: Mapped[list["MonitoringReport"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")


class VideoFrame(Base):
    __tablename__ = "video_frames"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="frames")
    detections: Mapped[list["Detection"]] = relationship(back_populates="video_frame", cascade="all, delete-orphan")


class TrackedObject(Base):
    __tablename__ = "tracked_objects"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    tracker_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(100), nullable=False)
    first_seen_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    last_seen_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    max_speed_px_s: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="tracks")
    observations: Mapped[list["TrackObservation"]] = relationship(back_populates="track", cascade="all, delete-orphan")


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    zone_id: Mapped[int | None] = mapped_column(ForeignKey("zones.id", ondelete="SET NULL"), nullable=True, index=True)
    tracked_object_id: Mapped[int | None] = mapped_column(ForeignKey("tracked_objects.id", ondelete="SET NULL"), nullable=True, index=True)
    video_frame_id: Mapped[int | None] = mapped_column(ForeignKey("video_frames.id", ondelete="CASCADE"), nullable=True, index=True)
    frame_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    class_name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    # Bounding box is normalized [x1, y1, x2, y2], each coordinate in [0, 1].
    bbox: Mapped[list] = mapped_column(JSON, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="detections")
    video_frame: Mapped[VideoFrame | None] = relationship(back_populates="detections")


class TrackObservation(Base):
    __tablename__ = "track_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    track_id: Mapped[int] = mapped_column(ForeignKey("tracked_objects.id", ondelete="CASCADE"), index=True)
    video_frame_id: Mapped[int | None] = mapped_column(ForeignKey("video_frames.id", ondelete="CASCADE"), nullable=True, index=True)
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    center_x: Mapped[float] = mapped_column(Float, nullable=False)
    center_y: Mapped[float] = mapped_column(Float, nullable=False)
    bbox: Mapped[list] = mapped_column(JSON, nullable=False)
    speed_px_s: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    track: Mapped[TrackedObject] = relationship(back_populates="observations")


class CropImage(Base):
    __tablename__ = "crop_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    zone_id: Mapped[int | None] = mapped_column(ForeignKey("zones.id", ondelete="SET NULL"), nullable=True)
    detection_id: Mapped[int | None] = mapped_column(ForeignKey("detections.id", ondelete="SET NULL"), nullable=True)
    stored_path: Mapped[str] = mapped_column(String(500), nullable=False)
    crop_type: Mapped[str] = mapped_column(String(30), default="zone", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="crops")


class VLMAnalysis(Base):
    __tablename__ = "vlm_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    zone_id: Mapped[int | None] = mapped_column(ForeignKey("zones.id", ondelete="SET NULL"), nullable=True)
    crop_id: Mapped[int | None] = mapped_column(ForeignKey("crop_images.id", ondelete="SET NULL"), nullable=True)
    provider: Mapped[str] = mapped_column(String(30), default="gemini", nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="vlm_results")


class ActivityAnalysis(Base):
    __tablename__ = "activity_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    zone_id: Mapped[int] = mapped_column(ForeignKey("zones.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    evidence: Mapped[dict] = mapped_column(JSON, nullable=False)
    window_start_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    window_end_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="activities")
    zone: Mapped[Zone] = relationship(back_populates="activities")


class MonitoringReport(Base):
    __tablename__ = "monitoring_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str] = mapped_column(String(30), nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    result_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    analysis: Mapped[Analysis] = relationship(back_populates="reports")
