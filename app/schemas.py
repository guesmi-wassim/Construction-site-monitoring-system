from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SiteCreate(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    address: str | None = Field(default=None, max_length=300)
    description: str | None = None


class SiteRead(SiteCreate):
    id: int
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class ZoneCreate(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    polygon: list[list[float]] = Field(min_length=3)

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) < 3:
            raise ValueError("A zone polygon needs at least three points.")
        clean_points: list[list[float]] = []
        for point in value:
            if len(point) != 2:
                raise ValueError("Each polygon point must contain exactly [x, y].")
            x, y = float(point[0]), float(point[1])
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Polygon coordinates must be normalized between 0 and 1.")
            clean_points.append([x, y])
        return clean_points


class ZoneRead(ZoneCreate):
    id: int
    site_id: int
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class MediaRead(BaseModel):
    id: int
    site_id: int
    original_name: str
    media_type: str
    content_type: str
    size_bytes: int
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class AnalysisCreated(BaseModel):
    id: int
    media_id: int
    analysis_type: str
    status: str
    message: str


class AnalysisRead(BaseModel):
    id: int
    media_id: int
    analysis_type: str
    status: str
    progress: int
    error_message: str | None
    summary: dict | None
    annotated_path: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    model_config = ConfigDict(from_attributes=True)


class ActivityRead(BaseModel):
    id: int
    analysis_id: int
    zone_id: int
    status: str
    confidence: float
    evidence: dict
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class ReportGenerateRequest(BaseModel):
    analysis_id: int


class ReportRead(BaseModel):
    id: int
    analysis_id: int
    provider: str
    model_name: str
    title: str
    content: str
    result_json: dict
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class HealthRead(BaseModel):
    status: Literal["ok"]
    database: str
    yolo_enabled: bool
    gemini_enabled: bool
    groq_enabled: bool


class DetectionRead(BaseModel):
    id: int
    analysis_id: int
    zone_id: int | None
    tracked_object_id: int | None
    video_frame_id: int | None
    frame_number: int | None
    timestamp_seconds: float | None
    class_id: int
    class_name: str
    confidence: float
    bbox: list[float]
    model_config = ConfigDict(from_attributes=True)


class TrackRead(BaseModel):
    id: int
    tracker_id: int
    class_name: str
    first_seen_seconds: float
    last_seen_seconds: float
    max_speed_px_s: float
    model_config = ConfigDict(from_attributes=True)
