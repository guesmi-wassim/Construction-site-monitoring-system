from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "Construction Site Monitoring API"
    app_env: str = "development"
    api_prefix: str = "/api/v1"
    database_url: str = "sqlite:///./construction.db"

    storage_dir: str = "storage"
    max_upload_size_mb: int = 500
    allowed_image_extensions: str = ".jpg,.jpeg,.png,.webp"
    allowed_video_extensions: str = ".mp4,.mov,.avi,.mkv"

    yolo_enabled: bool = True
    yolo_model: str = "yolo26m.pt"
    yolo_confidence: float = 0.25
    yolo_image_size: int = 640
    yolo_device: str = ""
    tracker_name: str = "bytetrack.yaml"
    frame_skip: int = 2
    max_video_frames: int = 5000
    max_video_seconds: int = 900
    observation_interval_seconds: float = Field(default=0.3, gt=0)
    track_min_hits: int = Field(default=3, ge=1)
    track_stability_window: int = Field(default=10, ge=1)
    track_min_stability: float = Field(default=0.5, ge=0.0, le=1.0)
    bbox_smoothing_alpha: float = Field(default=0.35, gt=0.0, le=1.0)
    track_lost_timeout_seconds: float = Field(default=1.5, gt=0)

    min_movement_px_per_second: float = 8.0
    activity_inactive_threshold: float = Field(default=4.0, ge=0.0)
    activity_active_duration_seconds: float = Field(default=1.0, gt=0)
    activity_inactive_duration_seconds: float = Field(default=3.0, gt=0)
    min_video_observations: int = 5
    min_video_duration_seconds: float = 5.0

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"

    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @property
    def storage_path(self) -> Path:
        path = Path(self.storage_dir)
        return path if path.is_absolute() else PROJECT_DIR / path

    @property
    def upload_path(self) -> Path:
        return self.storage_path / "uploads"

    @property
    def processed_path(self) -> Path:
        return self.storage_path / "processed"

    @property
    def crops_path(self) -> Path:
        return self.storage_path / "crops"

    @property
    def reports_path(self) -> Path:
        return self.storage_path / "reports"

    @property
    def image_extensions(self) -> set[str]:
        return {item.strip().lower() for item in self.allowed_image_extensions.split(",") if item.strip()}

    @property
    def video_extensions(self) -> set[str]:
        return {item.strip().lower() for item in self.allowed_video_extensions.split(",") if item.strip()}

    def prepare_storage(self) -> None:
        for folder in (self.upload_path, self.processed_path, self.crops_path, self.reports_path):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
