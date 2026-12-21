from typing import Any

import numpy as np

from app.config import settings


class ObjectDetector:
    """Small wrapper around Ultralytics YOLO.

    One detector instance is created per analysis so ByteTrack state is never
    accidentally shared between two unrelated videos.
    """

    def __init__(self) -> None:
        if not settings.yolo_enabled:
            raise RuntimeError("YOLO is disabled. Set YOLO_ENABLED=true in .env.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Run: pip install ultralytics") from exc
        self.model = YOLO(settings.yolo_model)

    def _predict(self, frame: np.ndarray, tracking: bool) -> list[dict[str, Any]]:
        options: dict[str, Any] = {
            "conf": settings.yolo_confidence,
            "imgsz": settings.yolo_image_size,
            "verbose": False,
        }
        if settings.yolo_device.strip():
            options["device"] = settings.yolo_device.strip()

        if tracking:
            results = self.model.track(
                frame,
                persist=True,
                tracker=settings.tracker_name,
                **options,
            )
        else:
            results = self.model.predict(frame, **options)

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().tolist()
        classes = boxes.cls.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        track_ids = boxes.id.int().cpu().tolist() if tracking and boxes.id is not None else [None] * len(xyxy)
        names = result.names

        detections: list[dict[str, Any]] = []
        for coords, class_id, confidence, tracker_id in zip(xyxy, classes, confidences, track_ids):
            class_index = int(class_id)
            class_name = names.get(class_index, str(class_index)) if isinstance(names, dict) else names[class_index]
            x1, y1, x2, y2 = [float(value) for value in coords]
            detections.append(
                {
                    "class_id": class_index,
                    "class_name": str(class_name),
                    "confidence": float(confidence),
                    "bbox": [x1, y1, x2, y2],
                    "tracker_id": int(tracker_id) if tracker_id is not None else None,
                }
            )
        return detections

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        return self._predict(frame, tracking=False)

    def track(self, frame: np.ndarray) -> list[dict[str, Any]]:
        return self._predict(frame, tracking=True)
