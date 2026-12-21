import json
import logging
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.models import (
    ActivityAnalysis,
    Analysis,
    CropImage,
    Detection,
    Media,
    MonitoringReport,
    TrackObservation,
    TrackedObject,
    VLMAnalysis,
    VideoFrame,
    Zone,
)
from app.services.activity import (
    ZoneActivityMonitor,
    classify_zone_activity,
    is_machinery,
    is_worker,
    new_zone_counters,
)
from app.services.detector import ObjectDetector
from app.services.files import absolute_storage_path, relative_storage_path
from app.services.geometry import crop_bbox, crop_polygon, point_in_polygon, polygon_to_pixels, save_image
from app.services.reporting import generate_report
from app.services.tracking import TrackManager, TrackState
from app.services.vlm import analyze_image


VIDEO_PERSIST_BATCH_SIZE = 25

logger = logging.getLogger(__name__)
_analysis_lock = Lock()


def _normalise_bbox(bbox: list[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = bbox
    return [
        round(max(0.0, min(1.0, x1 / width)), 6),
        round(max(0.0, min(1.0, y1 / height)), 6),
        round(max(0.0, min(1.0, x2 / width)), 6),
        round(max(0.0, min(1.0, y2 / height)), 6),
    ]


def _find_zone(detection: dict, zones: list[Zone], width: int, height: int) -> Zone | None:
    x1, y1, x2, y2 = detection["bbox"]
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    for zone in zones:
        if point_in_polygon(center, zone.polygon, width, height):
            return zone
    return None


def _draw_zones(frame: np.ndarray, zones: list[Zone]) -> np.ndarray:
    display = frame.copy()
    height, width = display.shape[:2]
    for zone in zones:
        points = polygon_to_pixels(zone.polygon, width, height)
        cv2.polylines(display, [points], True, (255, 0, 255), 2)
        x, y = points[0]
        cv2.putText(display, zone.name, (int(x), max(20, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return display


def _draw_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    display = frame
    for item in detections:
        x1, y1, x2, y2 = [int(value) for value in item["bbox"]]
        label = f"{item['class_name']} {item['confidence']:.2f}"
        if item.get("tracker_id") is not None:
            label += f" ID:{item['tracker_id']}"
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(display, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
    return display


def _make_crop_records(
    db: Session,
    analysis_id: int,
    zones: list[Zone],
    frame: np.ndarray,
    saved_crops: dict[int, tuple[Path, bytes, CropImage]],
) -> None:
    for zone in zones:
        if zone.id in saved_crops:
            continue
        try:
            crop = crop_polygon(frame, zone.polygon)
            path = settings.crops_path / f"analysis_{analysis_id}_zone_{zone.id}.jpg"
            ok, encoded = cv2.imencode(".jpg", crop)
            if not ok:
                continue
            save_image(crop, path)
        except (ValueError, OSError, cv2.error) as exc:
            logger.warning("Could not create crop for zone %s: %s", zone.id, exc)
            continue
        crop_record = CropImage(
            analysis_id=analysis_id,
            zone_id=zone.id,
            stored_path=relative_storage_path(path),
            crop_type="zone",
        )
        db.add(crop_record)
        saved_crops[zone.id] = (path, encoded.tobytes(), crop_record)


def _record_vlm_results(
    db: Session,
    analysis_id: int,
    zones: list[Zone],
    saved_crops: dict[int, tuple[Path, bytes, CropImage]],
) -> list[dict[str, Any]]:
    output = []
    for zone in zones:
        crop_data = saved_crops.get(zone.id)
        if crop_data is None:
            result = {"status": "skipped", "description": None, "result": None, "error": "No valid crop was created."}
            crop_id = None
        else:
            _, image_bytes, crop_record = crop_data
            crop_id = crop_record.id
            result = analyze_image(image_bytes, zone.name)

        row = VLMAnalysis(
            analysis_id=analysis_id,
            zone_id=zone.id,
            crop_id=crop_id,
            provider="gemini",
            model_name=settings.gemini_model,
            status=result["status"],
            description=result["description"],
            result_json=result["result"],
            error_message=result["error"],
        )
        db.add(row)
        output.append({"zone_id": zone.id, "zone_name": zone.name, "status": result["status"], "description": result["description"]})
    db.commit()
    return output


def _add_detection(
    db: Session,
    analysis_id: int,
    detection: dict,
    zone_id: int | None,
    frame_number: int | None,
    timestamp_seconds: float | None,
    width: int,
    height: int,
    tracked_object_id: int | None = None,
    video_frame_id: int | None = None,
) -> Detection:
    row = Detection(
        analysis_id=analysis_id,
        zone_id=zone_id,
        tracked_object_id=tracked_object_id,
        video_frame_id=video_frame_id,
        frame_number=frame_number,
        timestamp_seconds=timestamp_seconds,
        class_id=detection["class_id"],
        class_name=detection["class_name"],
        confidence=detection["confidence"],
        bbox=_normalise_bbox(detection["bbox"], width, height),
    )
    db.add(row)
    return row


def _process_image(
    db: Session,
    analysis: Analysis,
    media: Media,
    zones: list[Zone],
    detector: ObjectDetector,
) -> tuple[dict, str, dict[int, tuple[Path, bytes, CropImage]]]:
    image_path = absolute_storage_path(media.stored_path)
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError("OpenCV could not decode the uploaded image.")

    height, width = frame.shape[:2]
    frame_row = VideoFrame(analysis_id=analysis.id, frame_number=0, timestamp_seconds=0.0, width=width, height=height)

    counters = {zone.id: new_zone_counters() for zone in zones}
    for zone in zones:
        counters[zone.id]["sample_count"] = 1
        counters[zone.id]["first_timestamp"] = 0.0
        counters[zone.id]["last_timestamp"] = 0.0

    detections = detector.detect(frame)
    db.add(frame_row)
    db.flush()
    detection_rows: list[tuple[Detection, dict, Zone | None]] = []
    for item in detections:
        zone = _find_zone(item, zones, width, height)
        detection_row = _add_detection(db, analysis.id, item, zone.id if zone else None, 0, 0.0, width, height, video_frame_id=frame_row.id)
        detection_rows.append((detection_row, item, zone))
        if zone:
            counter = counters[zone.id]
            name = item["class_name"].lower()
            counter["detections"][name] += 1
            if is_worker(name):
                counter["worker_count"] += 1
            if is_machinery(name):
                counter["machinery_count"] += 1

    db.flush()
    for detection_row, item, zone in detection_rows:
        if not (is_worker(item["class_name"]) or is_machinery(item["class_name"])):
            continue
        try:
            object_crop = crop_bbox(frame, item["bbox"])
            object_path = settings.crops_path / f"analysis_{analysis.id}_detection_{detection_row.id}.jpg"
            save_image(object_crop, object_path)
        except (ValueError, OSError, cv2.error) as exc:
            logger.warning("Could not create object crop for detection %s: %s", detection_row.id, exc)
            continue
        db.add(CropImage(
            analysis_id=analysis.id,
            zone_id=zone.id if zone else None,
            detection_id=detection_row.id,
            stored_path=relative_storage_path(object_path),
            crop_type="object",
        ))

    saved_crops: dict[int, tuple[Path, bytes, CropImage]] = {}
    _make_crop_records(db, analysis.id, zones, frame, saved_crops)

    output_frame = _draw_zones(frame, zones)
    output_frame = _draw_detections(output_frame, detections)
    output_path = settings.processed_path / f"analysis_{analysis.id}_annotated.jpg"
    save_image(output_frame, output_path)

    activity_items = []
    for zone in zones:
        counter = counters[zone.id]
        result = classify_zone_activity(
            analysis_type="image",
            sample_count=counter["sample_count"],
            duration_seconds=0.0,
            worker_count=counter["worker_count"],
            machinery_count=counter["machinery_count"],
            moving_worker_count=0,
            moving_machinery_count=0,
            minimum_observations=settings.min_video_observations,
            minimum_duration_seconds=settings.min_video_duration_seconds,
        )
        activity_items.append({"zone_id": zone.id, "zone_name": zone.name, **result})

    summary = {
        "media_type": "image",
        "image_width": width,
        "image_height": height,
        "detection_count": len(detections),
        "unique_tracks": 0,
        "zones": len(zones),
        "activities": activity_items,
        "notes": ["A single image cannot prove movement; activity status is UNKNOWN."],
    }
    return summary, relative_storage_path(output_path), saved_crops


def _process_video(
    db: Session,
    analysis: Analysis,
    media: Media,
    zones: list[Zone],
    detector: ObjectDetector,
) -> tuple[dict, str, dict[int, tuple[Path, bytes, CropImage]]]:
    video_path = absolute_storage_path(media.stored_path)
    capture = cv2.VideoCapture(str(video_path))
    annotated_path = settings.processed_path / f"analysis_{analysis.id}_annotated.mp4"
    writer = None
    try:
        if not capture.isOpened():
            raise ValueError("OpenCV could not open the uploaded video.")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise ValueError("Could not read video dimensions.")

        frame_skip = max(1, settings.frame_skip)
        counters = {zone.id: new_zone_counters() for zone in zones}
        saved_crops: dict[int, tuple[Path, bytes, CropImage]] = {}
        track_manager = TrackManager(
            min_hits=settings.track_min_hits,
            stability_window=settings.track_stability_window,
            min_stability=settings.track_min_stability,
            smoothing_alpha=settings.bbox_smoothing_alpha,
            lost_timeout_seconds=settings.track_lost_timeout_seconds,
        )
        track_rows: dict[int, TrackedObject] = {}
        saved_object_tracks: set[int] = set()
        zone_monitor = ZoneActivityMonitor(
            (zone.id for zone in zones),
            active_threshold=settings.min_movement_px_per_second,
            inactive_threshold=settings.activity_inactive_threshold,
            active_duration_seconds=settings.activity_active_duration_seconds,
            inactive_duration_seconds=settings.activity_inactive_duration_seconds,
            minimum_observations=settings.min_video_observations,
            minimum_duration_seconds=settings.min_video_duration_seconds,
        )
        zone_names = {zone.id: zone.name for zone in zones}
        events: list[dict[str, Any]] = []
        frame_index = 0
        sampled_frames = 0
        detection_count = 0
        unique_worker_tracks: set[int] = set()
        class_detection_counts: defaultdict[str, int] = defaultdict(int)
        total_workers_per_frame = 0
        max_workers_in_frame = 0
        start_clock = time.monotonic()
        pending_frames: list[VideoFrame] = []
        pending_tracks: list[TrackedObject] = []
        pending_detections: list[dict[str, Any]] = []
        pending_observations: list[dict[str, Any]] = []

        def persist_batch(progress_frame: int) -> None:
            if not pending_frames:
                return

            db.add_all(pending_frames)
            db.add_all(pending_tracks)
            db.flush()

            detection_rows: list[Detection] = []
            for pending in pending_detections:
                frame_row = pending["frame"]
                track_state: TrackState | None = pending["track_state"]
                track_row = (
                    track_rows.get(track_state.instance_id)
                    if track_state is not None and track_state.confirmed
                    else None
                )
                item = pending["item"]
                detection_row = _add_detection(
                    db,
                    analysis.id,
                    item,
                    pending["zone_id"],
                    pending["frame_number"],
                    pending["timestamp_seconds"],
                    width,
                    height,
                    track_row.id if track_row is not None else None,
                    frame_row.id,
                )
                detection_rows.append(detection_row)

            db.flush()

            observations: list[TrackObservation] = []
            for pending in pending_observations:
                track_row = track_rows[pending["track_instance_id"]]
                frame_row = pending["frame"]
                bbox = pending["bbox"]
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                observations.append(
                    TrackObservation(
                        track_id=track_row.id,
                        video_frame_id=frame_row.id,
                        frame_number=pending["frame_number"],
                        timestamp_seconds=pending["timestamp_seconds"],
                        center_x=round(center_x / width, 6),
                        center_y=round(center_y / height, 6),
                        bbox=_normalise_bbox(bbox, width, height),
                        speed_px_s=round(pending["speed_px_s"], 3),
                    )
                )
            db.add_all(observations)
            db.flush()

            for pending, detection_row in zip(pending_detections, detection_rows):
                object_crop_path = pending["object_crop_path"]
                if object_crop_path is None:
                    continue
                db.add(
                    CropImage(
                        analysis_id=analysis.id,
                        zone_id=pending["zone_id"],
                        detection_id=detection_row.id,
                        stored_path=relative_storage_path(object_crop_path),
                        crop_type="object",
                    )
                )

            analysis.progress = min(
                90,
                int((progress_frame / max(total_frames, progress_frame + 1)) * 90),
            )
            db.commit()
            pending_frames.clear()
            pending_tracks.clear()
            pending_detections.clear()
            pending_observations.clear()

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index / fps > settings.max_video_seconds:
                break

            if frame_index % frame_skip != 0:
                frame_index += 1
                continue

            timestamp_seconds = frame_index / fps
            sampled_frames += 1
            if sampled_frames > settings.max_video_frames:
                sampled_frames -= 1
                break

            for counter in counters.values():
                counter["sample_count"] += 1
                if counter["first_timestamp"] is None:
                    counter["first_timestamp"] = timestamp_seconds
                counter["last_timestamp"] = timestamp_seconds

            frame_row = VideoFrame(
                analysis_id=analysis.id,
                frame_number=frame_index,
                timestamp_seconds=timestamp_seconds,
                width=width,
                height=height,
            )
            pending_frames.append(frame_row)

            detections = detector.track(frame)
            track_states = track_manager.update(detections, timestamp_seconds)
            detection_count += len(detections)
            frame_worker_track_ids: set[int] = set()
            movement_by_zone: dict[int, float] = defaultdict(float)
            display_detections: list[dict[str, Any]] = []

            for item, track_state in zip(detections, track_states):
                tracker_id = int(item["tracker_id"]) if item.get("tracker_id") is not None else None
                zone = _find_zone(item, zones, width, height)
                zone_id = zone.id if zone else None
                name = item["class_name"].strip().lower()
                class_detection_counts[name] += 1
                if zone is not None:
                    counter = counters[zone.id]
                    counter["detections"][name] += 1
                    if is_worker(name):
                        counter["worker_count"] += 1
                    if is_machinery(name):
                        counter["machinery_count"] += 1

                pending_detection = {
                    "frame": frame_row,
                    "item": item,
                    "zone_id": zone_id,
                    "frame_number": frame_index,
                    "timestamp_seconds": timestamp_seconds,
                    "track_state": track_state,
                    "object_crop_path": None,
                }
                pending_detections.append(pending_detection)

                display_item = item.copy()
                if track_state is not None:
                    if not track_state.confirmed:
                        continue

                    instance_id = track_state.instance_id
                    track_row = track_rows.get(instance_id)
                    if track_row is None:
                        track_row = TrackedObject(
                            analysis_id=analysis.id,
                            tracker_id=track_state.tracker_id,
                            class_name=track_state.class_name,
                            first_seen_seconds=track_state.first_seen_seconds,
                            last_seen_seconds=track_state.last_seen_seconds,
                            max_speed_px_s=track_state.max_speed_px_s,
                        )
                        track_rows[instance_id] = track_row
                        pending_tracks.append(track_row)
                        if is_worker(track_state.class_name):
                            unique_worker_tracks.add(instance_id)
                        elif is_machinery(track_state.class_name):
                            events.append(
                                {
                                    "type": "equipment_track_confirmed",
                                    "timestamp_seconds": round(timestamp_seconds, 3),
                                    "class_name": track_state.class_name,
                                    "_track_instance_id": instance_id,
                                }
                            )
                    else:
                        track_row.last_seen_seconds = track_state.last_seen_seconds
                        track_row.max_speed_px_s = track_state.max_speed_px_s

                    display_item["bbox"] = track_state.smoothed_bbox
                    if is_worker(track_state.class_name):
                        frame_worker_track_ids.add(instance_id)

                    stable_zone = _find_zone(display_item, zones, width, height)
                    stable_zone_id = stable_zone.id if stable_zone else None
                    if stable_zone_id != track_state.zone_id:
                        previous_zone_id = track_state.zone_id
                        if previous_zone_id is not None:
                            events.append(
                                {
                                    "type": (
                                        "worker_exited_zone"
                                        if is_worker(track_state.class_name)
                                        else "object_exited_zone"
                                    ),
                                    "timestamp_seconds": round(timestamp_seconds, 3),
                                    "zone_id": previous_zone_id,
                                    "zone_name": zone_names[previous_zone_id],
                                    "_track_instance_id": instance_id,
                                }
                            )
                        if stable_zone_id is not None:
                            events.append(
                                {
                                    "type": (
                                        "worker_entered_zone"
                                        if is_worker(track_state.class_name)
                                        else "object_entered_zone"
                                    ),
                                    "timestamp_seconds": round(timestamp_seconds, 3),
                                    "zone_id": stable_zone_id,
                                    "zone_name": zone_names[stable_zone_id],
                                    "_track_instance_id": instance_id,
                                }
                            )
                        track_state.zone_id = stable_zone_id

                    if stable_zone_id is not None:
                        movement_by_zone[stable_zone_id] = max(
                            movement_by_zone[stable_zone_id],
                            track_state.speed_px_s,
                        )

                    if (
                        track_state.last_observation_seconds is None
                        or timestamp_seconds - track_state.last_observation_seconds
                        >= settings.observation_interval_seconds
                    ):
                        pending_observations.append(
                            {
                                "frame": frame_row,
                                "frame_number": frame_index,
                                "timestamp_seconds": timestamp_seconds,
                                "track_instance_id": track_state.instance_id,
                                "bbox": track_state.smoothed_bbox.copy(),
                                "speed_px_s": track_state.speed_px_s,
                            }
                        )
                        track_state.last_observation_seconds = timestamp_seconds

                    if (
                        instance_id not in saved_object_tracks
                        and (is_worker(track_state.class_name) or is_machinery(track_state.class_name))
                    ):
                        try:
                            object_crop = crop_bbox(frame, track_state.smoothed_bbox)
                            object_path = settings.crops_path / (
                                f"analysis_{analysis.id}_track_{track_state.tracker_id}_{instance_id}.jpg"
                            )
                            save_image(object_crop, object_path)
                        except (ValueError, OSError, cv2.error) as exc:
                            logger.warning(
                                "Could not create object crop for track %s: %s",
                                track_state.tracker_id,
                                exc,
                            )
                        else:
                            pending_detection["object_crop_path"] = object_path
                            saved_object_tracks.add(instance_id)

                if zone is not None:
                    counter = counters[zone.id]
                    if (
                        track_state is not None
                        and track_state.confirmed
                        and track_state.speed_px_s >= settings.min_movement_px_per_second
                    ):
                        if is_worker(name):
                            counter["moving_worker_count"] += 1
                        if is_machinery(name):
                            counter["moving_machinery_count"] += 1

                display_detections.append(display_item)

            frame_worker_count = len(frame_worker_track_ids)
            total_workers_per_frame += frame_worker_count
            max_workers_in_frame = max(max_workers_in_frame, frame_worker_count)
            for event in zone_monitor.update(timestamp_seconds, movement_by_zone):
                event["zone_name"] = zone_names[event["zone_id"]]
                events.append(event)

            _make_crop_records(db, analysis.id, zones, frame, saved_crops)
            output_frame = _draw_zones(frame, zones)
            output_frame = _draw_detections(output_frame, display_detections)

            if writer is None:
                output_fps = max(1.0, fps / frame_skip)
                writer = cv2.VideoWriter(
                    str(annotated_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    output_fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("Could not create the annotated video file.")
            writer.write(output_frame)

            if sampled_frames % VIDEO_PERSIST_BATCH_SIZE == 0:
                persist_batch(frame_index)

            frame_index += 1

        if sampled_frames == 0:
            raise ValueError("No video frames were processed.")
        persist_batch(frame_index)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    duration = max((counter["last_timestamp"] or 0.0) - (counter["first_timestamp"] or 0.0) for counter in counters.values()) if counters else 0.0
    activity_items = []
    for zone in zones:
        counter = counters[zone.id]
        result = zone_monitor.result(
            zone.id,
            worker_detections=counter["worker_count"],
            machinery_detections=counter["machinery_count"],
            moving_workers=counter["moving_worker_count"],
            moving_machinery=counter["moving_machinery_count"],
        )
        result["evidence"]["class_counts"] = dict(counter["detections"])
        activity_items.append({"zone_id": zone.id, "zone_name": zone.name, **result})

    resolved_events = []
    for event in events:
        resolved_event = dict(event)
        instance_id = resolved_event.pop("_track_instance_id", None)
        if instance_id is not None:
            track_row = track_rows.get(instance_id)
            if track_row is not None:
                resolved_event["track_id"] = track_row.id
        resolved_events.append(resolved_event)

    summary = {
        "media_type": "video",
        "video_fps": fps,
        "video_width": width,
        "video_height": height,
        "sampled_frames": sampled_frames,
        "frame_skip": frame_skip,
        "processed_duration_seconds": round(duration, 2),
        "detection_count": detection_count,
        "unique_tracks": len(track_rows),
        "unique_worker_tracks": len(unique_worker_tracks),
        "detected_classes": dict(class_detection_counts),
        "max_workers_in_frame": max_workers_in_frame,
        "average_workers_per_frame": round(
            total_workers_per_frame / sampled_frames, 2
        ) if sampled_frames else 0.0,
        "events": resolved_events,
        "zones": len(zones),
        "activities": activity_items,
        "notes": [
            "Tracking IDs are valid within this analysis and may change after occlusion.",
            "Movement is measured in pixels per second, not real-world metres per second.",
            "Pretrained COCO weights do not include every construction-specific machine class.",
            "Worker counts include only temporally confirmed tracks; they are estimates, not guaranteed headcounts.",
        ],
        "processing_seconds": round(time.monotonic() - start_clock, 2),
    }
    return summary, relative_storage_path(annotated_path), saved_crops


def _save_activity_rows(db: Session, analysis_id: int, summary: dict) -> None:
    for item in summary.get("activities", []):
        db.add(
            ActivityAnalysis(
                analysis_id=analysis_id,
                zone_id=item["zone_id"],
                status=item["status"],
                confidence=item["confidence"],
                evidence=item["evidence"],
                window_start_seconds=0.0 if summary.get("media_type") == "video" else None,
                window_end_seconds=item["evidence"].get("duration_seconds") if summary.get("media_type") == "video" else None,
            )
        )
    db.commit()


def _save_report(db: Session, analysis_id: int, summary: dict, vlm_results: list[dict]) -> None:
    report_input = {
        "analysis_id": analysis_id,
        "media_type": summary.get("media_type"),
        "activities": summary.get("activities", []),
        "vlm_results": vlm_results,
        "pipeline_summary": summary,
    }
    generated = generate_report(report_input)
    result = generated["result"]
    db.add(
        MonitoringReport(
            analysis_id=analysis_id,
            provider=generated["provider"],
            model_name=generated["model"],
            title=result["title"],
            content=result["executive_summary"],
            result_json=result,
        )
    )
    report_path = settings.reports_path / f"analysis_{analysis_id}_report.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    db.commit()


def _run_analysis_task(analysis_id: int) -> None:
    """Background task entry point. Opens its own DB session."""
    db: Session = SessionLocal()
    try:
        analysis = db.get(Analysis, analysis_id)
        if analysis is None:
            return
        if analysis.status != "QUEUED":
            logger.info(
                "Skipping analysis job %s because its status is %s.",
                analysis_id,
                analysis.status,
            )
            return
        analysis.status = "PROCESSING"
        analysis.progress = 1
        analysis.started_at = datetime.now(timezone.utc)
        db.commit()

        media = db.get(Media, analysis.media_id)
        if media is None:
            raise ValueError("The source media record was not found.")
        zones = db.query(Zone).filter(Zone.site_id == media.site_id).order_by(Zone.id).all()
        if not zones:
            raise ValueError("No monitoring zones are configured for this site.")

        settings.prepare_storage()
        detector = ObjectDetector()
        if analysis.analysis_type == "image":
            summary, annotated_path, saved_crops = _process_image(db, analysis, media, zones, detector)
        elif analysis.analysis_type == "video":
            summary, annotated_path, saved_crops = _process_video(db, analysis, media, zones, detector)
        else:
            raise ValueError(f"Unsupported analysis type: {analysis.analysis_type}")

        analysis.progress = 92
        db.commit()
        vlm_results = _record_vlm_results(db, analysis.id, zones, saved_crops)
        _save_activity_rows(db, analysis.id, summary)
        summary["vlm_results"] = vlm_results
        summary["models"] = {
            "detector": settings.yolo_model,
            "tracker": settings.tracker_name if analysis.analysis_type == "video" else None,
            "gemini": settings.gemini_model if settings.gemini_api_key else "disabled",
        }
        report_provider = "local"
        _save_report(db, analysis.id, summary, vlm_results)
        latest_report = db.query(MonitoringReport).filter(MonitoringReport.analysis_id == analysis.id).order_by(MonitoringReport.id.desc()).first()
        if latest_report:
            report_provider = latest_report.provider
        summary["report_provider"] = report_provider

        analysis.summary = summary
        analysis.annotated_path = annotated_path
        analysis.status = "COMPLETED"
        analysis.progress = 100
        analysis.finished_at = datetime.now(timezone.utc)
        db.commit()
    except Exception as exc:
        logger.exception("Analysis job %s failed", analysis_id)
        try:
            db.rollback()
        except Exception:
            logger.exception("Could not roll back the failed analysis session %s", analysis_id)
        try:
            db.close()
        except Exception:
            logger.exception("Could not close the failed analysis session %s", analysis_id)
        try:
            with SessionLocal() as failure_db:
                failed_analysis = failure_db.get(Analysis, analysis_id)
                if failed_analysis is not None:
                    failed_analysis.status = "FAILED"
                    failed_analysis.error_message = str(exc)
                    failed_analysis.finished_at = datetime.now(timezone.utc)
                    failure_db.commit()
        except Exception:
            logger.exception(
                "Could not persist FAILED status for analysis %s; original error: %s",
                analysis_id,
                exc,
            )
    finally:
        db.close()


def run_analysis_task(analysis_id: int) -> None:
    """Serialize analysis tasks within this application process."""
    with _analysis_lock:
        _run_analysis_task(analysis_id)