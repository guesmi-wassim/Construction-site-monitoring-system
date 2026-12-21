# Architecture

This starter uses a modular FastAPI application with synchronous SQLAlchemy sessions.

## Pipeline

1. Upload and validate an image/video.
2. Store the media on local disk.
3. Create an analysis job and return HTTP 202.
4. FastAPI BackgroundTasks runs the pipeline after the response.
5. OpenCV reads the image or video frames.
6. Ultralytics YOLO detects objects; video frames use ByteTrack with persistent IDs.
7. Detections are assigned to a zone when their bounding-box centre is inside that zone's polygon.
8. The system saves representative zone crops and calls Gemini once per zone when configured.
9. Video movement and observation duration feed the conservative activity classifier.
10. Groq creates a report when configured; otherwise a clearly labelled local template report is stored.
11. SQLAlchemy persists the job, detections, tracks, track observations, crops, VLM results, activity results and report.

## Why the application is intentionally simple

- One FastAPI service instead of separate microservices.
- FastAPI BackgroundTasks instead of Celery/Redis for the first working version.
- SQLite for local setup and PostgreSQL in Docker.
- One YOLO model wrapper and one pipeline entry point.
- External AI providers are optional; they cannot prevent core YOLO processing from running.

FastAPI BackgroundTasks is appropriate for a small single-process application. For long or concurrent production workloads, move `run_analysis_task` to Celery/RQ or another durable worker queue. BackgroundTasks are not a persistent job queue: a process restart can interrupt a running job.

The analysis lock serializes jobs only inside one Python process; it does not coordinate multiple Uvicorn workers or application processes. Run the SQLite configuration with one application process. Use a process-safe worker and a database intended for concurrent workloads when deploying multiple workers.

Video results are persisted in bounded frame batches. Inference and annotation happen before each batch is written, keeping SQLite write transactions short while preserving the frame, detection, track and observation foreign keys. Inference still runs on every configured sampled frame; only `TrackObservation` snapshots are rate-limited by video timestamps.

ByteTrack IDs are maintained in memory through short occlusions. Tracks require rolling temporal confirmation before being counted, cropped or included in track observations. Smoothed boxes are used for annotation and periodic snapshots; `Detection` retains the raw detector box. Zone state transitions and confirmed track zone entries/exits are stored in the existing analysis summary JSON, not in a separate event table.

## Database entities

Site, Zone, Media, Analysis, VideoFrame, Detection, TrackedObject, TrackObservation, CropImage, VLMAnalysis, ActivityAnalysis and MonitoringReport.

All bounding boxes and zone coordinates stored in the database are normalized to image dimensions. Track movement remains in pixels/second unless the camera has been calibrated to real-world coordinates.
