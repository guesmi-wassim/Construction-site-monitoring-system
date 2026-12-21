# Limitations and production checklist

- Stock YOLO weights do not recognize every construction-specific machine or PPE class.
- The application has no built-in labelled construction dataset.
- Tracking IDs can switch after long occlusions or scene changes.
- A polygon is associated with a detection using the centre of its bounding box; objects crossing zone boundaries may be assigned to only one zone.
- VLM analysis is performed on one representative crop per zone, not on every video frame.
- A VLM description is not ground truth and may be wrong.
- Activity states are heuristic and need calibration against manually labelled video.
- The default local BackgroundTasks runner is not durable and is intended for a small single-process deployment.
- The API has no user authentication/authorization. Do not expose it publicly without adding authentication, access control and rate limits.
- CORS is open for local development. Restrict allowed origins before deployment.
- For reliable INACTIVE results, add camera-health, image-quality and obstruction detection.
- For real-world machine speeds, calibrate the camera or use a known ground-plane mapping.
