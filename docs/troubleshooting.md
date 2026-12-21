# Troubleshooting

## `ModuleNotFoundError: No module named 'app'`

Run commands from the project root (the folder containing `app/`) and activate the virtual environment first.

## `alembic upgrade head` fails

Check that the `.env` file exists and that `DATABASE_URL` points to a database you can access. For local SQLite, use:

```env
DATABASE_URL=sqlite:///./construction.db
```

For PostgreSQL, check the host, port, database name, user and password. Do not use the Docker hostname `db` outside Docker Compose; use `localhost` from the host machine.

## YOLO weights cannot be downloaded

The first inference may download the checkpoint. Check Internet access. You can download the checkpoint separately and set `YOLO_MODEL` to its local path. Make sure the checkpoint is compatible with the installed Ultralytics version.

## No excavator or bulldozer is detected

The default general-purpose checkpoint does not know every construction-specific class. Train or obtain a custom detector with those classes, set `YOLO_MODEL=models/your_weights.pt`, and restart the API. Check the class names in the checkpoint before interpreting the results.

## The API returns `Create at least one monitoring zone`

Create a site zone first using `POST /api/v1/sites/{site_id}/zones`. Each polygon point must use normalized coordinates between 0 and 1.

## The activity status is `UNKNOWN`

This is expected for a still image, a short video, too few sampled frames, a stationary detected object or insufficient tracking evidence. To tune the thresholds, edit the `MIN_*` variables in `.env` and validate against labelled clips.

## Gemini result is `disabled` or `error`

Check `GEMINI_API_KEY`, the configured model name and current API access/quota. Gemini is optional: YOLO detections and activity processing continue even when Gemini fails.

## Groq report uses `local` or `local-fallback`

No Groq key was configured, or the Groq call failed. Check `GROQ_API_KEY`, model access, quota and logs. The local report uses persisted results and does not claim that Groq generated it.

## Docker cannot connect to PostgreSQL

Run `docker compose ps` and inspect the database logs. Wait for the `db` health check to pass. The API container uses the hostname `db`; a local Python process should use `localhost` instead.

## Video upload is rejected

Check the file extension and ensure OpenCV/FFmpeg can read the video. The upload endpoint validates that at least one video frame can be decoded.
