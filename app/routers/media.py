import mimetypes
import uuid
from pathlib import Path

import cv2
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import Media, Site
from app.schemas import MediaRead
from app.services.files import relative_storage_path

router = APIRouter(prefix="/media", tags=["Media"])


async def save_upload(upload: UploadFile, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total_size = 0
    max_size = settings.max_upload_size_mb * 1024 * 1024
    try:
        with destination.open("wb") as output:
            while chunk := await upload.read(1024 * 1024):
                total_size += len(chunk)
                if total_size > max_size:
                    raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_size_mb} MB.")
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if total_size == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    return total_size


def validate_image(path: Path) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from exc


def validate_video(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    valid = capture.isOpened()
    if valid:
        ok, frame = capture.read()
        valid = ok and frame is not None
    capture.release()
    if not valid:
        raise HTTPException(status_code=400, detail="The uploaded file is not a readable video.")


@router.post("/upload", response_model=MediaRead, status_code=201)
async def upload_media(
    site_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    site = db.get(Site, site_id)
    if site is None:
        raise HTTPException(status_code=404, detail="Site not found.")

    original_name = Path(file.filename or "upload").name
    extension = Path(original_name).suffix.lower()
    if extension in settings.image_extensions:
        media_type = "image"
    elif extension in settings.video_extensions:
        media_type = "video"
    else:
        raise HTTPException(status_code=415, detail="Unsupported file extension.")

    stored_name = f"{uuid.uuid4().hex}{extension}"
    destination = settings.upload_path / stored_name
    size_bytes = await save_upload(file, destination)

    try:
        if media_type == "image":
            validate_image(destination)
        else:
            validate_video(destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise

    content_type = file.content_type or mimetypes.guess_type(original_name)[0] or "application/octet-stream"
    media = Media(
        site_id=site_id,
        original_name=original_name,
        stored_path=relative_storage_path(destination),
        media_type=media_type,
        content_type=content_type,
        size_bytes=size_bytes,
    )
    db.add(media)
    db.commit()
    db.refresh(media)
    return media


@router.get("", response_model=list[MediaRead])
def list_media(site_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(Media)
    if site_id is not None:
        query = query.filter(Media.site_id == site_id)
    return query.order_by(Media.created_at.desc()).all()


@router.get("/{media_id}", response_model=MediaRead)
def get_media(media_id: int, db: Session = Depends(get_db)):
    media = db.get(Media, media_id)
    if media is None:
        raise HTTPException(status_code=404, detail="Media not found.")
    return media
