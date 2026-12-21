from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Analysis, Detection, Media, Site, TrackedObject, Zone
from app.schemas import AnalysisCreated, AnalysisRead, DetectionRead, TrackRead
from app.services.files import absolute_storage_path
from app.services.pipeline import run_analysis_task

router = APIRouter(prefix="/analysis", tags=["Analysis"])


def create_analysis(media_id: int, expected_type: str, background_tasks: BackgroundTasks, db: Session):
    media = db.get(Media, media_id)
    if media is None:
        raise HTTPException(status_code=404, detail="Media not found.")
    if media.media_type != expected_type:
        raise HTTPException(status_code=400, detail=f"This endpoint accepts {expected_type} files only.")
    site = db.get(Site, media.site_id)
    if site is None:
        raise HTTPException(status_code=404, detail="The media site no longer exists.")
    zone_count = db.query(Zone).filter(Zone.site_id == site.id).count()
    if zone_count == 0:
        raise HTTPException(status_code=400, detail="Create at least one monitoring zone before starting an analysis.")

    analysis = Analysis(media_id=media.id, analysis_type=expected_type, status="QUEUED", progress=0)
    db.add(analysis)
    db.commit()
    db.refresh(analysis)
    background_tasks.add_task(run_analysis_task, analysis.id)
    return AnalysisCreated(
        id=analysis.id,
        media_id=media.id,
        analysis_type=expected_type,
        status="QUEUED",
        message="Analysis queued in the API process. Poll GET /analysis/{analysis_id} for status.",
    )


@router.post("/image/{media_id}", response_model=AnalysisCreated, status_code=202)
def analyze_image(media_id: int, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    return create_analysis(media_id, "image", background_tasks, db)


@router.post("/video/{media_id}", response_model=AnalysisCreated, status_code=202)
def analyze_video(media_id: int, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    return create_analysis(media_id, "video", background_tasks, db)


@router.get("/{analysis_id}", response_model=AnalysisRead)
def get_analysis(analysis_id: int, db: Session = Depends(get_db)):
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return analysis


@router.get("/{analysis_id}/annotated")
def get_annotated_media(analysis_id: int, db: Session = Depends(get_db)):
    analysis = db.get(Analysis, analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    if not analysis.annotated_path:
        raise HTTPException(status_code=404, detail="Annotated output is not available yet.")
    path = absolute_storage_path(analysis.annotated_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Annotated output file is missing.")
    return FileResponse(path, filename=path.name)


@router.get("/{analysis_id}/detections", response_model=list[DetectionRead])
def list_detections(analysis_id: int, db: Session = Depends(get_db)):
    if db.get(Analysis, analysis_id) is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return (
        db.query(Detection)
        .filter(Detection.analysis_id == analysis_id)
        .order_by(Detection.frame_number, Detection.id)
        .all()
    )


@router.get("/{analysis_id}/tracks", response_model=list[TrackRead])
def list_tracks(analysis_id: int, db: Session = Depends(get_db)):
    if db.get(Analysis, analysis_id) is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return (
        db.query(TrackedObject)
        .filter(TrackedObject.analysis_id == analysis_id)
        .order_by(TrackedObject.id)
        .all()
    )
