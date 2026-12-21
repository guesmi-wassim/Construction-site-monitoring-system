from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.config import settings
from app.database import engine
from app.routers import activity, analysis, media, reports, sites, zones

settings.prepare_storage()

app = FastAPI(
    title=settings.app_name,
    description=(
        "Computer-vision monitoring for construction sites. "
        "Upload images or videos, detect and track objects, analyze zones and generate reports."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this list before public deployment.
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(sites.router, prefix=settings.api_prefix)
app.include_router(zones.router, prefix=settings.api_prefix)
app.include_router(media.router, prefix=settings.api_prefix)
app.include_router(analysis.router, prefix=settings.api_prefix)
app.include_router(activity.router, prefix=settings.api_prefix)
app.include_router(reports.router, prefix=settings.api_prefix)


@app.get("/health", tags=["Health"])
def health_check():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "database": "connected",
        "yolo_enabled": settings.yolo_enabled,
        "gemini_enabled": bool(settings.gemini_api_key),
        "groq_enabled": bool(settings.groq_api_key),
    }
