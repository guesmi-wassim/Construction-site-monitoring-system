from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ActivityAnalysis, Site, Zone
from app.schemas import ActivityRead

router = APIRouter(tags=["Activity"])


@router.get("/zones/{zone_id}/activity", response_model=list[ActivityRead])
def get_zone_activity(zone_id: int, limit: int = 20, db: Session = Depends(get_db)):
    if db.get(Zone, zone_id) is None:
        raise HTTPException(status_code=404, detail="Zone not found.")
    limit = max(1, min(limit, 100))
    return (
        db.query(ActivityAnalysis)
        .filter(ActivityAnalysis.zone_id == zone_id)
        .order_by(ActivityAnalysis.created_at.desc())
        .limit(limit)
        .all()
    )


@router.get("/sites/{site_id}/monitoring")
def get_site_monitoring(site_id: int, db: Session = Depends(get_db)):
    if db.get(Site, site_id) is None:
        raise HTTPException(status_code=404, detail="Site not found.")
    zones = db.query(Zone).filter(Zone.site_id == site_id).all()
    results = []
    for zone in zones:
        latest = (
            db.query(ActivityAnalysis)
            .filter(ActivityAnalysis.zone_id == zone.id)
            .order_by(ActivityAnalysis.created_at.desc())
            .first()
        )
        results.append(
            {
                "zone_id": zone.id,
                "zone_name": zone.name,
                "latest_activity": ActivityRead.model_validate(latest).model_dump(mode="json") if latest else None,
            }
        )
    return {"site_id": site_id, "zones": results}
