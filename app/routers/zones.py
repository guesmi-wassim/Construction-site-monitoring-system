from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Site, Zone
from app.schemas import ZoneCreate, ZoneRead

router = APIRouter(tags=["Zones"])


@router.post("/sites/{site_id}/zones", response_model=ZoneRead, status_code=201)
def create_zone(site_id: int, payload: ZoneCreate, db: Session = Depends(get_db)):
    if db.get(Site, site_id) is None:
        raise HTTPException(status_code=404, detail="Site not found.")
    zone = Zone(site_id=site_id, name=payload.name, polygon=payload.polygon)
    db.add(zone)
    db.commit()
    db.refresh(zone)
    return zone


@router.get("/sites/{site_id}/zones", response_model=list[ZoneRead])
def list_zones(site_id: int, db: Session = Depends(get_db)):
    if db.get(Site, site_id) is None:
        raise HTTPException(status_code=404, detail="Site not found.")
    return db.query(Zone).filter(Zone.site_id == site_id).order_by(Zone.id).all()


@router.get("/zones/{zone_id}", response_model=ZoneRead)
def get_zone(zone_id: int, db: Session = Depends(get_db)):
    zone = db.get(Zone, zone_id)
    if zone is None:
        raise HTTPException(status_code=404, detail="Zone not found.")
    return zone


@router.put("/zones/{zone_id}", response_model=ZoneRead)
def update_zone(
    zone_id: int,
    payload: ZoneCreate,
    db: Session = Depends(get_db)
):
    zone = db.get(Zone, zone_id)

    if zone is None:
        raise HTTPException(status_code=404, detail="Zone not found.")

    zone.name = payload.name
    zone.polygon = payload.polygon

    db.commit()
    db.refresh(zone)

    return zone
