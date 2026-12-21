from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import ActivityAnalysis, Analysis, MonitoringReport, VLMAnalysis, Zone
from app.schemas import ReportGenerateRequest, ReportRead
from app.services.reporting import generate_report

router = APIRouter(prefix="/reports", tags=["Reports"])


def build_report_data(db: Session, analysis: Analysis) -> dict:
    activities = db.query(ActivityAnalysis).filter(ActivityAnalysis.analysis_id == analysis.id).all()
    zones_by_id = {zone.id: zone for zone in db.query(Zone).all()}
    vlm_rows = db.query(VLMAnalysis).filter(VLMAnalysis.analysis_id == analysis.id).all()
    return {
        "analysis_id": analysis.id,
        "analysis_type": analysis.analysis_type,
        "media_id": analysis.media_id,
        "activities": [
            {
                "zone_id": item.zone_id,
                "zone_name": zones_by_id[item.zone_id].name if item.zone_id in zones_by_id else f"Zone {item.zone_id}",
                "status": item.status,
                "confidence": item.confidence,
                "evidence": item.evidence,
            }
            for item in activities
        ],
        "vlm_results": [
            {"zone_id": item.zone_id, "status": item.status, "description": item.description, "result": item.result_json}
            for item in vlm_rows
        ],
        "pipeline_summary": analysis.summary or {},
    }


@router.post("/generate", response_model=ReportRead, status_code=201)
def create_report(payload: ReportGenerateRequest, db: Session = Depends(get_db)):
    analysis = db.get(Analysis, payload.analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    if analysis.status != "COMPLETED":
        raise HTTPException(status_code=409, detail="The analysis must be COMPLETED before generating a report.")

    report_data = build_report_data(db, analysis)
    generated = generate_report(report_data)
    result = generated["result"]
    report = MonitoringReport(
        analysis_id=analysis.id,
        provider=generated["provider"],
        model_name=generated["model"],
        title=result["title"],
        content=result["executive_summary"],
        result_json=result,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


@router.get("", response_model=list[ReportRead])
def list_reports(analysis_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(MonitoringReport)
    if analysis_id is not None:
        query = query.filter(MonitoringReport.analysis_id == analysis_id)
    return query.order_by(MonitoringReport.created_at.desc()).all()


@router.get("/{report_id}", response_model=ReportRead)
def get_report(report_id: int, db: Session = Depends(get_db)):
    report = db.get(MonitoringReport, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return report
