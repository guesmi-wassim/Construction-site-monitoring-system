import json
import logging
from typing import Any

from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)


class ReportOutput(BaseModel):
    title: str = "Construction site monitoring report"
    executive_summary: str
    observations: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _local_report(analysis_data: dict[str, Any]) -> ReportOutput:
    activities = analysis_data.get("activities", [])
    pipeline_summary = analysis_data.get("pipeline_summary") or {}
    observations = []
    recommendations = []
    if pipeline_summary:
        observations.append(
            "Tracking estimates: "
            f"{pipeline_summary.get('unique_worker_tracks', 0)} confirmed worker tracks; "
            f"{pipeline_summary.get('unique_tracks', 0)} confirmed tracks overall; "
            f"maximum workers in one sampled frame: {pipeline_summary.get('max_workers_in_frame', 0)}; "
            f"average: {pipeline_summary.get('average_workers_per_frame', 0)}."
        )
        class_counts = pipeline_summary.get("detected_classes", {})
        if class_counts:
            class_summary = ", ".join(
                f"{class_name}: {count}"
                for class_name, count in sorted(
                    class_counts.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:6]
            )
            observations.append(f"Model detections by class across sampled frames: {class_summary}.")
        events = pipeline_summary.get("events", [])
        for event in events[:10]:
            timestamp = event.get("timestamp_seconds")
            time_label = f" at {timestamp:.2f}s" if isinstance(timestamp, (int, float)) else ""
            details = event.get("zone_name") or event.get("class_name")
            status = event.get("status")
            description = event.get("type", "event").replace("_", " ")
            if status:
                description += f" ({status})"
            if details:
                description += f": {details}"
            observations.append(f"Key event{time_label}: {description}.")
        if len(events) > 10:
            observations.append(f"{len(events) - 10} additional state-transition events are available in the analysis summary.")

    for item in activities:
        name = item.get("zone_name", f"Zone {item.get('zone_id')}")
        status = item.get("status", "UNKNOWN")
        evidence = item.get("evidence", {})
        observations.append(
            f"{name}: {status}. Workers detected: {evidence.get('worker_detections', 0)}; "
            f"machinery detections: {evidence.get('machinery_detections', 0)}."
        )
        if status == "UNKNOWN":
            recommendations.append(f"Review {name} manually because available evidence is inconclusive.")
        elif status == "ACTIVE":
            recommendations.append(f"Review the activity in {name} and compare it with the site work plan.")
    if not observations:
        observations.append("No zone activity results were available.")
    return ReportOutput(
        executive_summary="This report summarizes the computer-vision observations stored for this analysis. It does not replace a site inspection.",
        observations=observations,
        recommendations=recommendations,
        limitations=[
            "Detection quality depends on the selected model, image quality, camera angle and lighting.",
            "A pretrained COCO model does not recognize every construction-specific machine.",
            "Worker counts are estimates based on temporally confirmed tracks, not guaranteed headcounts.",
            "Helmet compliance is not inferred unless the selected model and application configuration explicitly support PPE classes and association.",
            "Activity classification is an estimate based on the available sampled frames.",
        ],
    )


def generate_report(analysis_data: dict[str, Any]) -> dict[str, Any]:
    """Use Groq when configured; otherwise return a transparent local report."""
    if not settings.groq_api_key:
        report = _local_report(analysis_data)
        return {"provider": "local", "model": "rule-based", "result": report.model_dump()}

    try:
        from groq import Groq

        client = Groq(api_key=settings.groq_api_key)
        prompt = (
            "Create a concise construction monitoring report using only the supplied JSON evidence. "
            "Do not invent detections, actions, causes, company names or safety violations. "
            "Keep uncertainties and limitations explicit. Return JSON with keys: title, executive_summary, "
            "observations (array of strings), recommendations (array of strings), limitations (array of strings).\n\n"
            + json.dumps(analysis_data, ensure_ascii=False)
        )
        response = client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": "You write evidence-grounded construction monitoring reports."},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("Groq returned an empty report.")
        report = ReportOutput.model_validate_json(content)
        return {"provider": "groq", "model": settings.groq_model, "result": report.model_dump()}
    except Exception:
        # Keep the pipeline usable even when an external provider is unavailable.
        logger.exception("Groq report generation failed; using the local report template.")
        report = _local_report(analysis_data)
        return {"provider": "local-fallback", "model": "rule-based", "result": report.model_dump()}
