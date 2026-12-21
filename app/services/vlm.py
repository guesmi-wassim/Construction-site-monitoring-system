import json
from typing import Any

from pydantic import BaseModel, Field

from app.config import settings


class SceneInsight(BaseModel):
    scene_description: str = Field(description="Short description of visible content.")
    visible_activities: list[str] = Field(default_factory=list)
    visible_equipment: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


def analyze_image(image_bytes: bytes, zone_name: str) -> dict[str, Any]:
    """Analyze one representative zone crop with Gemini. No key means disabled."""
    if not settings.gemini_api_key:
        return {"status": "disabled", "description": None, "result": None, "error": "GEMINI_API_KEY is not configured."}

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.gemini_api_key)
        prompt = (
            f"Analyze this construction-site crop from zone '{zone_name}'. "
            "Describe only what is visibly supported. List visible equipment and activities. "
            "Do not infer movement from a still image. If uncertain, state the uncertainty. "
            "Do not guess a company name or claim that a machine is active."
        )
        image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=[prompt, image_part],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SceneInsight,
            ),
        )
        if not response.text:
            raise ValueError("Gemini returned an empty response.")
        parsed = SceneInsight.model_validate_json(response.text)
        return {
            "status": "completed",
            "description": parsed.scene_description,
            "result": parsed.model_dump(),
            "error": None,
        }
    except Exception as exc:  # External API errors must not crash the full video pipeline.
        return {"status": "error", "description": None, "result": None, "error": str(exc)}
