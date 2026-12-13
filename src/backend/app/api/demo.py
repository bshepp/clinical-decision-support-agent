"""Demo mode: which bundled cases there are and which outages can be simulated."""
from __future__ import annotations

from fastapi import APIRouter

from app.config import settings
from app.demo.loader import list_demo_cases
from app.sources.registry import Outage

router = APIRouter()


@router.get("/cases")
async def demo_cases() -> dict:
    cases = list_demo_cases() if settings.demo_mode else []
    return {
        "enabled": settings.demo_mode,
        "cases": [{"case_id": c.case_id, "title": c.title, "patient_text": c.patient_text}
                  for c in cases],
        "outages": [o.value for o in Outage],
    }
