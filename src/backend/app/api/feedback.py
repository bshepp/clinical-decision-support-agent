"""
Feedback endpoint — stores user feedback from the demo.
Simple JSON Lines file storage. No database needed.
"""
from __future__ import annotations

import json
import logging
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.api.deps import require_admin
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()


def _feedback_path() -> Path:
    """Resolve the feedback file path (configurable; cross-platform default)."""
    if settings.feedback_file:
        return Path(settings.feedback_file)
    return Path(tempfile.gettempdir()) / "cds_feedback.jsonl"


class FeedbackSubmission(BaseModel):
    message: str = Field(..., max_length=1000)
    contact: str | None = Field(None, max_length=200)
    page_url: str | None = None
    user_agent: str | None = None


@router.post("/api/feedback")
async def submit_feedback(feedback: FeedbackSubmission):
    """Save user feedback to a JSONL file.

    The client IP is intentionally NOT captured — it is personal data that was
    previously readable via the unauthenticated GET endpoint.
    """
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "message": feedback.message,
        "contact": feedback.contact,
        "page_url": feedback.page_url,
        "user_agent": feedback.user_agent,
    }

    try:
        with open(_feedback_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        if settings.privacy_mode:
            logger.info("Feedback saved (content redacted — privacy mode)")
        else:
            logger.info(f"Feedback saved: {feedback.message[:50]}...")
    except Exception as e:
        logger.error(f"Failed to save feedback: {e}")
        return {"status": "error", "message": "Failed to save feedback"}

    return {"status": "ok", "message": "Thank you for your feedback!"}


@router.get("/api/feedback", dependencies=[Depends(require_admin)])
async def list_feedback():
    """List all feedback (developer-only — gated behind the admin API key)."""
    feedback_file = _feedback_path()
    if not feedback_file.exists():
        return {"feedback": [], "count": 0}

    entries = []
    try:
        with open(feedback_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
    except Exception as e:
        logger.error(f"Failed to read feedback: {e}")
        return {"feedback": [], "count": 0, "error": str(e)}

    return {"feedback": entries, "count": len(entries)}
