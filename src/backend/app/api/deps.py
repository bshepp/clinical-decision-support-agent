"""
Shared FastAPI dependencies.
"""
from __future__ import annotations

import secrets
from typing import Optional

from fastapi import Header, HTTPException, status

from app.config import settings


async def require_admin(x_admin_key: Optional[str] = Header(default=None)) -> None:
    """Gate developer/diagnostic endpoints behind an admin API key.

    Posture:
      - If no admin key is configured (the default), the endpoint is DISABLED and
        returns 404 — it is never exposed on a public deployment without opt-in.
      - If a key is configured, callers must present a matching ``X-Admin-Key``
        header; otherwise 401. Comparison is constant-time.
    """
    if not settings.admin_api_key:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    if not x_admin_key or not secrets.compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin key",
        )
