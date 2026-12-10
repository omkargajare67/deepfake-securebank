"""Health, liveness, and readiness diagnostic endpoints."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.database.base import utc_now
from backend.database.init_db import check_db_connection
from backend.database.session import get_db
from backend.middleware.correlation_id import get_correlation_id
from pathlib import Path

router = APIRouter(tags=["Health & Diagnostics"])


def _safe_model_dir_status(dir_path: str) -> str:
    """Check whether a configured model directory exists without exposing paths."""
    try:
        p = Path(dir_path)
        if p.exists() and any(p.iterdir()):
            return "artifacts_present_unverified"
    except OSError:
        return "unavailable"
    return "no_artifacts_loaded"


@router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    summary="Application liveness probe",
    description="Indicates that the FastAPI ASGI application process is running and responding.",
)
def liveness() -> Dict[str, Any]:
    """Public liveness probe returning immediately without external dependencies."""
    return {
        "status": "healthy",
        "service": "deepfake-securebank-api",
        "version": "0.5.0",
        "timestamp": utc_now().isoformat(),
        "request_id": get_correlation_id(),
    }


@router.get(
    "/health/ready",
    summary="Application readiness probe",
    description="Verifies that core infrastructure dependencies (relational database) are accessible without exposing secrets or running expensive inference.",
)
def readiness(response: Response, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Readiness probe checking database connectivity and safe capability indicators."""
    cid = get_correlation_id()
    try:
        engine = db.get_bind()
        is_db_connected = check_db_connection(engine=engine)
    except Exception:
        is_db_connected = False

    settings = get_settings()
    capabilities = {
        "decision_engine": "ready",
        "reports_history": "ready",
        "video_model": _safe_model_dir_status(settings.video_model_dir),
        "audio_model": _safe_model_dir_status(settings.audio_model_dir),
        "liveness_model": _safe_model_dir_status(settings.liveness_model_dir),
        "experimental_only": True,
    }

    if not is_db_connected:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "not_ready",
            "service": "deepfake-securebank-api",
            "version": "0.5.0",
            "database": "unavailable",
            "capabilities": capabilities,
            "message": "Database connection check failed.",
            "timestamp": utc_now().isoformat(),
            "request_id": cid,
        }

    response.status_code = status.HTTP_200_OK
    return {
        "status": "ready",
        "service": "deepfake-securebank-api",
        "version": "0.5.0",
        "database": "connected",
        "capabilities": capabilities,
        "timestamp": utc_now().isoformat(),
        "request_id": cid,
    }
