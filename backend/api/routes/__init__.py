"""API routes package for DeepFake SecureBank."""

from backend.api.routes.audio_analysis import router as audio_analysis_router
from backend.api.routes.auth import router as auth_router
from backend.api.routes.behaviour import router as behaviour_router
from backend.api.routes.decision import router as decision_router
from backend.api.routes.fusion import router as fusion_router
from backend.api.routes.health import router as health_router
from backend.api.routes.liveness import router as liveness_router
from backend.api.routes.media import router as media_router
from backend.api.routes.reports import router as reports_router
from backend.api.routes.video_analysis import router as video_analysis_router

__all__ = [
    "audio_analysis_router",
    "auth_router",
    "behaviour_router",
    "decision_router",
    "fusion_router",
    "health_router",
    "liveness_router",
    "media_router",
    "reports_router",
    "video_analysis_router",
]
