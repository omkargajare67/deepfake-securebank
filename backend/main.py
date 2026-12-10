"""DeepFake SecureBank ASGI Application Entrypoint.

Centralized FastAPI application establishing:
- Request correlation ID tracking and propagation (CorrelationIdMiddleware).
- Request duration and observability timing (RequestTimingMiddleware).
- Standardized Cross-Origin Resource Sharing (CORSMiddleware).
- Centralized global exception handling with structured JSON envelopes.
- Structured application logging.
- Public liveness (/health) and database readiness (/health/ready) probes.
- Authentication & RBAC routes mounted under /api/v1.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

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
from backend.core.config import get_settings
from backend.core.exceptions import register_exception_handlers
from backend.core.logging import setup_logging
from backend.middleware.correlation_id import CorrelationIdMiddleware
from backend.middleware.timing import RequestTimingMiddleware

logger = logging.getLogger("securebank.app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application startup and shutdown lifecycle management."""
    # 1. Initialize structured logging
    setup_logging()
    
    # 2. Validate production security configuration
    settings = get_settings()
    settings.validate_production_security()
    
    logger.info(
        "DeepFake SecureBank API initialized successfully [env=%s, version=0.5.0]",
        settings.app_env,
    )
    yield
    logger.info("DeepFake SecureBank API shutting down cleanly.")


def create_app() -> FastAPI:
    """Factory function initializing the canonical FastAPI application instance."""
    settings = get_settings()

    tags_metadata = [
        {
            "name": "Health & Diagnostics",
            "description": "Liveness and readiness probes for platform reliability.",
        },
        {
            "name": "Authentication & Access Control",
            "description": "Staff registration, Argon2id login, JWT token issuance, and revocation.",
        },
        {
            "name": "Media Upload & Preprocessing",
            "description": "Biometric audio and video ingestion, streaming validation, container probing, and storage.",
        },
        {
            "name": "Video Deepfake Inference & Evaluation",
            "description": "Forensic AI video analysis, calibrated manipulation scoring, and evaluation metrics.",
        },
        {
            "name": "Audio Deepfake Inference & Evaluation",
            "description": "Forensic AI audio spoofing analysis, model capability checks, and registered dataset evaluation.",
        },
        {
            "name": "Facial Liveness Detection",
            "description": "Experimental presentation-attack detection and facial liveness signals.",
        },
        {
            "name": "Behavioural Signal Analysis",
            "description": "Privacy-minimized session activity and behavioural anomaly signals.",
        },
        {
            "name": "Multimodal Fusion & Risk Engine",
            "description": "Explainable experimental fusion of video, audio, liveness, and behavioural signals.",
        },
        {
            "name": "Authentication Decision Engine",
            "description": "Policy-driven authentication evaluation with calibration, freshness, and abstention guards.",
        },
        {
            "name": "Reports, Audit Logs & History",
            "description": "RBAC-scoped decision history, session history, redacted audit logs, and structured assessment reports.",
        },
    ]

    app = FastAPI(
        title="DeepFake SecureBank API",
        description=(
            "AI-Powered Multimodal Deepfake Detection and Fraud-Risk Assessment Platform "
            "for Secure Banking Authentication and Video KYC."
        ),
        version="0.5.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        openapi_tags=tags_metadata,
        lifespan=lifespan,
    )

    # 1. Register Centralized Exception Handlers
    register_exception_handlers(app)

    # 2. Register Middleware Stack (Order: Correlation -> Timing -> CORS)
    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(RequestTimingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
        allow_headers=["*"],
    )

    # 3. Mount Routers
    # Liveness and Readiness probes at root (/health, /health/ready)
    app.include_router(health_router)

    # API v1 Router
    api_v1 = APIRouter(prefix="/api/v1")
    api_v1.include_router(auth_router)
    api_v1.include_router(media_router)
    api_v1.include_router(video_analysis_router)
    api_v1.include_router(audio_analysis_router)
    api_v1.include_router(liveness_router)
    api_v1.include_router(behaviour_router)
    api_v1.include_router(fusion_router)
    api_v1.include_router(decision_router)
    api_v1.include_router(reports_router)
    app.include_router(api_v1)

    return app


# Root ASGI application instance
app = create_app()
