"""Pydantic schemas for facial liveness detection API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse

LIVENESS_DISCLAIMER = (
    "Experimental facial liveness signal only. A LIVE result does not prove the video is "
    "authentic, does not verify account holder identity, and cannot independently authenticate a user."
)


class LivenessAnalysisRequest(BaseModel):
    """Optional parameters for facial liveness analysis."""

    allow_experimental: bool = Field(
        default=True,
        description="Allow experimental liveness baseline when no production-approved liveness model exists.",
    )
    require_trained_model: bool = Field(
        default=False,
        description="If true, fail with MODEL_NOT_AVAILABLE when no trained liveness model exists.",
    )
    num_frames: int = Field(
        default=12,
        ge=2,
        le=32,
        description="Number of video frames to sample uniformly.",
    )
    challenge_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Optional server-issued active liveness challenge ID bound to this session.",
    )

    model_config = ConfigDict(extra="ignore")


class LivenessChallengeData(BaseModel):
    """Server-generated active liveness challenge bound to a verification session."""

    challenge_id: uuid.UUID
    session_id: uuid.UUID
    challenge_type: str
    instruction: str
    expires_at: datetime
    ttl_seconds: int = 300
    is_experimental: bool = True


class LivenessChallengeResponse(APIResponse[LivenessChallengeData]):
    """API response envelope for active liveness challenge generation."""
    pass


class LivenessPredictionData(BaseModel):
    """Structured facial liveness assessment result."""

    liveness_analysis_id: uuid.UUID = Field(description="Unique liveness analysis record ID")
    session_id: uuid.UUID = Field(description="Associated verification session ID")
    media_asset_id: Optional[uuid.UUID] = Field(default=None, description="Analyzed video asset ID")
    modality: str = Field(default="video", description="Media modality ('video')")
    liveness_status: Optional[str] = Field(
        default=None,
        description="Liveness status: 'LIVE', 'SPOOF', or 'INCONCLUSIVE'",
    )
    liveness_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Uncalibrated heuristic/model liveness score (None if INCONCLUSIVE or failed; not a probability)",
    )
    face_detected: bool = Field(default=False, description="Whether a candidate face region was detected")
    quality_status: Optional[str] = Field(
        default=None,
        description="Face quality status (ok, no_face, multiple_faces, tiny_face, blurry, poor_lighting, inconsistent, decode_failed)",
    )
    frames_analyzed: int = Field(default=0, ge=0, description="Number of sampled frames evaluated")
    method_version: Optional[str] = Field(default=None, description="Liveness method or model version")
    is_synthetic: bool = Field(default=False, description="True if synthetic model/fixture was used")
    is_experimental: bool = Field(default=True, description="True if liveness method is experimental")
    is_calibrated: bool = Field(default=False, description="True only if formally calibrated")
    is_production_approved: bool = Field(default=False, description="True only if approved for production")
    analysis_status: str = Field(description="Execution status: 'completed' or 'failed'")
    execution_time_ms: Optional[float] = Field(default=None, ge=0.0)
    created_at: datetime = Field(description="UTC timestamp of record creation")
    challenge_id: Optional[str] = Field(default=None)
    challenge_type: Optional[str] = Field(default=None)
    challenge_completed: Optional[bool] = Field(default=None)
    presentation_attack_suspected: bool = Field(default=False)
    presentation_attack_indicators: List[str] = Field(default_factory=list)
    model_loaded: bool = Field(default=False)
    preprocessing_succeeded: bool = Field(default=True)
    inference_completed: bool = Field(default=True)
    disclaimer: str = Field(default=LIVENESS_DISCLAIMER)
    error_code: Optional[str] = Field(default=None)
    error_detail: Optional[str] = Field(default=None)
    details: Optional[Dict[str, Any]] = Field(default=None)

    model_config = ConfigDict(from_attributes=True)


class LivenessAnalysisResponse(APIResponse[LivenessPredictionData]):
    """Standard API response envelope for facial liveness analysis."""
    pass


class LivenessAnalysisListItem(BaseModel):
    """Summary item for listing liveness analyses in a session."""

    liveness_analysis_id: uuid.UUID
    session_id: uuid.UUID
    media_asset_id: Optional[uuid.UUID] = None
    liveness_status: Optional[str] = None
    liveness_score: Optional[float] = None
    face_detected: bool = False
    quality_status: Optional[str] = None
    is_experimental: bool = True
    analysis_status: str
    created_at: datetime


class LivenessAnalysisListResponse(APIResponse[List[LivenessAnalysisListItem]]):
    """Standard API response envelope for listing liveness analyses."""
    pass


class LivenessCapabilitiesData(BaseModel):
    """Safe operational capability indicator for facial liveness subsystem."""

    available: bool = True
    trained_model_available: bool = False
    experimental_baseline_available: bool = True
    is_production_approved: bool = False
    is_calibrated: bool = False
    method_version: str
    status_message: str


class LivenessCapabilitiesResponse(APIResponse[LivenessCapabilitiesData]):
    """API response envelope for liveness capability status."""
    pass
