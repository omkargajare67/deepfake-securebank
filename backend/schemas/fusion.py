"""Pydantic schemas for multimodal fusion and risk engine API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse

FUSION_DISCLAIMER = (
    "Experimental multimodal risk indicator only; NOT a calibrated real-world fraud probability "
    "and NOT an authentication decision. Missing or inconclusive modalities are never treated as fraud."
)


class FusionAnalysisRequest(BaseModel):
    """Optional configuration overrides for multimodal fusion (client modality scores are never accepted)."""

    weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional weight overrides for keys: video, audio, liveness, behaviour (must sum to 1.0).",
    )
    min_valid_modalities: int = Field(default=2, ge=1, le=4)
    min_active_weight: float = Field(default=0.20, gt=0.0, le=1.0)

    model_config = ConfigDict(extra="ignore")


class FusionPredictionData(BaseModel):
    """Structured explainable multimodal fusion assessment."""

    fusion_analysis_id: uuid.UUID
    session_id: uuid.UUID
    fusion_status: str
    signal_band: str
    aggregate_risk_indicator: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Uncalibrated experimental risk indicator in [0.0, 1.0] (None if inconclusive; not a probability)",
    )
    data_quality_status: str
    coverage_ratio: float
    valid_modalities_count: int
    total_modalities_count: int
    modality_breakdown: List[Dict[str, Any]] = Field(default_factory=list)
    reasons: List[str] = Field(default_factory=list)
    method_version: str
    is_synthetic: bool = False
    is_experimental: bool = True
    is_calibrated: bool = False
    is_production_approved: bool = False
    is_multimodal_consensus: bool = Field(
        default=False,
        description="True only when >=2 valid modalities and >=0.50 coverage contributed.",
    )
    analysis_status: str
    execution_time_ms: Optional[float] = None
    created_at: datetime
    disclaimer: str = Field(default=FUSION_DISCLAIMER)

    model_config = ConfigDict(from_attributes=True)


class FusionAnalysisResponse(APIResponse[FusionPredictionData]):
    """Standard API response envelope for multimodal fusion assessment."""
    pass


class FusionAnalysisListItem(BaseModel):
    """Summary item for listing fusion assessments in a session."""

    fusion_analysis_id: uuid.UUID
    session_id: uuid.UUID
    fusion_status: Optional[str] = None
    signal_band: Optional[str] = None
    aggregate_risk_indicator: Optional[float] = None
    data_quality_status: Optional[str] = None
    valid_modalities_count: int = 0
    is_experimental: bool = True
    is_calibrated: bool = False
    analysis_status: str
    created_at: datetime


class FusionAnalysisListResponse(APIResponse[List[FusionAnalysisListItem]]):
    """Standard API response envelope for listing fusion assessments."""
    pass


class FusionCapabilitiesData(BaseModel):
    """Safe operational capability indicator for multimodal fusion engine."""

    available: bool = True
    is_production_approved: bool = False
    is_calibrated: bool = False
    method_version: str
    supported_modalities: List[str]
    status_message: str


class FusionCapabilitiesResponse(APIResponse[FusionCapabilitiesData]):
    """API response envelope for multimodal fusion capabilities."""
    pass
