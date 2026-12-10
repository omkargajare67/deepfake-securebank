"""Pydantic schemas and serialization models for video deepfake inference and evaluation."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse


class VideoAnalysisRequest(BaseModel):
    """Optional configuration parameters for video inference request."""

    allow_experimental: bool = Field(
        default=False,
        description="Explicitly allow running inference with synthetic/experimental test models.",
    )
    target_model_name: Optional[str] = Field(
        default=None,
        description="Optional model identifier override.",
    )
    target_model_version: Optional[str] = Field(
        default=None,
        description="Optional model version override.",
    )

    model_config = ConfigDict(extra="ignore")


class VideoPredictionData(BaseModel):
    """Detailed forensic prediction result for a biometric video asset."""

    analysis_id: uuid.UUID = Field(description="Unique analysis record identifier")
    session_id: uuid.UUID = Field(description="Associated verification session ID")
    media_asset_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Analyzed media asset identifier",
    )
    prediction_label: str = Field(
        description="Standardized binary classification: 'REAL' or 'FAKE'",
    )
    predicted_class: str = Field(
        description="Domain category: 'genuine' or 'manipulated'",
    )
    manipulation_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Predicted probability of synthetic manipulation in [0.0, 1.0]",
    )
    authenticity_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Predicted probability of authenticity in [0.0, 1.0]",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Certainty of predicted class in [0.0, 1.0]",
    )
    risk_score: float = Field(
        ge=0.0,
        le=100.0,
        description="Calibrated forensic fraud risk score in [0.0, 100.0]",
    )
    model_name: str = Field(description="Executing model identifier")
    model_version: str = Field(description="Executing model semantic version")
    is_synthetic_model: bool = Field(
        description="True if model was trained on synthetic test fixtures rather than real data",
    )
    execution_time_ms: float = Field(
        ge=0.0,
        description="End-to-end CPU inference duration in milliseconds",
    )
    num_frames_analyzed: int = Field(
        ge=1,
        description="Total sampled video frames evaluated",
    )
    analysis_status: str = Field(description="Status of analysis: 'completed', 'failed'")
    decision_threshold: float = Field(
        default=0.50,
        description="Decision threshold used to separate REAL and FAKE",
    )
    created_at: datetime = Field(description="UTC timestamp of analysis generation")
    details: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Diagnostic explainability payload and feature summaries",
    )

    model_config = ConfigDict(from_attributes=True)


class VideoAnalysisResponse(APIResponse[VideoPredictionData]):
    """Standard API response envelope containing video analysis output."""
    pass


class VideoAnalysisListItem(BaseModel):
    """Summary item for listing video analyses."""

    analysis_id: uuid.UUID = Field(description="Unique analysis record ID")
    session_id: uuid.UUID = Field(description="Verification session ID")
    media_asset_id: Optional[uuid.UUID] = Field(default=None, description="Media asset ID")
    prediction_label: Optional[str] = Field(default=None, description="'REAL' or 'FAKE'")
    predicted_class: Optional[str] = Field(default=None, description="'genuine' or 'manipulated'")
    manipulation_probability: Optional[float] = Field(default=None, description="Probability in [0.0, 1.0]")
    risk_score: Optional[float] = Field(default=None, description="Risk score in [0.0, 100.0]")
    status: str = Field(description="Analysis status: pending, completed, failed")
    created_at: datetime = Field(description="Creation timestamp in UTC")

    model_config = ConfigDict(from_attributes=True)


class VideoAnalysisListResponse(APIResponse[List[VideoAnalysisListItem]]):
    """Standard API response envelope for listing video analyses."""
    pass


class VideoModelStatusData(BaseModel):
    """Operational capability and status indicators for video deepfake models."""

    available: bool = Field(description="Whether a valid model package is discoverable")
    model_name: Optional[str] = Field(default=None, description="Name of active model")
    model_version: Optional[str] = Field(default=None, description="Version of active model")
    architecture: Optional[str] = Field(default=None, description="Underlying model backbone")
    is_production_approved: bool = Field(
        description="True if model was trained on validated real data and approved for production",
    )
    is_synthetic: bool = Field(
        description="True if model is a test artifact trained only on synthetic fixtures",
    )
    status_message: str = Field(description="Human-readable operational status message")

    model_config = ConfigDict(from_attributes=True)


class VideoModelStatusResponse(APIResponse[VideoModelStatusData]):
    """Standard API response envelope for video model capability probe."""
    pass

