"""Pydantic schemas and serialization models for audio deepfake inference and evaluation."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse

AUDIO_PREDICTION_DISCLAIMER = (
    "Model prediction only; does not conclusively prove a recording is genuine or manipulated. "
    "Verify is_calibrated and is_production_approved before any operational reliance."
)


class AudioAnalysisRequest(BaseModel):
    """Optional configuration parameters for audio inference request."""

    allow_experimental: bool = Field(
        default=False,
        description="Explicitly permit running inference with synthetic/experimental test models in non-production environments.",
    )
    target_model_name: Optional[str] = Field(
        default=None,
        description="Optional registered model identifier override.",
    )
    target_model_version: Optional[str] = Field(
        default=None,
        description="Optional registered model version override.",
    )

    model_config = ConfigDict(extra="ignore")


class AudioPredictionData(BaseModel):
    """Structured forensic prediction result for a biometric audio asset."""

    analysis_id: uuid.UUID = Field(description="Unique analysis record identifier")
    session_id: uuid.UUID = Field(description="Associated verification session ID")
    media_asset_id: Optional[uuid.UUID] = Field(default=None, description="Analyzed media asset ID")
    modality: str = Field(default="audio", description="Modality identifier ('audio')")
    prediction: Optional[str] = Field(
        default=None,
        description="Standardized binary prediction: 'REAL' or 'FAKE' (None if failed)",
    )
    predicted_class: Optional[str] = Field(
        default=None,
        description="Domain class: 'genuine' or 'spoof' (None if failed)",
    )
    spoof_probability: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Model-predicted spoof probability in [0.0, 1.0]",
    )
    genuine_probability: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Model-predicted genuine probability in [0.0, 1.0]",
    )
    decision_threshold: Optional[float] = Field(
        default=None,
        description="Decision threshold applied to separate REAL and FAKE",
    )
    model_name: Optional[str] = Field(default=None, description="Executing model identifier")
    model_version: Optional[str] = Field(default=None, description="Executing model semantic version")
    model_checksum: Optional[str] = Field(default=None, description="SHA-256 checksum of loaded model weights")
    is_synthetic: bool = Field(
        default=False,
        description="True if model was trained on synthetic test fixtures rather than real data",
    )
    is_experimental: bool = Field(
        default=True,
        description="True if model is experimental and not approved for production",
    )
    is_calibrated: bool = Field(
        default=False,
        description="True only if formal probability calibration has been applied and verified",
    )
    is_production_approved: bool = Field(
        default=False,
        description="True only if model is approved for production banking use",
    )
    analysis_status: str = Field(description="Execution status: 'completed', 'failed', or 'pending'")
    execution_time_ms: Optional[float] = Field(default=None, ge=0.0, description="CPU inference duration in ms")
    created_at: datetime = Field(description="UTC timestamp of analysis record creation")
    disclaimer: str = Field(
        default=AUDIO_PREDICTION_DISCLAIMER,
        description="Explicit statement of model limitations and calibration status",
    )
    error_code: Optional[str] = Field(default=None, description="Safe error code if analysis failed")
    error_detail: Optional[str] = Field(default=None, description="Safe error summary if analysis failed")
    details: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Sanitized diagnostic metadata (no raw audio or internal filesystem paths)",
    )

    model_config = ConfigDict(from_attributes=True)


class AudioAnalysisResponse(APIResponse[AudioPredictionData]):
    """Standard API response envelope containing audio analysis output."""
    pass


class AudioAnalysisListItem(BaseModel):
    """Summary item for listing audio analyses in a session."""

    analysis_id: uuid.UUID
    session_id: uuid.UUID
    media_asset_id: Optional[uuid.UUID] = None
    modality: str = "audio"
    prediction: Optional[str] = None
    predicted_class: Optional[str] = None
    spoof_probability: Optional[float] = None
    is_synthetic: bool = False
    is_calibrated: bool = False
    analysis_status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AudioAnalysisListResponse(APIResponse[List[AudioAnalysisListItem]]):
    """Standard API response envelope for listing audio analyses."""
    pass


class AudioModelStatusData(BaseModel):
    """Safe operational capability indicator for audio deepfake model availability."""

    available: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    architecture: Optional[str] = None
    is_production_approved: bool = False
    is_synthetic: bool = False
    is_experimental: bool = False
    is_calibrated: bool = False
    status_message: str


class AudioModelStatusResponse(APIResponse[AudioModelStatusData]):
    """API response envelope for audio model capability status."""
    pass


class AudioEvaluationRequest(BaseModel):
    """Request to evaluate active audio model against a registered dataset manifest."""

    dataset_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9_\-]+$",
        description="Registered dataset identifier (resolved strictly within manifests directory).",
    )
    split_name: str = Field(
        default="test",
        pattern=r"^(train|val|test)$",
        description="Partition to evaluate: 'train', 'val', or 'test'.",
    )
    allow_experimental: bool = Field(
        default=False,
        description="Explicitly allow evaluating synthetic/experimental models.",
    )
    target_model_name: Optional[str] = Field(default=None)
    target_model_version: Optional[str] = Field(default=None)

    model_config = ConfigDict(extra="ignore")


class AudioEvaluationData(BaseModel):
    """Aggregate evaluation metrics for a registered audio dataset."""

    dataset_id: str
    split_name: str
    model_name: str
    model_version: str
    model_checksum: str
    is_synthetic_model: bool
    is_synthetic_dataset: bool
    is_calibrated: bool
    is_production_approved: bool
    num_samples_evaluated: int
    num_failures: int
    average_latency_ms: float
    total_duration_seconds: float
    metrics: Dict[str, Any]


class AudioEvaluationResponse(APIResponse[AudioEvaluationData]):
    """Standard API response envelope for audio dataset evaluation."""
    pass
