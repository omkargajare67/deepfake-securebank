"""Pydantic request and response schemas for media upload and processing pipeline."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas.common import APIResponse


class MediaAssetResponse(BaseModel):
    """Public metadata representation of a processed and validated media asset."""

    id: uuid.UUID = Field(description="Unique media asset identifier")
    session_id: uuid.UUID = Field(description="Associated verification session ID")
    media_type: str = Field(description="Media modality: video or audio")
    original_filename: Optional[str] = Field(default=None, description="Sanitized original filename")
    mime_type: str = Field(description="Validated MIME / container type")
    file_size_bytes: int = Field(description="File payload size in bytes")
    sha256_checksum: str = Field(description="SHA-256 cryptographic checksum")
    duration_seconds: Optional[float] = Field(default=None, description="Media duration in seconds")
    processing_status: str = Field(description="Processing lifecycle status (uploaded, validating, ready, failed)")
    media_metadata: Optional[Dict[str, Any]] = Field(default=None, description="Normalized media stream and container metadata")
    error_code: Optional[str] = Field(default=None, description="Safe error code if validation failed")
    created_at: datetime = Field(description="Timestamp of asset ingestion")
    validated_at: Optional[datetime] = Field(default=None, description="Timestamp of validation completion")

    model_config = ConfigDict(from_attributes=True, extra="ignore")


class MediaAssetDetailResponse(APIResponse[MediaAssetResponse]):
    """API envelope returning a single media asset record."""
    pass


class MediaAssetListResponse(APIResponse[List[MediaAssetResponse]]):
    """API envelope returning a collection of media assets for a verification session."""
    pass


class MediaCapabilitiesData(BaseModel):
    """Operational capability indicators for media probing utilities."""

    media_probing: Dict[str, Any] = Field(description="FFprobe readiness and version status")
    ffmpeg: Dict[str, Any] = Field(description="FFmpeg executable availability status")
    upload_limits: Dict[str, Any] = Field(description="Configured upload payload and duration ceilings")
    supported_formats: Dict[str, Any] = Field(description="Allowlisted video and audio extensions")

    model_config = ConfigDict(extra="ignore")


class MediaCapabilitiesResponse(APIResponse[MediaCapabilitiesData]):
    """API envelope returning media pipeline operational capabilities."""
    pass
