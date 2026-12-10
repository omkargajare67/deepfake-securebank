"""Standardized API response and error contract schemas."""

from __future__ import annotations

from typing import Any, Dict, Generic, List, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ErrorDetail(BaseModel):
    """Detailed context for validation or schema violation errors."""

    field: Optional[str] = Field(default=None, description="Request field that caused the error")
    message: str = Field(description="Descriptive reason for failure")
    code: Optional[str] = Field(default=None, description="Specific error classification")

    model_config = ConfigDict(extra="ignore")


class ErrorPayload(BaseModel):
    """Structured error object conforming to the banking API contract."""

    code: str = Field(description="Machine-readable error identifier")
    message: str = Field(description="Safe, client-facing error description")
    details: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="List of specific error details or validation violations",
    )
    request_id: Optional[str] = Field(
        default=None,
        description="Correlation ID for diagnostic tracing",
    )

    model_config = ConfigDict(extra="ignore")


class ErrorResponse(BaseModel):
    """Standard error response envelope."""

    success: bool = Field(default=False, description="Always False for error envelopes")
    error: ErrorPayload = Field(description="Error metadata payload")
    detail: Optional[str] = Field(
        default=None,
        description="Backwards-compatible detail string mirroring error.message",
    )

    model_config = ConfigDict(extra="ignore")


class APIResponse(BaseModel, Generic[T]):
    """Standard success response envelope for general resources."""

    success: bool = Field(default=True, description="Always True for success envelopes")
    data: Optional[T] = Field(default=None, description="Primary payload resource")
    message: Optional[str] = Field(default=None, description="Optional informational message")
    request_id: Optional[str] = Field(default=None, description="Correlation identifier")

    model_config = ConfigDict(extra="ignore")
