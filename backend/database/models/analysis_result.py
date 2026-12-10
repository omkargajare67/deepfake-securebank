"""AnalysisResult entity storing outputs from multimodal forensic AI models."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    JSON,
    String,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, UUIDPrimaryKeyMixin, UTCDateTime, utc_now

if TYPE_CHECKING:
    from backend.database.models.media_asset import MediaAsset
    from backend.database.models.model_version import ModelVersion
    from backend.database.models.verification_session import VerificationSession


class AnalysisType(str, enum.Enum):
    """Sub-engine analysis categories."""
    VIDEO = "video"
    AUDIO = "audio"
    LIVENESS = "liveness"
    BEHAVIOUR = "behaviour"
    MULTIMODAL = "multimodal"


class AnalysisStatus(str, enum.Enum):
    """Execution status of an analysis task."""
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class AnalysisResult(Base, UUIDPrimaryKeyMixin):
    """Individual AI model analysis record.
    
    Contains explicit probability, confidence, and calibrated risk score metrics.
    Preserves distinction between synthetic prediction and overall fraud risk.
    """

    __tablename__ = "analysis_results"
    __table_args__ = (
        CheckConstraint(
            "fake_probability IS NULL OR (fake_probability >= 0.0 AND fake_probability <= 1.0)",
            name="check_analysis_fake_probability_range",
        ),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="check_analysis_confidence_range",
        ),
        CheckConstraint(
            "risk_score IS NULL OR (risk_score >= 0.0 AND risk_score <= 100.0)",
            name="check_analysis_risk_score_range",
        ),
    )

    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("verification_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    media_asset_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("media_assets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    model_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    analysis_type: Mapped[AnalysisType] = mapped_column(
        Enum(AnalysisType, name="analysis_type_enum", native_enum=False),
        nullable=False,
    )
    predicted_class: Mapped[Optional[str]] = mapped_column(
        String(50),
        nullable=True,
        comment="Categorical output, e.g. 'genuine', 'deepfake', 'replay', 'synthetic_voice'",
    )
    fake_probability: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        comment="Raw or calibrated synthetic manipulation probability [0.0, 1.0]",
    )
    confidence: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        comment="Model prediction certainty [0.0, 1.0]",
    )
    risk_score: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
        comment="Calibrated modality risk score [0.0, 100.0] when calibrated; None for uncalibrated fusion outputs (legacy rows must check details_json['is_calibrated'])",
    )
    status: Mapped[AnalysisStatus] = mapped_column(
        Enum(AnalysisStatus, name="analysis_status_enum", native_enum=False),
        default=AnalysisStatus.PENDING,
        nullable=False,
    )
    details_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        comment="Sub-engine specific explainability payloads (e.g. heatmap coordinates, spectral peaks)",
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        nullable=False,
    )

    # Relationships
    session: Mapped[VerificationSession] = relationship(
        "VerificationSession",
        back_populates="analysis_results",
    )
    media_asset: Mapped[Optional[MediaAsset]] = relationship(
        "MediaAsset",
        back_populates="analysis_results",
    )
    model_version: Mapped[Optional[ModelVersion]] = relationship(
        "ModelVersion",
        back_populates="analysis_results",
    )

    def __repr__(self) -> str:
        return (
            f"<AnalysisResult id={self.id} type='{self.analysis_type.value}' "
            f"status='{self.status.value}' fake_p={self.fake_probability} risk={self.risk_score}>"
        )
