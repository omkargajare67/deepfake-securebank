"""ModelVersion entity tracking registered AI models and checkpoints."""

from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    JSON,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, UUIDPrimaryKeyMixin, UTCDateTime, utc_now

if TYPE_CHECKING:
    from backend.database.models.analysis_result import AnalysisResult


class ModelModality(str, enum.Enum):
    """Forensic modalities supported by the platform."""
    VIDEO = "video"
    AUDIO = "audio"
    LIVENESS = "liveness"
    BEHAVIOUR = "behaviour"
    FUSION = "fusion"


class ModelVersion(Base, UUIDPrimaryKeyMixin):
    """Metadata registry for trained AI models and weights artifacts.
    
    Ensures model reproducibility and version lineage.
    Never stores multi-megabyte binary weights inside the database.
    """

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_name", "version", name="uq_model_version_name_version"),
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )
    modality: Mapped[ModelModality] = mapped_column(
        Enum(ModelModality, name="model_modality_enum", native_enum=False),
        nullable=False,
    )
    version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )
    artifact_path: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
        comment="Relative path or opaque URI pointing to exported weights",
    )
    checksum_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )
    training_dataset_reference: Mapped[Optional[str]] = mapped_column(
        String(255),
        nullable=True,
    )
    evaluation_summary: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON,
        nullable=True,
        comment="Structured metrics (ROC-AUC, EER, BPCER, APCER) from validation holdout",
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime,
        default=utc_now,
        nullable=False,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    # Relationships
    analysis_results: Mapped[List[AnalysisResult]] = relationship(
        "AnalysisResult",
        back_populates="model_version",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return f"<ModelVersion name='{self.model_name}' version='{self.version}' modality='{self.modality.value}'>"
