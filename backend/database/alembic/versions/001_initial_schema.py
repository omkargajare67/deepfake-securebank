"""001 Initial Schema for DeepFake SecureBank.

Revision ID: 001_initial_schema
Revises: None
Create Date: 2026-10-28 00:00:00.000000

Creates core relational schema:
- users
- verification_sessions
- media_assets
- model_versions
- analysis_results
- authentication_decisions
- audit_logs
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Users Table
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=50), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("1")),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    # 2. Verification Sessions Table
    op.create_table(
        "verification_sessions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("session_reference", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("verification_type", sa.String(length=50), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_verification_sessions_user_id", "verification_sessions", ["user_id"])
    op.create_index("ix_verification_sessions_session_reference", "verification_sessions", ["session_reference"], unique=True)

    # 3. Media Assets Table
    op.create_table(
        "media_assets",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=True), sa.ForeignKey("verification_sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("media_type", sa.String(length=50), nullable=False),
        sa.Column("storage_key", sa.String(length=500), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=True),
        sa.Column("mime_type", sa.String(length=100), nullable=False),
        sa.Column("file_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256_checksum", sa.String(length=64), nullable=False),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("retention_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("processing_status", sa.String(length=50), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("file_size_bytes >= 0", name="check_media_asset_file_size_non_negative"),
        sa.CheckConstraint("duration_seconds IS NULL OR duration_seconds >= 0.0", name="check_media_asset_duration_non_negative"),
    )
    op.create_index("ix_media_assets_session_id", "media_assets", ["session_id"])

    # 4. Model Versions Table
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("modality", sa.String(length=50), nullable=False),
        sa.Column("version", sa.String(length=50), nullable=False),
        sa.Column("artifact_path", sa.String(length=500), nullable=False),
        sa.Column("checksum_sha256", sa.String(length=64), nullable=False),
        sa.Column("training_dataset_reference", sa.String(length=255), nullable=True),
        sa.Column("evaluation_summary", sa.JSON(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("1")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("model_name", "version", name="uq_model_version_name_version"),
    )
    op.create_index("ix_model_versions_model_name", "model_versions", ["model_name"])

    # 5. Analysis Results Table
    op.create_table(
        "analysis_results",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=True), sa.ForeignKey("verification_sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("media_asset_id", sa.Uuid(as_uuid=True), sa.ForeignKey("media_assets.id", ondelete="SET NULL"), nullable=True),
        sa.Column("model_version_id", sa.Uuid(as_uuid=True), sa.ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("analysis_type", sa.String(length=50), nullable=False),
        sa.Column("predicted_class", sa.String(length=50), nullable=True),
        sa.Column("fake_probability", sa.Float(), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("risk_score", sa.Float(), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("details_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "fake_probability IS NULL OR (fake_probability >= 0.0 AND fake_probability <= 1.0)",
            name="check_analysis_fake_probability_range",
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="check_analysis_confidence_range",
        ),
        sa.CheckConstraint(
            "risk_score IS NULL OR (risk_score >= 0.0 AND risk_score <= 100.0)",
            name="check_analysis_risk_score_range",
        ),
    )
    op.create_index("ix_analysis_results_session_id", "analysis_results", ["session_id"])
    op.create_index("ix_analysis_results_media_asset_id", "analysis_results", ["media_asset_id"])
    op.create_index("ix_analysis_results_model_version_id", "analysis_results", ["model_version_id"])

    # 6. Authentication Decisions Table
    op.create_table(
        "authentication_decisions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("session_id", sa.Uuid(as_uuid=True), sa.ForeignKey("verification_sessions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("decision", sa.String(length=50), nullable=False),
        sa.Column("risk_score", sa.Float(), nullable=True),
        sa.Column("reason_codes_json", sa.JSON(), nullable=True),
        sa.Column("policy_version", sa.String(length=50), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "risk_score IS NULL OR (risk_score >= 0.0 AND risk_score <= 100.0)",
            name="check_auth_decision_risk_score_range",
        ),
    )
    op.create_index("ix_authentication_decisions_session_id", "authentication_decisions", ["session_id"])

    # 7. Audit Logs Table
    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("actor_user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("event_type", sa.String(length=100), nullable=False),
        sa.Column("resource_type", sa.String(length=100), nullable=True),
        sa.Column("resource_reference", sa.String(length=255), nullable=True),
        sa.Column("outcome", sa.String(length=50), nullable=False),
        sa.Column("correlation_id", sa.String(length=100), nullable=True),
        sa.Column("details_json", sa.JSON(), nullable=True),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_audit_logs_actor_user_id", "audit_logs", ["actor_user_id"])
    op.create_index("ix_audit_logs_event_type", "audit_logs", ["event_type"])
    op.create_index("ix_audit_logs_timestamp", "audit_logs", ["timestamp"])
    op.create_index("ix_audit_logs_correlation_id", "audit_logs", ["correlation_id"])


def downgrade() -> None:
    op.drop_table("audit_logs")
    op.drop_table("authentication_decisions")
    op.drop_table("analysis_results")
    op.drop_table("model_versions")
    op.drop_table("media_assets")
    op.drop_table("verification_sessions")
    op.drop_table("users")
