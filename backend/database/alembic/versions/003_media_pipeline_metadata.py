"""003 Media Pipeline Metadata for DeepFake SecureBank.

Revision ID: 003_media_pipeline_metadata
Revises: 002_token_revocation
Create Date: 2026-10-28 01:00:00.000000

Adds metadata and validation tracking columns to media_assets:
- media_metadata (JSON)
- error_code (String(50))
- validated_at (DateTime(timezone=True))
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "003_media_pipeline_metadata"
down_revision: Union[str, None] = "002_token_revocation"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "media_assets",
        sa.Column("media_metadata", sa.JSON(), nullable=True, comment="Validated container and stream metadata"),
    )
    op.add_column(
        "media_assets",
        sa.Column("error_code", sa.String(length=50), nullable=True, comment="Safe error classification code on failure"),
    )
    op.add_column(
        "media_assets",
        sa.Column("validated_at", sa.DateTime(timezone=True), nullable=True, comment="Timestamp when media validation succeeded"),
    )


def downgrade() -> None:
    op.drop_column("media_assets", "validated_at")
    op.drop_column("media_assets", "error_code")
    op.drop_column("media_assets", "media_metadata")
