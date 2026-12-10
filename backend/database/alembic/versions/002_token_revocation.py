"""002 Token Revocation Schema for DeepFake SecureBank.

Revision ID: 002_token_revocation
Revises: 001_initial_schema
Create Date: 2026-10-28 00:30:00.000000

Creates token revocation tracking table:
- revoked_tokens
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "002_token_revocation"
down_revision: Union[str, None] = "001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "revoked_tokens",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("jti_hash", sa.String(length=64), nullable=False, comment="SHA-256 hash of token jti claim"),
        sa.Column("token_expires_at", sa.DateTime(timezone=True), nullable=False, comment="Timestamp when token expires naturally"),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_revoked_tokens_jti_hash", "revoked_tokens", ["jti_hash"], unique=True)
    op.create_index("ix_revoked_tokens_token_expires_at", "revoked_tokens", ["token_expires_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_revoked_tokens_token_expires_at", table_name="revoked_tokens")
    op.drop_index("ix_revoked_tokens_jti_hash", table_name="revoked_tokens")
    op.drop_table("revoked_tokens")
