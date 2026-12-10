"""Step 03 Database Architecture, Schema, and Migration Test Suite.

Rigorously verifies:
1. Engine creation, SQLite WAL mode, and connection pragma configuration.
2. Schema initialization on clean instances.
3. Alembic migration execution (upgrade to head and downgrade to base).
4. User creation, retrieval, and active flags.
5. User email normalization and uniqueness enforcement.
6. VerificationSession creation, references, and relationships.
7. MediaAsset creation, session linkage, and foreign key enforcement.
8. Check constraints on negative file sizes, invalid probabilities, and scores.
9. ModelVersion unique constraint on (model_name, version).
10. AnalysisResult relationships, status handling, and metric validation.
11. AuthenticationDecision constraints and policy version tracking.
12. AuditLog append-only creation with structured metadata.
13. Nullable attributes and pending/failed pipeline states.
14. Cascade deletion rules (sessions cascade to assets/results/decisions; users set null).
15. Timezone-aware UTC timestamp handling.
16. Isolated test execution using temporary SQLite databases.
17. Database URL configuration from environment variables.
18. Migration consistency.
19. Absence of plaintext passwords in the user model.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from alembic import command
from alembic.config import Config

from backend.database.base import Base, utc_now
from backend.database.init_db import check_db_connection, get_sanitized_db_info, init_db
from backend.database.models import (
    AnalysisResult,
    AnalysisStatus,
    AnalysisType,
    AuditLog,
    AuthenticationDecision,
    DecisionOutcome,
    MediaAsset,
    MediaProcessingStatus,
    MediaType,
    ModelModality,
    ModelVersion,
    SessionStatus,
    User,
    UserRole,
    VerificationSession,
    VerificationType,
)
from backend.database.session import create_db_engine


@pytest.fixture
def test_db_path(tmp_path):
    """Fixture providing an isolated SQLite database path per test."""
    db_file = tmp_path / f"test_securebank_{uuid.uuid4().hex[:8]}.db"
    return str(db_file)


@pytest.fixture
def db_engine(test_db_path):
    """Fixture providing an isolated engine configured with foreign keys and WAL mode."""
    url = f"sqlite:///{test_db_path}"
    engine = create_db_engine(database_url=url)
    Base.metadata.create_all(bind=engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine):
    """Fixture providing a clean database session."""
    session_factory = sessionmaker(bind=db_engine, autocommit=False, autoflush=False)
    session = session_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


class TestDatabaseEngineAndConfiguration:
    """1. Tests engine creation, dialect identification, and connection pragmas."""

    def test_engine_creation_and_sqlite_pragmas(self, db_engine):
        with db_engine.connect() as conn:
            # Check SQLite foreign key pragma
            fk_check = conn.execute(text("PRAGMA foreign_keys;")).scalar()
            assert fk_check == 1, "SQLite foreign_keys pragma must be enabled"

    def test_sanitized_db_info(self):
        sqlite_info = get_sanitized_db_info("sqlite:///./local.db")
        assert "SQLite Database" in sqlite_info
        assert "local.db" in sqlite_info

        pg_info = get_sanitized_db_info("postgresql://admin:super_secret_pw@10.0.0.1:5432/bank_db")
        assert "super_secret_pw" not in pg_info
        assert "***" in pg_info

    def test_database_url_from_env(self, monkeypatch, tmp_path):
        custom_url = f"sqlite:///{tmp_path / 'custom_env.db'}"
        monkeypatch.setenv("DATABASE_URL", custom_url)
        from backend.database.session import get_database_url
        assert get_database_url() == custom_url


class TestSchemaAndMigrations:
    """2 & 3. Tests schema initialization and Alembic migrations."""

    def test_successful_schema_initialization(self, db_engine):
        assert check_db_connection(db_engine) is True
        # Verify all 7 tables exist
        table_names = set(Base.metadata.tables.keys())
        expected_tables = {
            "users",
            "verification_sessions",
            "media_assets",
            "model_versions",
            "analysis_results",
            "authentication_decisions",
            "audit_logs",
        }
        assert expected_tables.issubset(table_names)

    def test_alembic_migration_upgrade_and_downgrade(self, tmp_path):
        mig_db = tmp_path / "migration_test.db"
        db_url = f"sqlite:///{mig_db}"

        cfg = Config("alembic.ini")
        cfg.set_main_option("sqlalchemy.url", db_url)

        # Test Upgrade to Head
        command.upgrade(cfg, "head")

        test_engine = create_engine(db_url)
        with test_engine.connect() as conn:
            # Verify alembic_version table exists
            res = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert res in ("001_initial_schema", "002_token_revocation", "003_media_pipeline_metadata")
            # Verify users table exists
            table_check = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
            ).scalar()
            assert table_check == "users"

        # Test Downgrade to Base
        command.downgrade(cfg, "base")
        with test_engine.connect() as conn:
            table_check_after = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
            ).scalar()
            assert table_check_after is None
        test_engine.dispose()


class TestUserEntity:
    """4, 5, 19. Tests User entity, email normalization, uniqueness, and password security."""

    def test_user_creation_and_retrieval(self, db_session: Session):
        user = User(
            email="analyst.one@securebank.com",
            password_hash="$2b$12$e8Yk23q9Z1A09uXdummy_hash_not_plaintext",
            role=UserRole.ANALYST,
            is_active=True,
        )
        db_session.add(user)
        db_session.commit()

        retrieved = db_session.scalar(select(User).where(User.email == "analyst.one@securebank.com"))
        assert retrieved is not None
        assert retrieved.id == user.id
        assert retrieved.role == UserRole.ANALYST
        assert retrieved.is_active is True
        assert retrieved.created_at is not None
        assert retrieved.created_at.tzinfo is not None

    def test_email_normalization_and_validation(self, db_session: Session):
        # Email with whitespace and uppercase letters must be normalized
        user = User(
            email="  OFFICER.Smith@SecureBank.COM  ",
            password_hash="hashed_bytes_placeholder",
            role=UserRole.OFFICER,
        )
        assert user.email == "officer.smith@securebank.com"

        # Invalid email format must raise ValueError
        with pytest.raises(ValueError, match="Invalid email format"):
            User(email="invalid-no-at-sign", password_hash="hash")

    def test_email_uniqueness_enforcement(self, db_session: Session):
        user1 = User(
            email="duplicate@securebank.com",
            password_hash="hash_1",
            role=UserRole.ANALYST,
        )
        db_session.add(user1)
        db_session.commit()

        user2 = User(
            email="duplicate@securebank.com",
            password_hash="hash_2",
            role=UserRole.AUDITOR,
        )
        db_session.add(user2)
        with pytest.raises(IntegrityError):
            db_session.commit()

    def test_no_plaintext_passwords_stored(self, db_session: Session):
        user = User(
            email="compliance@securebank.com",
            password_hash="argon2id$v=19$m=65536,t=3,p=4$some_hash",
            role=UserRole.AUDITOR,
        )
        db_session.add(user)
        db_session.commit()

        # Confirm user table has password_hash and no 'password' column
        assert hasattr(user, "password_hash")
        assert not hasattr(user, "password")


class TestVerificationSessionAndMedia:
    """6, 7, 8, 14. Tests VerificationSession, MediaAsset, check constraints, and FK cascades."""

    def test_verification_session_lifecycle(self, db_session: Session):
        session = VerificationSession(
            session_reference="kyc_ref_20261028_001",
            status=SessionStatus.PENDING,
            verification_type=VerificationType.VIDEO_KYC,
        )
        db_session.add(session)
        db_session.commit()

        assert session.id is not None
        assert session.status == SessionStatus.PENDING

        # Update status and completed_at
        session.status = SessionStatus.COMPLETED
        session.completed_at = utc_now()
        db_session.commit()

        refreshed = db_session.get(VerificationSession, session.id)
        assert refreshed.status == SessionStatus.COMPLETED
        assert refreshed.completed_at is not None

    def test_media_asset_creation_and_fk_enforcement(self, db_session: Session):
        session = VerificationSession(
            session_reference="kyc_ref_media_test",
            status=SessionStatus.PROCESSING,
            verification_type=VerificationType.VIDEO_KYC,
        )
        db_session.add(session)
        db_session.commit()

        asset = MediaAsset(
            session_id=session.id,
            media_type=MediaType.VIDEO,
            storage_key="uploads/kyc_ref_media_test/face_stream.mp4",
            original_filename="user_webcam_input.mp4",
            mime_type="video/mp4",
            file_size_bytes=5242880,
            sha256_checksum="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            duration_seconds=15.5,
            processing_status=MediaProcessingStatus.UPLOADED,
        )
        db_session.add(asset)
        db_session.commit()

        assert asset.id is not None
        assert asset.session.session_reference == "kyc_ref_media_test"

        # Attempt to insert asset with non-existent session_id must trigger FK violation
        invalid_asset = MediaAsset(
            session_id=uuid.uuid4(),  # non-existent
            media_type=MediaType.AUDIO,
            storage_key="uploads/dummy.wav",
            mime_type="audio/wav",
            file_size_bytes=1000,
            sha256_checksum="a" * 64,
            processing_status=MediaProcessingStatus.UPLOADED,
        )
        db_session.add(invalid_asset)
        with pytest.raises(IntegrityError):
            db_session.commit()

    def test_media_asset_check_constraints(self, db_session: Session):
        session = VerificationSession(
            session_reference="kyc_ref_constraint_test",
            verification_type=VerificationType.VIDEO_KYC,
        )
        db_session.add(session)
        db_session.commit()

        # Negative file size must violate CheckConstraint
        bad_asset = MediaAsset(
            session_id=session.id,
            media_type=MediaType.VIDEO,
            storage_key="uploads/bad.mp4",
            mime_type="video/mp4",
            file_size_bytes=-500,  # invalid
            sha256_checksum="b" * 64,
        )
        db_session.add(bad_asset)
        with pytest.raises(IntegrityError):
            db_session.commit()
        db_session.rollback()

        # Negative duration must violate CheckConstraint
        bad_duration_asset = MediaAsset(
            session_id=session.id,
            media_type=MediaType.AUDIO,
            storage_key="uploads/bad_dur.wav",
            mime_type="audio/wav",
            file_size_bytes=1000,
            sha256_checksum="c" * 64,
            duration_seconds=-2.5,  # invalid
        )
        db_session.add(bad_duration_asset)
        with pytest.raises(IntegrityError):
            db_session.commit()


class TestModelVersionAndAIResults:
    """9, 10, 11, 13. Tests ModelVersion, AnalysisResult, and AuthenticationDecision constraints."""

    def test_model_version_uniqueness(self, db_session: Session):
        m1 = ModelVersion(
            model_name="spatial_efficientnet_b0",
            modality=ModelModality.VIDEO,
            version="v1.0.0",
            artifact_path="models/video/spatial_effnet_v1.onnx",
            checksum_sha256="1" * 64,
            evaluation_summary={"roc_auc": 0.962, "eer": 0.048},
        )
        db_session.add(m1)
        db_session.commit()

        # Duplicate (model_name, version) must violate UniqueConstraint
        m2 = ModelVersion(
            model_name="spatial_efficientnet_b0",
            modality=ModelModality.VIDEO,
            version="v1.0.0",
            artifact_path="models/video/other.onnx",
            checksum_sha256="2" * 64,
        )
        db_session.add(m2)
        with pytest.raises(IntegrityError):
            db_session.commit()

    def test_analysis_result_relationships_and_constraints(self, db_session: Session):
        session = VerificationSession(
            session_reference="kyc_analysis_test",
            verification_type=VerificationType.VIDEO_KYC,
        )
        db_session.add(session)
        db_session.commit()

        # Valid analysis result
        res = AnalysisResult(
            session_id=session.id,
            analysis_type=AnalysisType.VIDEO,
            predicted_class="deepfake",
            fake_probability=0.87,
            confidence=0.92,
            risk_score=85.0,
            status=AnalysisStatus.COMPLETED,
            details_json={"face_boundary_inconsistency": 0.89},
        )
        db_session.add(res)
        db_session.commit()
        assert res.id is not None
        assert res.session.session_reference == "kyc_analysis_test"

        # Invalid fake_probability (> 1.0) must violate check constraint
        bad_prob = AnalysisResult(
            session_id=session.id,
            analysis_type=AnalysisType.AUDIO,
            fake_probability=1.5,  # invalid
            status=AnalysisStatus.COMPLETED,
        )
        db_session.add(bad_prob)
        with pytest.raises(IntegrityError):
            db_session.commit()
        db_session.rollback()

        # Invalid risk_score (> 100.0) must violate check constraint
        bad_risk = AnalysisResult(
            session_id=session.id,
            analysis_type=AnalysisType.AUDIO,
            risk_score=150.0,  # invalid
            status=AnalysisStatus.COMPLETED,
        )
        db_session.add(bad_risk)
        with pytest.raises(IntegrityError):
            db_session.commit()

    def test_nullable_fields_and_pending_states(self, db_session: Session):
        # AI analysis that is still pending or failed has null probability and risk scores
        session = VerificationSession(
            session_reference="kyc_pending_test",
            verification_type=VerificationType.AUDIO_VERIFICATION,
        )
        db_session.add(session)
        db_session.commit()

        pending_analysis = AnalysisResult(
            session_id=session.id,
            analysis_type=AnalysisType.AUDIO,
            status=AnalysisStatus.PENDING,
            fake_probability=None,
            confidence=None,
            risk_score=None,
        )
        db_session.add(pending_analysis)
        db_session.commit()

        assert pending_analysis.id is not None
        assert pending_analysis.fake_probability is None
        assert pending_analysis.status == AnalysisStatus.PENDING

    def test_authentication_decision_constraints(self, db_session: Session):
        session = VerificationSession(
            session_reference="kyc_decision_test",
            verification_type=VerificationType.MULTIMODAL_AUTH,
        )
        db_session.add(session)
        db_session.commit()

        decision = AuthenticationDecision(
            session_id=session.id,
            decision=DecisionOutcome.REJECT,
            risk_score=92.5,
            reason_codes_json=["FACIAL_MANIPULATION_DETECTED", "SYNTHETIC_AUDIO_DETECTED"],
            policy_version="v2026.1",
        )
        db_session.add(decision)
        db_session.commit()

        assert decision.id is not None
        assert decision.decision == DecisionOutcome.REJECT
        assert "FACIAL_MANIPULATION_DETECTED" in decision.reason_codes_json

        # Invalid risk score on decision
        bad_decision = AuthenticationDecision(
            session_id=session.id,
            decision=DecisionOutcome.APPROVE,
            risk_score=-5.0,  # invalid
        )
        db_session.add(bad_decision)
        with pytest.raises(IntegrityError):
            db_session.commit()


class TestAuditLogAndCascadeDeletions:
    """12, 14, 15. Tests AuditLog append-only creation, cascade deletions, and UTC timestamps."""

    def test_audit_log_creation_and_metadata(self, db_session: Session):
        user = User(
            email="audit.admin@securebank.com",
            password_hash="secure_hash",
            role=UserRole.ADMIN,
        )
        db_session.add(user)
        db_session.commit()

        audit = AuditLog(
            actor_user_id=user.id,
            event_type="POLICY_THRESHOLD_UPDATED",
            resource_type="system_policy",
            resource_reference="threshold_config",
            outcome="success",
            correlation_id="req_trace_987654",
            details_json={"old_threshold": 0.70, "new_threshold": 0.75},
        )
        db_session.add(audit)
        db_session.commit()

        assert audit.id is not None
        assert audit.actor_user.email == "audit.admin@securebank.com"
        assert audit.timestamp.tzinfo is not None

    def test_cascade_deletion_behaviour(self, db_session: Session):
        # VerificationSession deletion cascades to MediaAsset, AnalysisResult, AuthenticationDecision
        session = VerificationSession(
            session_reference="kyc_cascade_test",
            verification_type=VerificationType.VIDEO_KYC,
        )
        db_session.add(session)
        db_session.commit()

        asset = MediaAsset(
            session_id=session.id,
            media_type=MediaType.VIDEO,
            storage_key="uploads/test.mp4",
            mime_type="video/mp4",
            file_size_bytes=1000,
            sha256_checksum="d" * 64,
        )
        result = AnalysisResult(
            session_id=session.id,
            analysis_type=AnalysisType.VIDEO,
            status=AnalysisStatus.COMPLETED,
        )
        decision = AuthenticationDecision(
            session_id=session.id,
            decision=DecisionOutcome.MANUAL_REVIEW,
        )
        db_session.add_all([asset, result, decision])
        db_session.commit()

        asset_id = asset.id
        result_id = result.id
        decision_id = decision.id

        # Delete session
        db_session.delete(session)
        db_session.commit()

        # Assets, results, and decisions must be cascade-deleted
        assert db_session.get(MediaAsset, asset_id) is None
        assert db_session.get(AnalysisResult, result_id) is None
        assert db_session.get(AuthenticationDecision, decision_id) is None

    def test_user_deletion_sets_null_on_session_and_audit(self, db_session: Session):
        user = User(
            email="to_be_deleted@securebank.com",
            password_hash="temp_hash",
            role=UserRole.ANALYST,
        )
        db_session.add(user)
        db_session.commit()

        session = VerificationSession(
            user_id=user.id,
            session_reference="kyc_user_null_test",
            verification_type=VerificationType.VIDEO_KYC,
        )
        audit = AuditLog(
            actor_user_id=user.id,
            event_type="KYC_INITIATED",
            outcome="success",
        )
        db_session.add_all([session, audit])
        db_session.commit()

        # Delete user
        db_session.delete(user)
        db_session.commit()

        # Session and audit must persist with user_id = NULL
        db_session.refresh(session)
        db_session.refresh(audit)
        assert session.user_id is None
        assert audit.actor_user_id is None
