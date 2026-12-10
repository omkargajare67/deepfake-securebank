"""Media upload orchestration, streaming chunk persistence, and transaction compensation.

Provides:
- Streaming chunk ingestion without full-payload memory buffering.
- Early size checking and progressive SHA-256 calculation.
- Filename sanitization protecting against traversal and control characters.
- Failure compensation removing disk artifacts on database or validation errors.
- Automatic quarantine cleanup for stale temporary upload files.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.config import SecuritySettings, get_settings
from backend.core.exceptions import (
    EmptyFileError,
    EntityNotFoundError,
    FileTooLargeError,
    MediaStorageError,
    MediaValidationError,
    PermissionDeniedError,
    UnsupportedMediaTypeError,
)
from backend.database.base import utc_now
from backend.database.models.media_asset import MediaAsset, MediaProcessingStatus, MediaType
from backend.database.models.user import User, UserRole
from backend.database.models.verification_session import VerificationSession
from backend.middleware.correlation_id import get_correlation_id
from backend.security.audit import record_auth_audit_event
from backend.services.media_probe import (
    AudioMetadata,
    VideoMetadata,
    execute_ffprobe_probe,
    validate_and_extract_audio_metadata,
    validate_and_extract_video_metadata,
    verify_file_signature,
)
from backend.services.storage import StorageBackend, generate_storage_key, get_storage_backend

logger = logging.getLogger("securebank.media.upload")


# ==============================================================================
# Filename Sanitization
# ==============================================================================
def sanitize_filename(filename: Optional[str], max_length: int = 255) -> str:
    """Sanitizes user-supplied filenames to eliminate path traversal and injection vectors.
    
    1. Extracts pure basename (stripping directories).
    2. Strips null bytes and control characters.
    3. Replaces dangerous characters with underscores.
    4. Truncates length while preserving file extension.
    5. Falls back to a safe default if input is empty or invalid.
    """
    if not filename or not filename.strip():
        return "unnamed_media_upload"

    # Strip directory paths
    base = os.path.basename(filename.replace("\\", "/")).strip()

    # Remove null bytes and control characters
    clean = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", base)

    # Restrict to safe character set (alphanumeric, dots, underscores, dashes)
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", clean)

    # Strip leading/trailing dots to prevent hidden files or extension truncation
    clean = clean.strip(". ")
    if not clean:
        return "unnamed_media_upload"

    # Limit maximum length preserving extension
    if len(clean) > max_length:
        if "." in clean:
            name_part, ext_part = clean.rsplit(".", 1)
            keep_len = max_length - len(ext_part) - 1
            if keep_len > 0:
                clean = f"{name_part[:keep_len]}.{ext_part}"
            else:
                clean = clean[:max_length]
        else:
            clean = clean[:max_length]

    return clean


# ==============================================================================
# Stale Temporary Upload Cleanup
# ==============================================================================
def cleanup_stale_temp_uploads(temp_dir: Optional[Path] = None, max_age_seconds: int = 3600) -> int:
    """Conservatively removes orphaned temporary files older than max_age_seconds.
    
    Guaranteed to execute strictly within the designated temp directory without recursive traversal.
    """
    settings = get_settings()
    target_dir = Path(temp_dir or settings.upload_temp_dir).resolve()

    if not target_dir.is_dir():
        return 0

    now = time.time()
    deleted_count = 0

    try:
        for entry in target_dir.iterdir():
            if entry.is_file() and entry.name.startswith("upload_") and entry.suffix == ".tmp":
                try:
                    stat = entry.stat()
                    if now - stat.st_mtime > max_age_seconds:
                        entry.unlink(missing_ok=True)
                        deleted_count += 1
                except (OSError, PermissionError):
                    continue
    except Exception as exc:
        logger.warning("Error during stale temporary file cleanup: %s", str(exc))

    return deleted_count


# ==============================================================================
# Streaming Upload & Ingestion Service
# ==============================================================================
class MediaUploadService:
    """Orchestrates streaming upload ingestion, media probing, and atomic database persistence."""

    def __init__(
        self,
        storage_backend: Optional[StorageBackend] = None,
        settings: Optional[SecuritySettings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.storage = storage_backend or get_storage_backend()
        self.temp_dir = Path(self.settings.upload_temp_dir).resolve()
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    def _verify_session_authorization(
        self,
        db: Session,
        session_id: uuid.UUID,
        current_user: User,
    ) -> VerificationSession:
        """Verifies session existence and checks user access permissions."""
        session = db.execute(
            select(VerificationSession).where(VerificationSession.id == session_id)
        ).scalar_one_or_none()

        if not session:
            cid = get_correlation_id()
            logger.warning(
                "Upload rejected: Verification session %s not found [req:%s]",
                session_id,
                cid,
            )
            raise EntityNotFoundError(f"Verification session '{session_id}' not found.")

        # Enforce Ownership or Admin/Officer authorization
        is_owner = session.user_id == current_user.id
        is_privileged = current_user.role in (UserRole.ADMIN, UserRole.OFFICER)

        if not is_owner and not is_privileged:
            cid = get_correlation_id()
            logger.warning(
                "Unauthorized media upload attempt on session %s by user %s [req:%s]",
                session_id,
                current_user.id,
                cid,
            )
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_media_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                details={
                    "session_id": str(session_id),
                    "reason": "cross_user_session_access_denied",
                },
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission for this verification session.")

        return session

    async def ingest_media_upload(
        self,
        db: Session,
        upload_file: UploadFile,
        session_id: uuid.UUID,
        media_type: MediaType,
        current_user: User,
    ) -> MediaAsset:
        """Streams, validates, and persists a media asset for an authorized verification session."""
        cid = get_correlation_id()
        logger.info(
            "Media upload initiated [session:%s, type:%s, user:%s, req:%s]",
            session_id,
            media_type.value,
            current_user.id,
            cid,
        )

        # 1. Authorize session access
        session = self._verify_session_authorization(db, session_id, current_user)

        # 2. Sanitize and validate filename / extension
        original_name = sanitize_filename(upload_file.filename)
        ext = original_name.rsplit(".", 1)[-1].lower() if "." in original_name else ""

        if media_type == MediaType.VIDEO:
            allowed = self.settings.allowed_video_extensions
            max_size = self.settings.max_video_upload_size_bytes
        else:
            allowed = self.settings.allowed_audio_extensions
            max_size = self.settings.max_audio_upload_size_bytes

        if not ext or ext not in allowed:
            logger.warning(
                "Upload rejected: Unsupported extension '%s' for %s [req:%s]",
                ext,
                media_type.value,
                cid,
            )
            raise UnsupportedMediaTypeError(
                f"Unsupported {media_type.value} format '.{ext}'. Allowed formats: {allowed}"
            )

        # 3. Stream upload payload to quarantine temp file
        temp_file_path = self.temp_dir / f"upload_{uuid.uuid4().hex}.tmp"
        hasher = hashlib.sha256()
        total_bytes = 0
        chunk_size = self.settings.upload_chunk_size_bytes

        staged_storage_key: Optional[str] = None
        created_asset_id = uuid.uuid4()

        try:
            with open(temp_file_path, "wb") as f_out:
                while True:
                    chunk = await upload_file.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_size:
                        limit_mib = round(max_size / (1024 * 1024), 2)
                        logger.warning(
                            "Upload rejected: File size exceeded limit of %s MiB [req:%s]",
                            limit_mib,
                            cid,
                        )
                        raise FileTooLargeError(
                            f"Uploaded file exceeds the maximum permitted {media_type.value} limit of {limit_mib} MiB."
                        )
                    hasher.update(chunk)
                    f_out.write(chunk)

            if total_bytes == 0:
                logger.warning("Upload rejected: Empty file received [req:%s]", cid)
                raise EmptyFileError("Uploaded file is empty (0 bytes).")

            sha256_checksum = hasher.hexdigest()

            # 4. Verify magic-byte container signature
            verify_file_signature(temp_file_path, ext)

            # 5. Media probe and structural metadata extraction
            probe_data = execute_ffprobe_probe(temp_file_path, self.settings)

            if media_type == MediaType.VIDEO:
                normalized_meta: VideoMetadata = validate_and_extract_video_metadata(
                    probe_data=probe_data,
                    file_size_bytes=total_bytes,
                    sha256_checksum=sha256_checksum,
                    settings=self.settings,
                )
                duration_val = normalized_meta.duration_seconds
                meta_dict = normalized_meta.to_dict()
            else:
                normalized_audio_meta: AudioMetadata = validate_and_extract_audio_metadata(
                    probe_data=probe_data,
                    file_size_bytes=total_bytes,
                    sha256_checksum=sha256_checksum,
                    settings=self.settings,
                )
                duration_val = normalized_audio_meta.duration_seconds
                meta_dict = normalized_audio_meta.to_dict()

            # 6. Atomic promotion to permanent storage
            staged_storage_key = generate_storage_key(
                session_id=session.id,
                asset_id=created_asset_id,
                extension=ext,
                media_type=media_type.value,
            )
            self.storage.save_file(temp_file_path, staged_storage_key)

            # 7. Database record persistence
            content_type = upload_file.content_type or f"{media_type.value}/{ext}"
            media_asset = MediaAsset(
                id=created_asset_id,
                session_id=session.id,
                media_type=media_type,
                storage_key=staged_storage_key,
                original_filename=original_name,
                mime_type=content_type,
                file_size_bytes=total_bytes,
                sha256_checksum=sha256_checksum,
                duration_seconds=duration_val,
                processing_status=MediaProcessingStatus.READY,
                media_metadata=meta_dict,
                validated_at=utc_now(),
            )
            db.add(media_asset)
            db.commit()
            db.refresh(media_asset)

            logger.info(
                "Upload completed successfully [asset_id:%s, session:%s, bytes:%d, req:%s]",
                media_asset.id,
                session.id,
                total_bytes,
                cid,
            )
            return media_asset

        except Exception as exc:
            # Failure compensation: clean up staged permanent file if created before DB commit failure
            if staged_storage_key and self.storage.exists(staged_storage_key):
                try:
                    self.storage.delete_file(staged_storage_key)
                except Exception as cleanup_err:
                    logger.error("Failed to compensate storage artifact %s: %s", staged_storage_key, str(cleanup_err))

            logger.warning("Media upload pipeline failed: %s [req:%s]", str(exc), cid)
            raise

        finally:
            # Always ensure temporary upload file is removed
            if temp_file_path.exists():
                try:
                    temp_file_path.unlink(missing_ok=True)
                except Exception:
                    pass
            # Close underlying file handle
            await upload_file.close()

    def delete_media_asset(
        self,
        db: Session,
        asset_id: uuid.UUID,
        current_user: User,
    ) -> Tuple[bool, str]:
        """Deletes media asset from storage and database enforcing ownership and RBAC."""
        cid = get_correlation_id()
        asset = db.execute(select(MediaAsset).where(MediaAsset.id == asset_id)).scalar_one_or_none()
        if not asset:
            logger.warning("Media deletion failed: asset %s not found [req:%s]", asset_id, cid)
            raise EntityNotFoundError(f"Media asset '{asset_id}' not found.")

        session = asset.session
        is_owner = session.user_id == current_user.id if session else False
        is_admin = current_user.role == UserRole.ADMIN

        if not is_owner and not is_admin:
            logger.warning(
                "Unauthorized media deletion attempt on asset %s by user %s [req:%s]",
                asset_id,
                current_user.id,
                cid,
            )
            record_auth_audit_event(
                db=db,
                event_type="unauthorized_media_access_attempt",
                outcome="failure",
                actor_user_id=current_user.id,
                details={"asset_id": str(asset_id), "action": "delete"},
            )
            raise PermissionDeniedError("Access forbidden: you do not have permission to delete this media asset.")

        storage_key = asset.storage_key
        try:
            # 1. Remove file from storage
            file_deleted = self.storage.delete_file(storage_key)

            # 2. Remove database record
            db.delete(asset)
            db.commit()

            logger.info("Media asset %s deleted successfully [req:%s]", asset_id, cid)
            return True, "Media asset successfully deleted."
        except Exception as exc:
            db.rollback()
            logger.error("Media deletion failure on asset %s: %s [req:%s]", asset_id, str(exc), cid)
            raise MediaStorageError("Failed to delete media asset due to a system error.") from exc
