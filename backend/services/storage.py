"""Storage abstraction and sandboxed local filesystem implementation for DeepFake SecureBank.

Provides:
- Abstract StorageBackend contract for decoupled media persistence.
- Hardened LocalStorageBackend with path traversal defense, atomic promotion, and permissions.
- Server-generated opaque storage keys protecting against client-controlled paths.
"""

from __future__ import annotations

import abc
import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from backend.core.config import get_settings
from backend.core.exceptions import MediaStorageError


class StorageBackend(abc.ABC):
    """Abstract interface defining operations for persistent media asset storage."""

    @abc.abstractmethod
    def save_file(self, source_path: Path, storage_key: str) -> None:
        """Atomically promotes or writes a source file into persistent storage at storage_key."""
        raise NotImplementedError

    @abc.abstractmethod
    def delete_file(self, storage_key: str) -> bool:
        """Removes the file corresponding to storage_key. Returns True if deleted, False if not found."""
        raise NotImplementedError

    @abc.abstractmethod
    def exists(self, storage_key: str) -> bool:
        """Checks if an asset exists at storage_key."""
        raise NotImplementedError

    @abc.abstractmethod
    def get_absolute_path(self, storage_key: str) -> Path:
        """Resolves storage_key to a local filesystem Path for internal processing.
        
        CRITICAL: Never expose this path directly to API clients or logs.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_file_size(self, storage_key: str) -> int:
        """Returns the size of the stored asset in bytes."""
        raise NotImplementedError


class LocalStorageBackend(StorageBackend):
    """Local filesystem storage backend enforcing strict directory sandboxing and atomic promotion."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir).resolve()
        # Ensure root directory exists with restrictive permissions
        self.base_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.base_dir, 0o700)
        except (OSError, NotImplementedError):
            pass

    def _resolve_safe_path(self, storage_key: str) -> Path:
        """Resolves and validates that storage_key remains strictly sandboxed within base_dir."""
        if not storage_key or not storage_key.strip():
            raise MediaStorageError("Storage key cannot be empty.")

        # Reject path traversal patterns and drive escapes
        clean_key = storage_key.replace("\\", "/").strip().lstrip("/")
        if ":" in clean_key or ".." in clean_key.split("/"):
            raise MediaStorageError("Path traversal or storage escape attempt detected.")

        target = (self.base_dir / clean_key).resolve()

        # Enforce that target is strictly within base_dir
        try:
            target.relative_to(self.base_dir)
        except ValueError as exc:
            raise MediaStorageError("Storage path escape detected: target lies outside media storage root.") from exc

        return target

    def save_file(self, source_path: Path, storage_key: str) -> None:
        """Atomically moves source_path into storage_key."""
        if not source_path.is_file():
            raise MediaStorageError(f"Source file does not exist for promotion: {source_path.name}")

        target_path = self._resolve_safe_path(storage_key)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            # Atomic move within same filesystem
            os.replace(source_path, target_path)
        except OSError:
            # Cross-device link fallback (e.g. /tmp on separate mount from storage)
            try:
                shutil.copy2(source_path, target_path)
                source_path.unlink(missing_ok=True)
            except Exception as exc:
                if target_path.exists():
                    target_path.unlink(missing_ok=True)
                raise MediaStorageError(f"Failed to persist media asset to storage: {str(exc)}") from exc

        # Set restrictive read/write permissions on the stored asset
        try:
            os.chmod(target_path, 0o600)
        except (OSError, NotImplementedError):
            pass

    def delete_file(self, storage_key: str) -> bool:
        """Deletes a stored asset and cleans up empty parent directories."""
        try:
            target_path = self._resolve_safe_path(storage_key)
        except MediaStorageError:
            return False

        if not target_path.is_file():
            return False

        try:
            target_path.unlink(missing_ok=True)
            # Prune empty parent directories up to base_dir
            parent = target_path.parent
            while parent != self.base_dir and parent.is_relative_to(self.base_dir):
                try:
                    if not any(parent.iterdir()):
                        parent.rmdir()
                        parent = parent.parent
                    else:
                        break
                except OSError:
                    break
            return True
        except Exception as exc:
            raise MediaStorageError(f"Failed to delete media asset: {str(exc)}") from exc

    def exists(self, storage_key: str) -> bool:
        """Checks if file exists at validated storage_key."""
        try:
            target_path = self._resolve_safe_path(storage_key)
            return target_path.is_file()
        except MediaStorageError:
            return False

    def get_absolute_path(self, storage_key: str) -> Path:
        """Returns validated absolute path for internal processing."""
        return self._resolve_safe_path(storage_key)

    def get_file_size(self, storage_key: str) -> int:
        """Returns size in bytes of the asset."""
        target_path = self._resolve_safe_path(storage_key)
        if not target_path.is_file():
            raise MediaStorageError("Asset does not exist in storage.")
        return target_path.stat().st_size


def generate_storage_key(session_id: uuid.UUID, asset_id: uuid.UUID, extension: str, media_type: str = "media") -> str:
    """Generates an opaque, server-controlled relative storage key."""
    clean_ext = extension.strip().lstrip(".").lower()
    clean_type = media_type.strip().lower()
    return f"{clean_type}/{session_id.hex}/{asset_id.hex}.{clean_ext}"


_storage_backend_instance: Optional[StorageBackend] = None


def get_storage_backend() -> StorageBackend:
    """Provides a singleton instance of the configured StorageBackend."""
    global _storage_backend_instance
    if _storage_backend_instance is None:
        settings = get_settings()
        _storage_backend_instance = LocalStorageBackend(base_dir=settings.media_storage_root)
    return _storage_backend_instance
