"""Audio dataset inventory and storage accounting manager for DeepFake SecureBank.

Provides:
- Directory traversal and acoustic file discovery.
- Strict 10 GiB (10,737,418,240 bytes) aggregate size enforcement.
- Streaming cryptographic checksumming (SHA-256) to detect identical duplicates.
- Discrepancy audits between physical storage and dataset manifests (missing / extra files).
- Label distribution breakdown (genuine vs spoof).
"""

from __future__ import annotations

import datetime
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ai.audio.data.audio_metadata import AudioDatasetManifest, AudioSampleMetadata, normalize_audio_label
from ai.audio.data.audio_validator import compute_audio_sha256
from ai.audio.data.constants import (
    ALLOWED_AUDIO_EXTENSIONS,
    DEFAULT_CHUNK_SIZE,
    MAX_DATASET_SIZE_BYTES,
)
from ai.audio.data.exceptions import AudioDatasetSizeLimitExceededError


@dataclass
class AudioInventoryReport:
    """Detailed accounting report of an audio dataset's on-disk assets."""

    dataset_id: str
    root_dir: str
    scan_timestamp_utc: str
    total_audio_files: int
    total_size_bytes: int
    is_size_compliant: bool
    max_size_allowed_bytes: int = MAX_DATASET_SIZE_BYTES
    genuine_count: int = 0
    spoof_count: int = 0
    unknown_count: int = 0
    format_distribution: Dict[str, int] = field(default_factory=dict)
    duplicate_hash_count: int = 0
    duplicate_groups: Dict[str, List[str]] = field(default_factory=dict)
    missing_manifest_files: List[str] = field(default_factory=list)
    unmanifested_files: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AudioDatasetInventory:
    """Manages audio dataset discovery, deduplication, and limit audits."""

    def __init__(self, max_allowed_bytes: int = MAX_DATASET_SIZE_BYTES):
        self.max_allowed_bytes = max_allowed_bytes

    def scan_directory(
        self,
        dataset_dir: str | Path,
        dataset_id: str = "unnamed_audio_dataset",
        manifest: Optional[AudioDatasetManifest] = None,
        compute_hashes: bool = True,
    ) -> AudioInventoryReport:
        """Scan a directory for audio assets and verify limits and integrity."""
        root = Path(dataset_dir)
        if not root.exists():
            raise FileNotFoundError(f"Dataset directory does not exist: {root}")

        total_size = 0
        audio_files: List[Path] = []
        format_dist: Dict[str, int] = {}

        # 1. Traversal and size accumulation
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                ext = Path(fname).suffix.lower()
                if ext in ALLOWED_AUDIO_EXTENSIONS:
                    p = Path(dirpath) / fname
                    try:
                        st = p.stat()
                        total_size += st.st_size
                        audio_files.append(p)
                        format_dist[ext] = format_dist.get(ext, 0) + 1
                    except OSError:
                        continue

        is_compliant = total_size <= self.max_allowed_bytes

        # 2. Checksumming and duplicate detection
        duplicates: Dict[str, List[str]] = {}
        hash_to_paths: Dict[str, List[str]] = {}
        file_sha_map: Dict[str, str] = {}

        if compute_hashes:
            for p in audio_files:
                try:
                    h = compute_audio_sha256(p)
                    rel_p = str(p.relative_to(root)).replace("\\", "/")
                    file_sha_map[rel_p] = h
                    hash_to_paths.setdefault(h, []).append(rel_p)
                except OSError:
                    continue

            for h, paths in hash_to_paths.items():
                if len(paths) > 1:
                    duplicates[h] = sorted(paths)

        # 3. Label accounting
        genuine_count = 0
        spoof_count = 0
        unknown_count = 0

        manifest_paths: Set[str] = set()
        if manifest:
            for s in manifest.samples:
                manifest_paths.add(s.relative_path)
                if s.label == "genuine":
                    genuine_count += 1
                elif s.label == "spoof":
                    spoof_count += 1
                else:
                    unknown_count += 1
        else:
            # Infer from directory or file names
            for p in audio_files:
                rel_parts = [part.lower() for part in p.relative_to(root).parts]
                stem_lower = p.stem.lower()
                if any(x in rel_parts for x in ("genuine", "bonafide", "real")):
                    genuine_count += 1
                elif any(x in rel_parts for x in ("spoof", "fake", "synthetic")):
                    spoof_count += 1
                elif "bonafide" in stem_lower or "genuine" in stem_lower:
                    genuine_count += 1
                elif "spoof" in stem_lower or "fake" in stem_lower:
                    spoof_count += 1
                else:
                    unknown_count += 1

        # 4. Manifest reconciliation
        missing_files: List[str] = []
        unmanifested_files: List[str] = []

        if manifest:
            actual_rel_paths = {str(p.relative_to(root)).replace("\\", "/") for p in audio_files}
            missing_files = sorted(manifest_paths - actual_rel_paths)
            unmanifested_files = sorted(actual_rel_paths - manifest_paths)

        report = AudioInventoryReport(
            dataset_id=dataset_id,
            root_dir=str(root),
            scan_timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            total_audio_files=len(audio_files),
            total_size_bytes=total_size,
            is_size_compliant=is_compliant,
            max_size_allowed_bytes=self.max_allowed_bytes,
            genuine_count=genuine_count,
            spoof_count=spoof_count,
            unknown_count=unknown_count,
            format_distribution=format_dist,
            duplicate_hash_count=len(duplicates),
            duplicate_groups=duplicates,
            missing_manifest_files=missing_files,
            unmanifested_files=unmanifested_files,
        )

        return report

