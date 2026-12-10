"""Command-line utility for generating validated, speaker-disjoint audio dataset manifests.

Usage:
    python scripts/generate_audio_manifest.py \\
        --dataset-dir datasets/raw/audio_sample \\
        --dataset-id audio_kyc_v1 \\
        --output-manifest datasets/manifests/audio_kyc_v1_manifest.json \\
        --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.audio.data.audio_metadata import (
    AudioDatasetManifest,
    AudioSampleMetadata,
    normalize_audio_label,
    save_manifest,
)
from ai.audio.data.audio_splitter import AudioDatasetSplitter, AudioSplitPlan
from ai.audio.data.audio_validator import AudioDatasetValidator, compute_audio_sha256
from ai.audio.data.constants import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_DATASET_SIZE_BYTES,
)
from ai.audio.data.exceptions import (
    AudioDatasetSizeLimitExceededError,
    AudioValidationError,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("securebank.scripts.audio_manifest")


def load_label_protocol(labels_file: Path) -> Dict[str, Dict[str, str]]:
    """Parse protocol/label file (TSV, CSV, or whitespace-delimited ASVspoof protocol).
    
    Returns a dict mapping normalized stem/filename to {'label': ..., 'speaker_id': ..., 'attack_type': ...}
    """
    label_map: Dict[str, Dict[str, str]] = {}
    if not labels_file.is_file():
        logger.warning(f"Label file not found: {labels_file}")
        return label_map

    with open(labels_file, "r", encoding="utf-8") as f:
        # Check first line
        first_line = f.readline().strip()
        f.seek(0)

        if "," in first_line:
            # CSV format
            reader = csv.DictReader(f)
            for row in reader:
                fname = row.get("filename") or row.get("sample_id") or row.get("file") or ""
                key = Path(fname).stem.lower()
                raw_label = row.get("label", "genuine")
                spk = row.get("speaker_id") or row.get("speaker") or "unknown"
                atk = row.get("attack_type") or row.get("attack") or "unknown"
                label_map[key] = {
                    "label": normalize_audio_label(raw_label),
                    "speaker_id": spk,
                    "attack_type": atk,
                }
        else:
            # Whitespace / tab delimited (ASVspoof standard format: SPEAKER FILE_ID ATTACK_TYPE - KEY)
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) >= 5:
                    # ASVspoof format: [0]=speaker, [1]=file_id, [2]=env/system, [3]=attack_key, [4]=key (bonafide/spoof)
                    spk = parts[0]
                    file_id = Path(parts[1]).stem.lower()
                    atk = parts[3]
                    raw_label = parts[4]
                    label_map[file_id] = {
                        "label": normalize_audio_label(raw_label),
                        "speaker_id": spk,
                        "attack_type": atk,
                    }
                elif len(parts) >= 2:
                    file_id = Path(parts[0]).stem.lower()
                    raw_label = parts[1]
                    label_map[file_id] = {
                        "label": normalize_audio_label(raw_label),
                        "speaker_id": "unknown",
                        "attack_type": "unknown",
                    }

    logger.info(f"Loaded protocol mapping with {len(label_map)} entries from {labels_file.name}")
    return label_map


def build_audio_manifest(
    dataset_dir: str | Path,
    dataset_id: str,
    output_manifest: Optional[str | Path] = None,
    labels_file: Optional[str | Path] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    skip_audio_validation: bool = False,
) -> AudioDatasetManifest:
    """Scan audio directory, validate files, partition by speaker, and emit manifest."""
    root = Path(dataset_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory does not exist: {root}")

    # 1. Discover all audio files and check preliminary size
    audio_files: List[Path] = []
    total_raw_bytes = 0

    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext in ALLOWED_AUDIO_EXTENSIONS:
                p = Path(dirpath) / fname
                sz = p.stat().st_size
                total_raw_bytes += sz
                audio_files.append(p)

    logger.info(f"Discovered {len(audio_files)} audio files totaling {total_raw_bytes:,} bytes.")

    if total_raw_bytes > MAX_DATASET_SIZE_BYTES:
        raise AudioDatasetSizeLimitExceededError(
            f"Dataset size ({total_raw_bytes:,} bytes) exceeds the mandatory 10 GiB limit "
            f"({MAX_DATASET_SIZE_BYTES:,} bytes). Acquisition/manifest generation rejected."
        )

    # 2. Parse protocol/labels if provided
    label_map: Dict[str, Dict[str, str]] = {}
    if labels_file:
        label_map = load_label_protocol(Path(labels_file))

    # 3. Validate audio files and extract metadata
    validator = AudioDatasetValidator()
    samples: List[AudioSampleMetadata] = []

    for fpath in audio_files:
        rel_path = str(fpath.relative_to(root)).replace("\\", "/")
        stem_lower = fpath.stem.lower()

        # Check protocol or infer
        proto = label_map.get(stem_lower, {})
        if proto:
            label = proto["label"]
            speaker_id = proto["speaker_id"]
            attack_type = proto["attack_type"]
        else:
            # Infer from path
            rel_lower = rel_path.lower()
            if any(k in rel_lower for k in ("genuine", "bonafide", "real")):
                label = "genuine"
                attack_type = "bonafide"
            elif any(k in rel_lower for k in ("spoof", "fake", "synthetic")):
                label = "spoof"
                attack_type = "spoof"
            else:
                label = "genuine"
                attack_type = "unknown"

            # Speaker ID inference from parent directory or filename prefix
            parts = Path(rel_path).parts
            if len(parts) > 1 and parts[0].lower() not in ("genuine", "spoof", "bonafide", "fake"):
                speaker_id = parts[0]
            elif "_" in fpath.stem:
                speaker_id = fpath.stem.split("_")[0]
            else:
                speaker_id = "unknown"

        if not skip_audio_validation:
            res = validator.validate_file(fpath)
            if not res.is_valid:
                logger.warning(f"Skipping invalid/corrupt audio file {rel_path}: {res.error_message}")
                continue
            sr = res.sample_rate
            dur = res.duration_seconds
            channels = res.num_channels
            codec = res.codec or "pcm_s16le"
            sha256 = res.sha256_hash
            file_size = res.file_size_bytes
        else:
            sr = 16000
            dur = 3.0
            channels = 1
            codec = "pcm_s16le"
            sha256 = compute_audio_sha256(fpath)
            file_size = fpath.stat().st_size

        sample_meta = AudioSampleMetadata(
            sample_id=fpath.stem,
            dataset_id=dataset_id,
            relative_path=rel_path,
            label=label,
            speaker_id=speaker_id,
            attack_type=attack_type,
            sample_rate=sr,
            duration_seconds=dur,
            num_channels=channels,
            codec=codec,
            file_size_bytes=file_size,
            sha256=sha256,
            group_id=speaker_id if speaker_id != "unknown" else fpath.stem,
        )
        samples.append(sample_meta)

    # 4. Speaker-disjoint splitting
    splitter = AudioDatasetSplitter(
        AudioSplitPlan(
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=seed,
        )
    )
    split_res = splitter.split(samples)
    all_assigned = split_res.train_samples + split_res.val_samples + split_res.test_samples

    # 5. Build manifest
    manifest = AudioDatasetManifest(
        dataset_id=dataset_id,
        version="1.0.0",
        total_samples=len(all_assigned),
        total_size_bytes=sum(s.file_size_bytes for s in all_assigned),
        samples=all_assigned,
        metadata={
            "source_directory": str(root),
            "split_seed": seed,
            "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            "stats": split_res.stats,
        },
    )

    # 6. Save manifest
    if output_manifest:
        out_p = Path(output_manifest)
    else:
        out_p = PROJECT_ROOT / "datasets" / "manifests" / f"{dataset_id}_manifest.json"

    save_manifest(manifest, out_p)
    logger.info(f"Manifest written successfully to {out_p}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate validated, speaker-disjoint audio dataset manifest.")
    parser.add_argument("--dataset-dir", required=True, help="Root directory containing audio files.")
    parser.add_argument("--dataset-id", required=True, help="Unique identifier for dataset.")
    parser.add_argument("--output-manifest", help="Target path for manifest JSON.")
    parser.add_argument("--labels-file", help="Path to protocol/labels file (CSV/TSV/ASVspoof text).")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train ratio (default: 0.70).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation ratio (default: 0.15).")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test ratio (default: 0.15).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    parser.add_argument("--skip-audio-validation", action="store_true", help="Skip deep audio container decoding.")

    args = parser.parse_args()

    try:
        manifest = build_audio_manifest(
            dataset_dir=args.dataset_dir,
            dataset_id=args.dataset_id,
            output_manifest=args.output_manifest,
            labels_file=args.labels_file,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            skip_audio_validation=args.skip_audio_validation,
        )
        print("\n=== AUDIO DATASET MANIFEST GENERATION SUMMARY ===")
        print(f"Dataset ID:         {manifest.dataset_id}")
        print(f"Total Samples:      {manifest.total_samples}")
        print(f"Total Size:         {manifest.total_size_bytes:,} bytes ({manifest.total_size_bytes / (1024**3):.4f} GiB)")
        print(f"10 GiB Compliant:   {manifest.total_size_bytes <= MAX_DATASET_SIZE_BYTES}")
        print(f"Labels:             {manifest.label_distribution}")
        print(f"Splits:             {manifest.split_distribution}")
        print(f"Distinct Speakers:  {len(manifest.speaker_distribution)}")
        print("================================================\n")
        return 0
    except Exception as exc:
        logger.error(f"Failed to generate audio manifest: {exc}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

