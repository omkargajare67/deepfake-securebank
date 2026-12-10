#!/usr/bin/env python3
"""DeepFake SecureBank — Dataset Inventory Utility.

Scans dataset directories to identify file types, calculate storage consumption,
detect missing directories, and highlight zero-byte or unreadable files.
Designed for memory-efficient streaming traversal using only standard library modules.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set

# Standard categorization of supported forensic media types
EXTENSION_MAP = {
    "video": {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"},
    "audio": {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"},
    "metadata": {".json", ".csv", ".tsv", ".txt", ".yaml", ".yml"},
    "archive": {".zip", ".tar", ".gz", ".7z", ".rar", ".bz2"},
}

EXPECTED_DATASET_DIRS = [
    "datasets/raw",
    "datasets/processed",
    "datasets/manifests",
    "datasets/metadata",
]


@dataclass
class DirectoryStats:
    total_files: int = 0
    total_bytes: int = 0
    category_counts: Dict[str, int] = field(
        default_factory=lambda: {"video": 0, "audio": 0, "metadata": 0, "archive": 0, "other": 0}
    )
    extension_counts: Dict[str, int] = field(default_factory=dict)
    zero_byte_files: List[str] = field(default_factory=list)
    unreadable_files: List[str] = field(default_factory=list)


@dataclass
class InventoryReport:
    root_path: str
    scan_timestamp: str
    overall: DirectoryStats = field(default_factory=DirectoryStats)
    directory_breakdown: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    missing_expected_dirs: List[str] = field(default_factory=list)
    empty_expected_dirs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        # Convert byte counts to human readable strings as well
        data["overall"]["total_size_human"] = format_bytes(self.overall.total_bytes)
        return data


def format_bytes(size_bytes: int) -> str:
    """Format bytes into human-readable units (B, KB, MB, GB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    for unit in ["KB", "MB", "GB", "TB"]:
        size_bytes /= 1024.0
        if size_bytes < 1024.0 or unit == "TB":
            return f"{size_bytes:.2f} {unit}"
    return f"{size_bytes:.2f} TB"


def classify_extension(ext: str) -> str:
    """Classify file extension into a media category."""
    ext_lower = ext.lower()
    for cat, exts in EXTENSION_MAP.items():
        if ext_lower in exts:
            return cat
    return "other"


class DatasetInventory:
    """Streaming, memory-safe directory scanner for forensic datasets."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir).resolve()

    def scan(self) -> InventoryReport:
        import datetime

        now_str = datetime.datetime.now(datetime.timezone.utc).isoformat()
        report = InventoryReport(
            root_path=str(self.root_dir),
            scan_timestamp=now_str,
        )

        # Check standard expected directories
        for exp_rel in EXPECTED_DATASET_DIRS:
            exp_path = (self.root_dir / exp_rel) if not str(self.root_dir).endswith("datasets") else (self.root_dir.parent / exp_rel)
            if not exp_path.exists():
                report.missing_expected_dirs.append(exp_rel)
            else:
                # Check if it only contains .gitkeep or is completely empty
                try:
                    entries = [e.name for e in os.scandir(exp_path)]
                    non_keep = [e for e in entries if e != ".gitkeep"]
                    if len(non_keep) == 0:
                        report.empty_expected_dirs.append(exp_rel)
                except OSError:
                    report.missing_expected_dirs.append(exp_rel)

        if not self.root_dir.exists():
            return report

        # Streaming traversal via os.scandir to prevent loading huge file lists into memory
        self._traverse(self.root_dir, report)
        return report

    def _traverse(self, current_dir: Path, report: InventoryReport) -> None:
        try:
            with os.scandir(current_dir) as iterator:
                for entry in iterator:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            self._traverse(Path(entry.path), report)
                        elif entry.is_file(follow_symlinks=False):
                            self._record_file(entry, report)
                    except (PermissionError, OSError) as err:
                        rel_path = str(Path(entry.path).relative_to(self.root_dir)).replace("\\", "/")
                        report.overall.unreadable_files.append(f"{rel_path} ({err})")
        except (PermissionError, OSError) as err:
            rel_path = str(current_dir.relative_to(self.root_dir)).replace("\\", "/")
            report.overall.unreadable_files.append(f"Directory {rel_path} ({err})")

    def _record_file(self, entry: os.DirEntry, report: InventoryReport) -> None:
        # Ignore .git directory contents if encountered
        if ".git" in entry.path:
            return

        name = entry.name
        # Skip gitkeep files from zero-byte warnings
        is_gitkeep = name == ".gitkeep"

        try:
            stat_res = entry.stat()
            file_size = stat_res.st_size
        except (PermissionError, OSError) as err:
            try:
                rel = str(Path(entry.path).relative_to(self.root_dir)).replace("\\", "/")
            except ValueError:
                rel = entry.path
            report.overall.unreadable_files.append(f"{rel} ({err})")
            return

        ext = Path(name).suffix.lower()
        cat = classify_extension(ext)

        # Update overall stats
        report.overall.total_files += 1
        report.overall.total_bytes += file_size
        report.overall.category_counts[cat] = report.overall.category_counts.get(cat, 0) + 1
        report.overall.extension_counts[ext] = report.overall.extension_counts.get(ext, 0) + 1

        try:
            rel_path = str(Path(entry.path).relative_to(self.root_dir)).replace("\\", "/")
        except ValueError:
            rel_path = entry.path

        if file_size == 0 and not is_gitkeep:
            report.overall.zero_byte_files.append(rel_path)

        # Directory-level grouping (top-level subfolder inside root)
        try:
            parts = Path(entry.path).relative_to(self.root_dir).parts
            top_dir = parts[0] if len(parts) > 1 else "."
        except ValueError:
            top_dir = "."

        if top_dir not in report.directory_breakdown:
            report.directory_breakdown[top_dir] = {
                "files": 0,
                "bytes": 0,
                "categories": {"video": 0, "audio": 0, "metadata": 0, "archive": 0, "other": 0},
            }
        dir_stat = report.directory_breakdown[top_dir]
        dir_stat["files"] += 1
        dir_stat["bytes"] += file_size
        dir_stat["categories"][cat] = dir_stat["categories"].get(cat, 0) + 1


def render_human_summary(report: InventoryReport) -> str:
    """Generate a clean ASCII table summary of the inventory."""
    lines = [
        "=" * 70,
        "DEEPFAKE SECUREBANK -- DATASET INVENTORY SUMMARY",
        "=" * 70,
        f"Scanned Root Path : {report.root_path}",
        f"Timestamp (UTC)   : {report.scan_timestamp}",
        f"Total Files       : {report.overall.total_files}",
        f"Total Storage     : {format_bytes(report.overall.total_bytes)} ({report.overall.total_bytes} bytes)",
        "-" * 70,
        "MEDIA CATEGORY BREAKDOWN:",
    ]
    for cat, count in sorted(report.overall.category_counts.items()):
        lines.append(f"  - {cat.capitalize():<12}: {count:>6} files")

    lines.append("-" * 70)
    lines.append("TOP EXTENSIONS:")
    sorted_exts = sorted(report.overall.extension_counts.items(), key=lambda x: x[1], reverse=True)[:8]
    for ext, count in sorted_exts:
        display_ext = ext if ext else "[no ext]"
        lines.append(f"  - {display_ext:<12}: {count:>6} files")

    if report.directory_breakdown:
        lines.append("-" * 70)
        lines.append("DIRECTORY BREAKDOWN:")
        for dirname, stats in sorted(report.directory_breakdown.items()):
            size_str = format_bytes(stats["bytes"])
            lines.append(f"  - {dirname:<20}: {stats['files']:>5} files | {size_str}")

    if report.empty_expected_dirs:
        lines.append("-" * 70)
        lines.append(f"EMPTY EXPECTED DIRECTORIES ({len(report.empty_expected_dirs)}):")
        for d in report.empty_expected_dirs:
            lines.append(f"  ! {d} (contains only .gitkeep)")

    if report.missing_expected_dirs:
        lines.append("-" * 70)
        lines.append(f"MISSING DIRECTORIES ({len(report.missing_expected_dirs)}):")
        for d in report.missing_expected_dirs:
            lines.append(f"  X {d}")

    if report.overall.zero_byte_files:
        lines.append("-" * 70)
        lines.append(f"ZERO-BYTE ANOMALIES DETECTED ({len(report.overall.zero_byte_files)}):")
        for z in report.overall.zero_byte_files[:5]:
            lines.append(f"  * {z}")
        if len(report.overall.zero_byte_files) > 5:
            lines.append(f"  ... and {len(report.overall.zero_byte_files) - 5} more")

    if report.overall.unreadable_files:
        lines.append("-" * 70)
        lines.append(f"UNREADABLE FILE ANOMALIES ({len(report.overall.unreadable_files)}):")
        for u in report.overall.unreadable_files[:5]:
            lines.append(f"  * {u}")

    lines.append("=" * 70)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Inspect and inventory dataset directories.")
    parser.add_argument(
        "--target-dir",
        "-d",
        default="datasets",
        help="Target dataset directory to scan (default: 'datasets')",
    )
    parser.add_argument(
        "--json-out",
        "-o",
        default=None,
        help="Optional path to output JSON report",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress human-readable summary output",
    )

    args = parser.parse_args()
    scanner = DatasetInventory(args.target_dir)
    report = scanner.scan()

    if not args.quiet:
        print(render_human_summary(report))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2)
        print(f"\nMachine-readable JSON report written to: {out_path}")


if __name__ == "__main__":
    main()
