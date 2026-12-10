"""ai.common package initialization.

Provides reusable data management, integrity verification,
split planning, and tensor utilities across video, audio, and multimodal sub-engines.
"""

from pathlib import Path
import sys

# Ensure scripts directory is in sys.path for direct access to utilities
_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent.parent / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

try:
    from dataset_integrity import (
        SampleMetadata,
        DatasetIntegrityChecker,
        IntegrityValidationReport,
        calculate_sha256,
    )
    from dataset_splitter import (
        DatasetSplitter,
        SplitPlan,
        SplitResult,
        LeakageError,
    )
    from dataset_inventory import (
        DatasetInventory,
        InventoryReport,
    )

    __all__ = [
        "SampleMetadata",
        "DatasetIntegrityChecker",
        "IntegrityValidationReport",
        "calculate_sha256",
        "DatasetSplitter",
        "SplitPlan",
        "SplitResult",
        "LeakageError",
        "DatasetInventory",
        "InventoryReport",
    ]
except ImportError:
    pass
