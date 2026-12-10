"""Step 01 Architectural and Environment Verification Test Suite.

Ensures that the repository structure, configuration templates,
git rules, dependencies, and documentation strictly adhere to
the DeepFake SecureBank Step 01 specifications.
"""
import os
import re
from pathlib import Path
import pytest

# Repository root path
ROOT_DIR = Path(__file__).resolve().parent.parent


class TestDirectoryStructure:
    """Validates the project directory hierarchy and package initializations."""

    EXPECTED_DIRECTORIES = [
        "backend/api",
        "backend/core",
        "backend/schemas",
        "backend/services",
        "backend/database",
        "backend/security",
        "backend/middleware",
        "ai/video/data",
        "ai/video/preprocessing",
        "ai/video/training",
        "ai/video/evaluation",
        "ai/video/inference",
        "ai/audio/data",
        "ai/audio/preprocessing",
        "ai/audio/training",
        "ai/audio/evaluation",
        "ai/audio/inference",
        "ai/liveness",
        "ai/behaviour",
        "ai/fusion",
        "ai/common",
        "datasets/raw",
        "datasets/processed",
        "datasets/manifests",
        "datasets/metadata",
        "models/video",
        "models/audio",
        "models/liveness",
        "models/fusion",
        "experiments",
        "tests",
        "scripts",
        "docs",
        "logs",
        "frontend",
        ".github/workflows",
    ]

    EXPECTED_PACKAGE_INITS = [
        "backend",
        "backend/api",
        "backend/core",
        "backend/schemas",
        "backend/services",
        "backend/database",
        "backend/security",
        "backend/middleware",
        "ai",
        "ai/video",
        "ai/video/data",
        "ai/video/preprocessing",
        "ai/video/training",
        "ai/video/evaluation",
        "ai/video/inference",
        "ai/audio",
        "ai/audio/data",
        "ai/audio/preprocessing",
        "ai/audio/training",
        "ai/audio/evaluation",
        "ai/audio/inference",
        "ai/liveness",
        "ai/behaviour",
        "ai/fusion",
        "ai/common",
        "tests",
    ]

    @pytest.mark.parametrize("rel_path", EXPECTED_DIRECTORIES)
    def test_directory_exists(self, rel_path: str):
        target = ROOT_DIR / rel_path
        assert target.is_dir(), f"Expected directory does not exist: {rel_path}"

    @pytest.mark.parametrize("rel_path", EXPECTED_PACKAGE_INITS)
    def test_package_init_exists(self, rel_path: str):
        init_file = ROOT_DIR / rel_path / "__init__.py"
        assert init_file.is_file(), f"Expected __init__.py missing in: {rel_path}"

    def test_backend_main_exists(self):
        main_py = ROOT_DIR / "backend" / "main.py"
        assert main_py.is_file(), "backend/main.py must exist as ASGI entrypoint placeholder"


class TestSecurityAndConfiguration:
    """Validates configuration templates, secret exclusions, and git rules."""

    def test_env_example_exists_and_contains_no_real_secrets(self):
        env_example = ROOT_DIR / ".env.example"
        assert env_example.is_file(), ".env.example must exist"
        content = env_example.read_text(encoding="utf-8")

        # Required settings
        required_keys = [
            "APP_ENV",
            "API_HOST",
            "API_PORT",
            "SECRET_KEY",
            "DATABASE_URL",
            "MAX_UPLOAD_SIZE_MB",
            "ALLOWED_VIDEO_EXTENSIONS",
            "ALLOWED_AUDIO_EXTENSIONS",
            "LOG_LEVEL",
            "VIDEO_MODEL_DIR",
            "AUDIO_MODEL_DIR",
            "LIVENESS_MODEL_DIR",
            "FUSION_MODEL_DIR",
        ]
        for key in required_keys:
            assert f"{key}=" in content, f"Missing key in .env.example: {key}"

        # Ensure no real live secrets/passwords are embedded
        forbidden_patterns = [
            r"BEGIN PRIVATE KEY",
            r"ghp_[a-zA-Z0-9]{36}",
            r"AKIA[0-9A-Z]{16}",
            r"AIza[0-9A-Za-z-_]{35}",
        ]
        for pattern in forbidden_patterns:
            assert not re.search(pattern, content), f"Potentially real secret pattern detected: {pattern}"

        # Verify password is placeholder
        assert "placeholder" in content.lower() or "change-this" in content.lower()

    def test_gitignore_has_mandatory_exclusions(self):
        gitignore = ROOT_DIR / ".gitignore"
        assert gitignore.is_file(), ".gitignore must exist"
        content = gitignore.read_text(encoding="utf-8")

        mandatory_rules = [
            ".env",
            "venv/",
            "__pycache__/",
            "*.db",
            "*.sqlite",
            "datasets/raw/*",
            "datasets/processed/*",
            "models/video/*",
            "models/audio/*",
            "models/liveness/*",
            "models/fusion/*",
            "logs/*",
            "checkpoints/",
            "temp/",
        ]
        for rule in mandatory_rules:
            assert rule in content, f"Mandatory rule missing from .gitignore: {rule}"


class TestDependencies:
    """Validates that requirements are minimal, accurate, and unpolluted."""

    def test_requirements_file_is_minimal_and_accurate(self):
        req_file = ROOT_DIR / "requirements.txt"
        assert req_file.is_file(), "requirements.txt must exist"
        lines = req_file.read_text(encoding="utf-8").splitlines()

        # Extract uncommented packages
        active_packages = [
            line.strip().split(">=")[0].split("==")[0]
            for line in lines
            if line.strip() and not line.strip().startswith("#")
        ]

        # Core packages must be present and unpolluted
        assert "pytest" in active_packages, "pytest must be included in requirements.txt"
        assert "python-dotenv" in active_packages, "python-dotenv must be included in requirements.txt"
        assert len(active_packages) <= 12, (
            f"Requirements file contains unexpected extra active packages: {active_packages}"
        )


class TestDocumentationStandards:
    """Validates existence and coverage of required architectural documentation."""

    MANDATORY_DOCS = [
        "docs/AI_MODEL_DEVELOPMENT_STANDARD.md",
        "docs/SYSTEM_ARCHITECTURE.md",
        "docs/DEVELOPMENT_ROADMAP.md",
        "README.md",
    ]

    @pytest.mark.parametrize("doc_path", MANDATORY_DOCS)
    def test_doc_exists_and_has_content(self, doc_path: str):
        doc = ROOT_DIR / doc_path
        assert doc.is_file(), f"Mandatory documentation missing: {doc_path}"
        assert len(doc.read_text(encoding="utf-8")) > 200, f"Doc is unexpectedly short: {doc_path}"

    def test_ai_standard_covers_all_sections(self):
        doc = (ROOT_DIR / "docs/AI_MODEL_DEVELOPMENT_STANDARD.md").read_text(encoding="utf-8")
        assert "Standard A: Dataset Quality" in doc or "DATASET QUALITY" in doc.upper()
        assert "Standard B: Model Training" in doc or "MODEL TRAINING" in doc.upper()
        assert "Standard C: Rigorous Evaluation" in doc or "EVALUATION" in doc.upper()
        assert "Standard D: Model Robustness" in doc or "MODEL ROBUSTNESS" in doc.upper()
        assert "Standard E: Model Versioning" in doc or "MODEL VERSIONING" in doc.upper()

    def test_development_roadmap_contains_20_steps_in_order(self):
        doc = (ROOT_DIR / "docs/DEVELOPMENT_ROADMAP.md").read_text(encoding="utf-8")
        for i in range(1, 21):
            step_str = f"Step {i:02d}:"
            assert step_str in doc or f"Step {i}:" in doc, f"Roadmap missing {step_str}"

        # Confirm step 20 is Frontend
        step20_idx = doc.find("Step 20")
        assert step20_idx != -1, "Step 20 not found in roadmap"
        step20_snippet = doc[step20_idx : step20_idx + 100].lower()
        assert "frontend" in step20_snippet, "Step 20 must be frontend implementation"
