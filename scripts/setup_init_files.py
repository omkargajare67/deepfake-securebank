"""Initialize package __init__.py and .gitkeep files across the project tree."""
import os

INIT_DIRS = [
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

GITKEEP_DIRS = [
    "datasets/raw",
    "datasets/processed",
    "datasets/manifests",
    "datasets/metadata",
    "models/video",
    "models/audio",
    "models/liveness",
    "models/fusion",
    "experiments",
    "scripts",
    "logs",
    "frontend",
    ".github/workflows",
]

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"Initializing repository structure at: {root}")

    for rel_path in INIT_DIRS:
        target_dir = os.path.join(root, rel_path)
        os.makedirs(target_dir, exist_ok=True)
        init_file = os.path.join(target_dir, "__init__.py")
        if not os.path.exists(init_file):
            pkg_name = rel_path.replace("/", ".")
            with open(init_file, "w", encoding="utf-8") as f:
                f.write(f'"""Package initialization for {pkg_name}."""\n')
            print(f"Created: {init_file}")

    for rel_path in GITKEEP_DIRS:
        target_dir = os.path.join(root, rel_path)
        os.makedirs(target_dir, exist_ok=True)
        gitkeep_file = os.path.join(target_dir, ".gitkeep")
        if not os.path.exists(gitkeep_file):
            with open(gitkeep_file, "w", encoding="utf-8") as f:
                f.write("")
            print(f"Created: {gitkeep_file}")

if __name__ == "__main__":
    main()
