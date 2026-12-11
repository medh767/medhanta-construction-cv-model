"""eAACS construction-site PPE compliance model: shared code."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"

__all__ = ["REPO_ROOT", "CONFIG_DIR"]
