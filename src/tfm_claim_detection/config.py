"""Centralised access to project configuration files.

All paths are resolved from the repository root so the scripts can be run
from any working directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

# ``config.py`` lives at ``<root>/src/tfm_claim_detection/config.py``.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def project_path(*parts: str) -> Path:
    """Return an absolute path inside the repository."""
    return PROJECT_ROOT.joinpath(*parts)


@lru_cache(maxsize=None)
def load_config(filename: str) -> dict:
    """Load a YAML config from ``configs/`` by filename."""
    path = CONFIG_DIR / filename
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)
