"""Carga y consulta del registro de modelos (``configs/models.yaml``)."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_model_registry(path: str | Path) -> list[dict]:
    """Load the list of model entries from a YAML file."""
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config["models"]


def get_model_config(registry: list[dict], model_id: str) -> dict:
    """Return the entry for ``model_id`` or raise ``ValueError``."""
    by_id = {entry["model_id"]: entry for entry in registry}
    if model_id not in by_id:
        raise ValueError(f"Unknown model: {model_id}")

    return by_id[model_id]
