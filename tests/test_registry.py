import pytest

from tfm_claim_detection.config import project_path
from tfm_claim_detection.models.registry import (
    get_model_config,
    load_model_registry,
)


def test_load_model_registry_returns_list_of_models():
    registry = load_model_registry(project_path("configs/models.yaml"))

    assert isinstance(registry, list)
    assert {"model_id", "family", "size", "hf_id"} <= set(registry[0])


def test_get_model_config_returns_matching_entry():
    registry = load_model_registry(project_path("configs/models.yaml"))

    entry = get_model_config(registry, "granite_8b")

    assert entry["model_id"] == "granite_8b"
    assert entry["parameters"] == "8B"


def test_get_model_config_rejects_unknown_model():
    registry = load_model_registry(project_path("configs/models.yaml"))

    with pytest.raises(ValueError, match="Unknown model"):
        get_model_config(registry, "no_existe")
