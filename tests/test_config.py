from tfm_claim_detection.config import (
    CONFIG_DIR,
    PROJECT_ROOT,
    load_config,
    project_path,
)


def test_project_path_returns_absolute_path_inside_repo():
    path = project_path("configs", "models.yaml")

    assert path.is_absolute()
    assert path == PROJECT_ROOT / "configs" / "models.yaml"


def test_load_config_reads_yaml():
    experiments = load_config("experiments.yaml")

    assert "main" in experiments
    assert "E0" in experiments["main"]["evidence_conditions"]


def test_load_config_does_not_depend_on_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    config = load_config("project.yaml")

    assert config["project"]["random_seed"] == 42
    assert (CONFIG_DIR / "project.yaml").exists()
