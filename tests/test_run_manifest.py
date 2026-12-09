import hashlib

from tfm_claim_detection.experiments.run_manifest import (
    build_run_manifest,
    sha256_file,
    write_run_manifest,
)


def test_sha256_file(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("hola", encoding="utf-8")

    assert sha256_file(path) == hashlib.sha256(b"hola").hexdigest()


def test_build_manifest_contains_required_sections(tmp_path):
    input_path = tmp_path / "input.json"
    input_path.write_text("{}", encoding="utf-8")

    manifest = build_run_manifest(
        command="demo",
        args={"seed": 42},
        root=tmp_path,
        config_names=(),
        input_paths=(input_path,),
    )

    assert manifest["command"] == "demo"
    assert manifest["args"] == {"seed": 42}
    assert set(manifest["git"]) == {"commit", "branch", "dirty"}
    assert set(manifest["environment"]) >= {
        "python",
        "platform",
        "hostname",
        "packages",
    }
    assert manifest["configs"] == {}
    assert manifest["inputs"][str(input_path.relative_to(tmp_path))][
        "sha256"
    ] == hashlib.sha256(b"{}").hexdigest()


def test_build_manifest_snapshots_configs():
    manifest = build_run_manifest(command="demo", args={}, input_paths=())

    assert "models.yaml" in manifest["configs"]
    assert "inference.yaml" in manifest["configs"]


def test_write_run_manifest_preserves_previous_runs(tmp_path):
    first = write_run_manifest(tmp_path, {"run": 1})
    second = write_run_manifest(tmp_path, {"run": 2})

    assert first.name == "run_manifest.json"
    assert second != first
    assert first.exists()
    assert second.exists()
