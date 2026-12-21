"""Construcción del manifiesto de reproducibilidad de una ejecución.

Cada run deja un ``run_manifest.json`` con el commit de git, la configuración
efectiva, los hashes de las entradas y las versiones del entorno.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
import sys
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from tfm_claim_detection.config import PROJECT_ROOT, load_config

DEFAULT_CONFIGS = (
    "models.yaml",
    "experiments.yaml",
    "inference.yaml",
    "project.yaml",
)

DEFAULT_INPUTS = (
    "data/processed/manifest.json",
    "data/experiments/prompts.parquet",
)

TRACKED_PACKAGES = (
    "accelerate",
    "numpy",
    "pandas",
    "peft",
    "pyarrow",
    "pyyaml",
    "scikit-learn",
    "spacy",
    "torch",
    "transformers",
)


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None

    if result.returncode != 0:
        return None
    return result.stdout.strip()


def git_metadata(root: Path = PROJECT_ROOT) -> dict:
    """Return commit, branch and dirty flag for the repository."""
    commit = _run_git(root, "rev-parse", "HEAD")
    branch = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _run_git(root, "status", "--porcelain")

    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
    }


def environment_metadata() -> dict:
    """Return interpreter, platform and key package versions."""
    packages = {}
    for package in TRACKED_PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": socket.gethostname(),
        "packages": packages,
    }


def _file_metadata(path: Path) -> dict:
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def build_run_manifest(
    *,
    command: str,
    args: dict,
    root: Path = PROJECT_ROOT,
    config_names: Sequence[str] | None = None,
    input_paths: Iterable[str | Path] | None = None,
    extra: dict | None = None,
) -> dict:
    """Build the manifest dictionary for a run.

    ``config_names`` are resolved against ``<root>/configs``. ``input_paths``
    may be absolute or relative to ``root``. Missing inputs are recorded as
    ``null`` instead of failing the run.
    """
    configs = {}
    for name in DEFAULT_CONFIGS if config_names is None else config_names:
        configs[name] = load_config(name)

    inputs = {}
    paths = DEFAULT_INPUTS if input_paths is None else input_paths
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        inputs[str(path.relative_to(root))] = (
            _file_metadata(path) if path.exists() else None
        )

    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "command": command,
        "args": args,
        "git": git_metadata(root),
        "environment": environment_metadata(),
        "configs": configs,
        "inputs": inputs,
    }
    if extra:
        manifest["extra"] = extra

    return manifest


def write_run_manifest(out_dir: Path, manifest: dict) -> Path:
    """Write the manifest, preserving previous runs in the same directory."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / "run_manifest.json"
    if path.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = out_dir / f"run_manifest_{stamp}.json"

    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path
