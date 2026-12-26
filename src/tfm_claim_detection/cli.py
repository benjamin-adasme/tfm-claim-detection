"""Command-line dispatcher for the project scripts.

The console entry point (``tfm-claim-detection``) is a thin wrapper around the
``scripts/`` folder so that the pipeline can be launched from any working
directory once the package is installed (``uv sync``).
"""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

COMMANDS = {
    "build-claim-features": "build_claim_features.py",
    "build-experiments": "build_experiments.py",
    "build-prompts": "build_prompts.py",
    "build-few-shot": "build_few_shot_examples.py",
    "build-near-duplicates": "build_near_duplicates.py",
    "calibrate": "calibrate_temperature.py",
    "evaluate": "evaluate_results.py",
    "evaluate-baselines": "evaluate_baselines.py",
    "export": "export_analysis.py",
    "run": "run_experiments.py",
    "smoke-granite": "smoke_granite8b.py",
    "train-baselines": "train_baselines.py",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tfm-claim-detection",
        description="Pipeline de experimentos del TFM AVeriTeC.",
    )
    parser.add_argument(
        "command",
        choices=sorted(COMMANDS),
        help="Script del pipeline a ejecutar.",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Argumentos que se pasan al script (usa -- antes si hay dudas).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    namespace = parser.parse_args(argv)

    script = SCRIPTS_DIR / COMMANDS[namespace.command]
    if not script.exists():
        parser.error(f"No se encontró el script: {script}")

    # Los scripts usan argparse internamente: reescribimos argv para que
    # reciban exactamente sus propios argumentos.
    sys.argv = [str(script), *namespace.args]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
