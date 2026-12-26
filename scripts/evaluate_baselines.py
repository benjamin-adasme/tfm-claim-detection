"""Evalúa los baselines BERT y genera tablas/informe curados.

Ejemplo:
    uv run tfm-claim-detection evaluate-baselines \
        --results results/baselines/predictions.jsonl \
        --out-dir reports/baselines
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tfm_claim_detection.baselines.evaluate import write_baseline_report
from tfm_claim_detection.config import project_path
from tfm_claim_detection.experiments.evaluation import (
    filter_evaluable,
    load_results,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default=str(project_path("results/baselines/predictions.jsonl")),
    )
    ap.add_argument(
        "--out-dir",
        default=str(project_path("reports/baselines")),
    )
    ap.add_argument(
        "--slm-results",
        default=str(project_path("results/full/experiments_results.jsonl")),
        help="JSONL existente de los SLM para la comparación E0/E1.",
    )
    ap.add_argument(
        "--no-slm-comparison",
        action="store_true",
        help="No leer resultados SLM; genera solo comparación de baselines.",
    )
    args = ap.parse_args()

    results_path = Path(args.results)
    raw = load_results(results_path)
    evaluable = filter_evaluable(raw)
    print(f"Registros cargados: {len(raw)} | evaluables: {len(evaluable)}")

    outputs = write_baseline_report(
        results_dir=results_path.parent,
        out_dir=Path(args.out_dir),
        slm_results_path=None if args.no_slm_comparison else args.slm_results,
    )
    summary = pd.read_csv(outputs["summary_dev"])
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.to_string(index=False))
    print("\nSalidas:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
