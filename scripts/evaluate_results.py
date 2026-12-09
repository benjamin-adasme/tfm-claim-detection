"""Evalúa un JSONL de resultados y reporta accuracy y F1 macro.

Ejemplo:
    .venv/bin/python scripts/evaluate_results.py \
        --results results/pilot_10pc/experiments_results.jsonl \
        --confusion
"""

import argparse
from pathlib import Path

import pandas as pd

from tfm_claim_detection.config import project_path
from tfm_claim_detection.experiments.evaluation import (
    calibration_summary,
    confusion,
    filter_evaluable,
    load_results,
    prediction_distribution,
    summarize,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        default=str(
            project_path("results/pilot_10pc/experiments_results.jsonl")
        ),
    )
    ap.add_argument(
        "--group-by",
        default="model_id,evidence_condition,adaptation",
        help="Columnas separadas por coma para agrupar.",
    )
    ap.add_argument("--confusion", action="store_true")
    ap.add_argument("--distribution", action="store_true")
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--export", default=None, help="Ruta CSV de salida.")
    args = ap.parse_args()

    group_columns = [
        column.strip()
        for column in args.group_by.split(",")
        if column.strip()
    ]

    raw = load_results(args.results)
    evaluable = filter_evaluable(raw)

    print(f"Resultados cargados: {len(raw)}")
    print(
        f"Evaluables: {len(evaluable)} | "
        f"no evaluables: {len(raw) - len(evaluable)}"
    )

    if len(evaluable) == 0:
        print("No hay filas evaluables.")
        return

    summary = summarize(evaluable, group_columns)

    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.width", 200,
    ):
        print("\n=== Resumen por grupo ===")
        print(
            summary.to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}",
            )
        )

        if args.distribution:
            print("\n=== Distribución de predicciones ===")
            print(prediction_distribution(evaluable, group_columns).to_string())

        if args.calibration:
            print("\n=== Calibración ===")
            calibration = calibration_summary(evaluable, group_columns)
            print(
                calibration.to_string(
                    index=False,
                    float_format=lambda value: f"{value:.3f}",
                )
            )

        if args.confusion:
            print("\n=== Matrices de confusión ===")
            for label, table in confusion(
                evaluable, group_columns
            ).items():
                print(f"\n[{label}]")
                print(table.to_string())

    if args.export:
        output = Path(args.export)
        output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output, index=False)
        print(f"\nResumen exportado en: {output}")


if __name__ == "__main__":
    main()
