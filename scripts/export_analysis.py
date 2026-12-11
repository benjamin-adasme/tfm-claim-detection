"""Exporta resultados de inferencia a tablas analíticas para R.

Ejemplo:
    uv run tfm-claim-detection export \
        --results results/full/experiments_results.jsonl \
        --out-dir results/full/analysis
"""

import argparse

from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.experiments.export import export_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results",
        required=True,
        help="JSONL de resultados de experiments_results.jsonl.",
    )
    ap.add_argument(
        "--clusters",
        default=str(
            project_path("data/experiments/near_duplicates_dev.json")
        ),
        help="Índice de near-duplicates del split evaluado.",
    )
    ap.add_argument(
        "--claims",
        default=str(project_path("data/processed/dev.json")),
        help="Split procesado del que salen los claims.",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Directorio de salida de las tablas analíticas.",
    )
    ap.add_argument(
        "--format",
        choices=("csv", "parquet"),
        default="csv",
        help="Formato de las tablas exportadas.",
    )
    ap.add_argument(
        "--no-cardinality-check",
        action="store_true",
        help="Permite exports parciales (smoke tests).",
    )
    args = ap.parse_args()

    seed = load_config("project.yaml")["project"]["random_seed"]

    manifest = export_run(
        args.results,
        args.clusters,
        args.claims,
        args.out_dir,
        fmt=args.format,
        seed=seed,
        strict_cardinality=not args.no_cardinality_check,
    )

    report = manifest["validation"]

    print(f"Filas exportadas: {report['rows']}")
    print(
        f"condition_key: {report['condition_keys']} | "
        f"sample_key: {report['sample_keys']}"
    )
    print(f"Por scope: {report['by_scope']}")
    print(
        f"Evaluables: {report['evaluable']} | "
        f"no evaluables: {report['not_evaluable']}"
    )
    print(f"Manifiesto: {args.out_dir}/analysis_manifest.json")


if __name__ == "__main__":
    main()
