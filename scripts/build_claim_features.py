"""Construye features de claim y evidencia gold desde un split procesado.

Ejemplos:
    uv run tfm-claim-detection build-claim-features --split dev

    uv run tfm-claim-detection build-claim-features \\
        --split train \\
        --processed data/processed/train.json \\
        --raw data/raw/train.json \\
        --out-dir data/features
"""

import argparse
from pathlib import Path

from tfm_claim_detection.config import project_path
from tfm_claim_detection.data.claim_features import (
    DEFAULT_SPACY_MODEL,
    RAW_SPLIT_FOR_SPLIT,
    build_split_feature_outputs,
    load_spacy_model,
)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Extrae features claim_only y evidence_gold con spaCy a partir de "
            "un split procesado, enlazando metadatos desde data/raw."
        )
    )
    ap.add_argument(
        "--split",
        choices=sorted(RAW_SPLIT_FOR_SPLIT),
        default="dev",
        help="Split procesado a construir (por defecto: dev).",
    )
    ap.add_argument(
        "--processed",
        default=None,
        help=("Ruta al split procesado. Por defecto: data/processed/<split>.json."),
    )
    ap.add_argument(
        "--raw",
        default=None,
        help=(
            "Ruta al split crudo del que hacer el join por orig_index. "
            "Por defecto: data/raw/{train,dev}.json según el split "
            "(calib usa raw/train.json)."
        ),
    )
    ap.add_argument(
        "--out-dir",
        default=str(project_path("data/features")),
        help="Directorio de salida de tablas y manifiesto.",
    )
    ap.add_argument(
        "--spacy-model",
        default=DEFAULT_SPACY_MODEL,
        help=f"Modelo spaCy instalado (por defecto: {DEFAULT_SPACY_MODEL}).",
    )
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-process", type=int, default=1)
    args = ap.parse_args()

    processed_path = (
        Path(args.processed)
        if args.processed
        else project_path("data/processed", f"{args.split}.json")
    )
    raw_split = RAW_SPLIT_FOR_SPLIT[args.split]
    raw_path = (
        Path(args.raw) if args.raw else project_path("data/raw", f"{raw_split}.json")
    )

    try:
        nlp = load_spacy_model(args.spacy_model)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    manifest = build_split_feature_outputs(
        processed_path=processed_path,
        raw_path=raw_path,
        out_dir=Path(args.out_dir),
        split=args.split,
        nlp=nlp,
        command_args=vars(args),
        batch_size=args.batch_size,
        n_process=args.n_process,
    )

    validation = manifest["validation"]
    print(f"Split: {args.split}")
    print(f"Registros procesados: {validation['rows']}")
    print(f"claim_id únicos: {validation['unique_claim_ids']}")
    print(f"Grupos de texto exacto duplicado: {validation['duplicate_groups']}")
    print(
        "Respuestas enlazadas con fuente cruda: "
        f"{validation['join']['matched_answers']}"
    )
    print(
        "Salidas: "
        f"{manifest['outputs']['claim_only']['path']}, "
        f"{manifest['outputs']['evidence_gold']['path']}"
    )
    print(f"Manifiesto: {manifest['manifest_path']}")


if __name__ == "__main__":
    main()
