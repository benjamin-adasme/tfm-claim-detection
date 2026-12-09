"""Construye el índice de near-duplicates para un split.

Ejemplo:
    uv run python scripts/build_near_duplicates.py \
        --data-split data/processed/dev.json \
        --split-name dev
"""

import argparse
import json
from pathlib import Path

from tfm_claim_detection.config import project_path
from tfm_claim_detection.experiments.near_duplicates import (
    DEFAULT_MODEL,
    DEFAULT_THRESHOLD,
    build_near_duplicate_index,
    save_near_duplicate_index,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-split",
        default=str(project_path("data/processed/dev.json")),
    )
    ap.add_argument("--split-name", default="dev")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    with open(args.data_split, encoding="utf-8") as file:
        claims = json.load(file)

    index = build_near_duplicate_index(
        claims,
        dataset_name=args.split_name,
        threshold=args.threshold,
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
    )

    output_path = (
        Path(args.out)
        if args.out
        else project_path(
            "data/experiments", f"near_duplicates_{args.split_name}.json"
        )
    )
    save_near_duplicate_index(index, output_path)

    metadata = index["metadata"]
    print(f"Índice guardado en: {output_path}")
    print(f"  claims: {metadata['n_claims']}")
    print(f"  clusters: {metadata['n_clusters']}")
    print(f"  clusters con >1 claim: {metadata['n_multi_claim_clusters']}")
    print(
        "  claims en clusters múltiples: "
        f"{metadata['n_claims_in_multi_claim_clusters']}"
    )
    print(f"  umbral: {metadata['threshold']}")
    print(f"  modelo: {metadata['method']}")


if __name__ == "__main__":
    main()
