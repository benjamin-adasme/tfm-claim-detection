"""Construye las instancias de experimento y la evidencia para un split."""

import argparse
import json
from pathlib import Path

from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.experiments.design import generate_main_conditions
from tfm_claim_detection.experiments.evidence import build_evidence
from tfm_claim_detection.experiments.instances import generate_experiment_instances
from tfm_claim_detection.experiments.irrelevant_qa import select_irrelevant_evidence
from tfm_claim_detection.experiments.near_duplicates import (
    DEFAULT_MODEL,
    DEFAULT_THRESHOLD,
    load_or_build_near_duplicate_index,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-split",
        default=str(project_path("data/processed/dev.json")),
    )
    ap.add_argument("--split-name", default="dev", type=str)
    ap.add_argument(
        "--out-dir",
        default=str(project_path("data/experiments")),
    )
    ap.add_argument("--seed", default=42, type=int)
    ap.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
    )
    ap.add_argument(
        "--near-duplicate-model",
        default=DEFAULT_MODEL,
    )
    ap.add_argument("--near-duplicate-index", default=None)
    ap.add_argument("--force-near-duplicates", action="store_true")
    args = ap.parse_args()

    with open(args.data_split, encoding="utf-8") as file:
        split = json.load(file)

    near_duplicate_index = load_or_build_near_duplicate_index(
        claims=split,
        dataset_name=args.split_name,
        path=args.near_duplicate_index,
        threshold=args.near_duplicate_threshold,
        model_name=args.near_duplicate_model,
        force=args.force_near_duplicates,
    )

    near_duplicate_metadata = near_duplicate_index["metadata"]
    print(
        "Near-duplicates: "
        f"{near_duplicate_metadata['n_multi_claim_clusters']} clusters "
        f"con >1 claim, "
        f"{near_duplicate_metadata['n_claims_in_multi_claim_clusters']} "
        f"claims implicados "
        f"(umbral={near_duplicate_metadata['threshold']})"
    )

    models_config = load_config("models.yaml")
    experiments_config = load_config("experiments.yaml")
    models = models_config["models"]

    evidence_conditions = experiments_config["main"]["evidence_conditions"]
    adaptations = experiments_config["main"]["adaptations"]

    conditions = generate_main_conditions(
        models=models,
        evidence_conditions=evidence_conditions,
        adaptations=adaptations,
    )

    instances = generate_experiment_instances(split, conditions)

    evidence_cache = {}

    for claim_index, claim_id, condition in (
        instances[
            ["claim_index", "claim_id", "evidence_condition"]
        ]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        claim = split[claim_index]
        assert claim["claim_id"] == claim_id

        evidence = build_evidence(
            claim=claim,
            condition=condition,
            claims_base=split,
            irrelevant_qa_selector=select_irrelevant_evidence,
            dataset_name=args.split_name,
            base_seed=args.seed,
            near_duplicate_index=near_duplicate_index,
        )

        evidence_cache[(claim_index, claim_id, condition)] = evidence

    evidence_data = [
        {
            "claim_index": claim_index,
            "claim_id": claim_id,
            "evidence_condition": condition,
            "evidence": evidence,
        }
        for (claim_index, claim_id, condition), evidence
        in evidence_cache.items()
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instances.to_parquet(out_dir / "experiment_instances.parquet")

    with open(out_dir / "constructed_evidence.json", "w", encoding="utf-8") as file:
        json.dump(evidence_data, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
