"""Construye las instancias de experimento de robustez para un split"""

import argparse
import json
import math
import random
from pathlib import Path

from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.experiments.evidence import build_evidence
from tfm_claim_detection.experiments.instances import generate_experiment_instances
from tfm_claim_detection.experiments.irrelevant_qa import select_irrelevant_evidence
from tfm_claim_detection.experiments.robustness import generate_robustness_conditions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-split", default=str(project_path("data/processed/dev.json"))
    )
    ap.add_argument("--split-name", default="dev", type=str)
    ap.add_argument(
        "--out-dir",
        default=str(project_path("data/experiments")),
    )
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()

    with open(args.data_split, encoding="utf-8") as file:
        split = json.load(file)

    robustness_config = load_config("robustness.yaml")
    models_config = load_config("models.yaml")
    experiments_config = load_config("experiments.yaml")
    models = models_config["models"]

    rob_cond = generate_robustness_conditions(
        models=models,
        robustness_order=robustness_config["robustness"]["evidence_order"],
        robustness_quantity=robustness_config["robustness"]["evidence_quantity"],
        adaptations=experiments_config["main"]["adaptations"],
    )

    instances = generate_experiment_instances(split, rob_cond)

    evidence_cache = {}

    for (
        claim_index,
        claim_id,
        condition,
        experiment_type,
        evidence_order,
        evidence_quantity,
    ) in (
        instances[
            [
                "claim_index",
                "claim_id",
                "evidence_condition",
                "experiment_type",
                "evidence_order",
                "evidence_quantity",
            ]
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
        )

        if experiment_type == "order_robustness":
            q = len(evidence["qa_pairs"])
            if evidence_order == "inverse":
                evidence["qa_pairs"] = list(reversed(evidence["qa_pairs"]))
            elif evidence_order == "random":
                qa_copy = list(evidence["qa_pairs"])

                rng = random.Random(args.seed)
                rng.shuffle(qa_copy)
                evidence["qa_pairs"] = qa_copy
        if experiment_type == "quantity_robustness":
            qa_copy = list(evidence["qa_pairs"])
            total_qa = len(qa_copy)
            q = math.ceil(total_qa * evidence_quantity)

            rng = random.Random(args.seed)
            sel_qa = rng.sample(qa_copy, k=q)
            evidence["qa_pairs"] = sel_qa

        evidence_cache[
            (
                claim_index,
                claim_id,
                condition,
                experiment_type,
                evidence_order,
                evidence_quantity,
                q,
            )
        ] = evidence

    evidence_data = [
        {
            "claim_index": claim_index,
            "claim_id": claim_id,
            "evidence_condition": condition,
            "experiment_type": experiment_type,
            "evidence_order": evidence_order,
            "evidence_quantity": evidence_quantity,
            "n_qa": q,
            "evidence": evidence,
        }
        for (
            claim_index,
            claim_id,
            condition,
            experiment_type,
            evidence_order,
            evidence_quantity,
            q,
        ), evidence in evidence_cache.items()
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instances.to_parquet(out_dir / "experiment_robustness_instances.parquet")

    with open(
        out_dir / "constructed_evidence_robustness.json", "w", encoding="utf-8"
    ) as file:
        json.dump(evidence_data, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
