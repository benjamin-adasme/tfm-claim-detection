"""Ensambla instancias + evidencia y compone los prompts finales."""

import argparse
import json
from pathlib import Path

import pandas as pd

from tfm_claim_detection.config import project_path
from tfm_claim_detection.experiments.assembly import attach_evidence
from tfm_claim_detection.prompts.composer import compose_prompt
from tfm_claim_detection.prompts.examples import load_fewshot_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--instances",
        default=str(project_path("data/experiments/experiment_instances.parquet")),
    )
    ap.add_argument(
        "--evidence",
        default=str(project_path("data/experiments/constructed_evidence.json")),
    )
    ap.add_argument(
        "--examples",
        default=str(project_path("data/experiments/few_shot_examples.txt")),
    )
    ap.add_argument(
        "--out",
        default=str(project_path("data/experiments/prompts.parquet")),
    )
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    instances = pd.read_parquet(args.instances)
    with open(args.evidence, encoding="utf-8") as file:
        evidence = json.load(file)
    examples = load_fewshot_prompt(args.examples)

    dataset = attach_evidence(instances, evidence)
    dataset["messages"] = [
        compose_prompt(row, row["evidence"], examples)
        for _, row in dataset.iterrows()
    ]

    base_columns = [
        "experiment_id",
        "claim_id",
        "condition_id",
        "model_id",
        "family",
        "size",
        "adaptation",
        "evidence_condition",
        "label",
        "messages",
    ]

    robustness_columns = [
        "experiment_type",
        "evidence_order",
        "evidence_quantity",
        "n_qa",
    ]

    columns = [
        col for col in base_columns + robustness_columns if col in dataset.columns
    ]

    result = dataset[columns]
    assert result["messages"].notna().all()

    if args.limit:
        result = result.head(args.limit)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out)


if __name__ == "__main__":
    main()
