import argparse
import json
from pathlib import Path

#import pandas as pd
from src.experiments.config import load_config
from src.experiments.design import generate_main_conditions
from src.experiments.evidence import build_evidence
from src.experiments.instances import generate_experiment_instances
from src.experiments.irrelevant_qa import select_irrelevant_evidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-split", default='data/processed/dev.json')
    ap.add_argument("--split-name", default='dev', type=str)
    ap.add_argument("--out-dir", default='data/experiments')
    ap.add_argument("--seed", default=42, type = int) 
    args = ap.parse_args()

    data_dir = Path(args.data_split)

    with open(data_dir, 'r') as file:
        split = json.load(file)

    models_config = load_config('models.yaml')
    experiments_config = load_config('experiments.yaml')
    models = models_config['models']

    evidence_conditions = experiments_config['main']['evidence_conditions']

    adaptations = experiments_config['main']['adaptations']

    conditions = generate_main_conditions(
        models=models,
        evidence_conditions=evidence_conditions,
        adaptations=adaptations)

    instances = generate_experiment_instances(split, conditions)


    evidence_cache = {}

    for claim_index, claim_id, condition in (
        instances[
            ["claim_index", 'claim_id', "evidence_condition"]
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
                base_seed=args.seed
        ) 

        evidence_cache[(claim_index, claim_id, condition)] = evidence

    evidence_data = [
        {
            "claim_index": claim_index,
            "claim_id": claim_id,
            "evidence_condition": condition,
            "evidence": evidence
        }
        for (claim_index, claim_id, condition), evidence
        in evidence_cache.items()
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    instances.to_parquet(out_dir / "experiment_instances.parquet")

    with open(out_dir / 'constructed_evidence.json', 'w') as file:
        json.dump(evidence_data, file ,ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()