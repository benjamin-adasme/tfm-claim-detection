import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.experiments.assembly import attach_evidence
from src.prompts.composer import compose_prompt
from src.prompts.examples import load_fewshot_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="data/experiments/experiment_instances.parquet")
    ap.add_argument("--evidence", default="data/experiments/constructed_evidence.json")
    ap.add_argument("--examples", default="data/experiments/few_shot_examples.txt")
    ap.add_argument("--out", default="data/experiments/prompts.parquet")
    ap.add_argument("--limit", type = int, default=None)
    args = ap.parse_args()

    instances = pd.read_parquet(args.instances)
    with open(args.evidence, encoding="utf-8") as f:
        evidence = json.load(f)
    examples = load_fewshot_prompt(args.examples)

    dataset = attach_evidence(instances, evidence)
    dataset['messages']= [
        compose_prompt(row, row['evidence'], examples)
        for _, row in dataset.iterrows()
    ]

    columns = [
        "experiment_id", "claim_id", "condition_id", "model_id",
        "family", "size", "adaptation", "evidence_condition",
        "label", "messages",
    ]

    result = dataset[columns]

    assert result['messages'].notna().all()

    result = dataset[columns]

    assert result["messages"].notna().all()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out)


if __name__ == "__main__":
    main()
