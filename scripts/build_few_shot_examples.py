"""Genera los ejemplos few-shot a partir del split de entrenamiento."""

import argparse

from tfm_claim_detection.config import project_path
from tfm_claim_detection.prompts.examples import build_fewshot_examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--examples-source",
        default=str(project_path("data/processed/train.json")),
    )
    ap.add_argument(
        "--out-dir",
        default=str(project_path("data/experiments")),
    )
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    build_fewshot_examples(
        train_path=args.examples_source,
        out_dir=args.out_dir,
        k=args.k,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
