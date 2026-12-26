"""Entrena los baselines BERT/ModernBERT como rama paralela del proyecto.

Ejemplo:
    uv run tfm-claim-detection train-baselines \
        --out-dir results/baselines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer

from tfm_claim_detection.baselines.data import (
    build_token_audit,
    load_split,
    save_token_audit,
)
from tfm_claim_detection.baselines.majority import build_majority_predictions
from tfm_claim_detection.baselines.train import (
    load_jsonl,
    resolve_seed,
    train_baseline_run,
    write_jsonl,
)
from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.experiments.run_manifest import (
    build_run_manifest,
    write_run_manifest,
)


def _select_values(
    configured: list[str],
    requested: str | None,
    label: str,
) -> list[str]:
    if not requested:
        return list(configured)
    selected = [value.strip() for value in requested.split(",") if value.strip()]
    unknown = [value for value in selected if value not in configured]
    if unknown:
        raise SystemExit(
            f"{label} desconocidos: {unknown}. Válidos: {configured}"
        )
    return selected


def _aggregate_predictions(out_dir: Path) -> int:
    records = []
    majority_path = out_dir / "majority_predictions.jsonl"
    if majority_path.exists():
        records.extend(load_jsonl(majority_path))
    runs_dir = out_dir / "runs"
    if runs_dir.exists():
        for path in sorted(runs_dir.glob("*/predictions.jsonl")):
            records.extend(load_jsonl(path))
    records.sort(
        key=lambda row: (
            row["model_id"],
            row["evidence_condition"],
            row["claim_id"],
        )
    )
    write_jsonl(records, out_dir / "predictions.jsonl")
    return len(records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        default=str(project_path("results/baselines")),
    )
    ap.add_argument(
        "--models",
        default=None,
        help="IDs separados por coma; por defecto todos los configurados.",
    )
    ap.add_argument(
        "--conditions",
        default=None,
        help="Condiciones separadas por coma; por defecto E0,E1.",
    )
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    config = load_config("baselines.yaml")
    processed_dir = project_path(config["data"]["processed_dir"])
    splits = {
        "train": load_split("train", processed_dir),
        "calib": load_split("calib", processed_dir),
        "dev": load_split("dev", processed_dir),
    }
    configured_models = {model["model_id"]: model for model in config["models"]}
    selected_model_ids = _select_values(
        list(configured_models), args.models, "modelos"
    )
    selected_conditions = _select_values(
        list(config["conditions"]), args.conditions, "condiciones"
    )
    selected_models = [configured_models[model_id] for model_id in selected_model_ids]
    seed = resolve_seed()
    training_config = config["training"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Auditoría de longitudes para todos los modelos configurados, también
    # cuando se reanuda un subconjunto con --models.
    audit_frames = []
    for model_config in config["models"]:
        tokenizer = AutoTokenizer.from_pretrained(
            model_config["hf_id"],
            revision=model_config["revision"],
        )
        audit_frames.append(
            build_token_audit(
                tokenizer,
                splits=splits,
                model_config=model_config,
                conditions=list(config["conditions"]),
            )
        )
    token_audit = pd.concat(audit_frames, ignore_index=True)
    token_audit_path = save_token_audit(
        token_audit, out_dir / "token_audit.csv"
    )

    # Baseline mayoritario.
    majority_records = build_majority_predictions(
        splits["train"],
        splits["dev"],
        conditions=selected_conditions,
    )
    write_jsonl(majority_records, out_dir / "majority_predictions.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device} | semilla: {seed}")

    run_summaries = []
    for model_config in selected_models:
        for condition in selected_conditions:
            summary = train_baseline_run(
                model_config=model_config,
                condition=condition,
                train_rows=splits["train"],
                validation_rows=splits["calib"],
                test_rows=splits["dev"],
                seed=seed,
                training_config=training_config,
                out_dir=out_dir,
                device=device,
                overwrite=args.overwrite,
            )
            run_summaries.append(summary)

    n_predictions = _aggregate_predictions(out_dir)

    history_frames = []
    for path in sorted((out_dir / "runs").glob("*/history.json")):
        history_frames.extend(json.loads(path.read_text(encoding="utf-8")))
    if history_frames:
        pd.DataFrame(history_frames).to_csv(
            out_dir / "train_history.csv", index=False
        )

    manifest = build_run_manifest(
        command="train-baselines",
        args=vars(args),
        config_names=("baselines.yaml", "project.yaml"),
        input_paths=[
            processed_dir / "train.json",
            processed_dir / "calib.json",
            processed_dir / "dev.json",
        ],
        extra={
            "seed": seed,
            "device": str(device),
            "models": selected_models,
            "conditions": selected_conditions,
            "token_audit": str(token_audit_path),
            "n_predictions": n_predictions,
            "run_summaries": run_summaries,
        },
    )
    manifest_path = write_run_manifest(out_dir, manifest)
    main_manifest = out_dir / "run_manifest.json"
    if manifest_path != main_manifest:
        main_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"Predicciones agregadas: {n_predictions} -> {out_dir / 'predictions.jsonl'}")
    print(f"Manifiesto: {main_manifest}")


if __name__ == "__main__":
    main()
