"""Baseline trivial de etiqueta mayoritaria."""

from __future__ import annotations

import collections
import math

from tfm_claim_detection.models.labels import (
    CLASS_CODES,
    CODE_TO_LABEL,
    LABEL_TO_CODE,
)


def compute_train_priors(rows: list[dict]) -> list[float]:
    """Distribución empírica de etiquetas en train en orden canónico A-D."""
    counts = collections.Counter(row["label"] for row in rows)
    total = sum(counts.values())
    if total == 0:
        raise ValueError("No hay filas para calcular el prior.")
    return [counts.get(CODE_TO_LABEL[code], 0) / total for code in CLASS_CODES]


def majority_label(rows: list[dict]) -> str:
    """Etiqueta más frecuente en train; desempata por orden canónico A-D."""
    priors = compute_train_priors(rows)
    best_index = max(range(len(CLASS_CODES)), key=lambda idx: priors[idx])
    return CODE_TO_LABEL[CLASS_CODES[best_index]]


def build_majority_predictions(
    train_rows: list[dict],
    eval_rows: list[dict],
    conditions: tuple[str, ...] | list[str] = ("E0", "E1"),
) -> list[dict]:
    """Genera registros de predicción del baseline mayoritario en eval."""
    label = majority_label(train_rows)
    code = LABEL_TO_CODE[label]
    priors = compute_train_priors(train_rows)
    logits = [math.log(max(prior, 1e-12)) for prior in priors]
    records = []

    for condition in conditions:
        run_id = f"majority__{condition}"
        for row in eval_rows:
            y_true = row["label"]
            y_true_code = LABEL_TO_CODE[y_true]
            experiment_id = f"{run_id}__{row['claim_id']}"
            records.append({
                "experiment_id": experiment_id,
                "run_id": run_id,
                "claim_id": row["claim_id"],
                "model_id": "majority",
                "family": "baseline",
                "size": "n/a",
                "adaptation": "majority",
                "evidence_condition": condition,
                "y_true": y_true,
                "y_true_code": y_true_code,
                "class_labels": list(CLASS_CODES),
                "class_logits": logits,
                "class_probabilities_raw": priors,
                "predicted_class_from_logits": code,
                "predicted_label_from_logits": label,
                "label_parsed": code,
                "label_parsed_name": label,
                "valid_output": True,
                "error_type": None,
                "error_message": None,
                "input_tokens": None,
                "truncated": False,
            })

    return records
