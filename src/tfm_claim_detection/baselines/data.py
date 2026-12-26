"""Construcción de entradas E0/E1 y auditoría de tokens para baselines BERT."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.models.labels import (
    CLASS_CODES,
    LABEL_TO_CODE,
)
from tfm_claim_detection.prompts.formatter import format_evidence

AUDIT_COLUMNS = [
    "model_id",
    "split",
    "evidence_condition",
    "n",
    "mean",
    "median",
    "p75",
    "p90",
    "p95",
    "p99",
    "max",
    "max_length",
    "n_truncated",
    "pct_truncated",
]

EXAMPLE_COLUMNS = [
    "claim_id",
    "label",
    "y_true_code",
    "label_idx",
    "input_ids",
    "attention_mask",
    "input_tokens",
    "raw_sequence_tokens",
    "truncated",
]


def load_split(
    split: str,
    processed_dir: str | Path | None = None,
) -> list[dict]:
    """Carga un split procesado sin modificarlo."""
    if processed_dir is None:
        processed_dir = project_path(
            load_config("baselines.yaml")["data"]["processed_dir"]
        )
    path = Path(processed_dir) / f"{split}.json"
    with open(path, encoding="utf-8") as file:
        rows = json.load(file)
    validate_split(rows, split)
    return rows


def validate_split(rows: list[dict], split: str) -> None:
    """Valida invariantes mínimas usadas por los baselines."""
    if not rows:
        raise ValueError(f"El split {split} está vacío.")

    claim_ids = [row.get("claim_id") for row in rows]
    if len(set(claim_ids)) != len(claim_ids):
        raise ValueError(f"Hay claim_id duplicados en {split}.")

    valid_labels = set(LABEL_TO_CODE)
    for row in rows:
        if not (row.get("claim") or "").strip():
            raise ValueError(f"Claim vacío en {split}: {row.get('claim_id')}")
        if row.get("label") not in valid_labels:
            raise ValueError(
                f"Etiqueta inválida en {split}: {row.get('label')}"
            )


def format_condition_text(
    record: dict,
    condition: str,
) -> tuple[str, str | None]:
    """Devuelve ``(claim, evidencia)`` para E0 o E1.

    E1 reutiliza el mismo formateo de pares QA que el prompt de los SLM,
    pero sin instrucciones, definiciones ni ejemplos.
    """
    claim = (record.get("claim") or "").strip()
    if not claim:
        raise ValueError(f"Claim vacío: {record.get('claim_id')}")

    if condition == "E0":
        return claim, None
    if condition == "E1":
        return claim, format_evidence(record.get("questions") or [])
    raise ValueError(f"Condición no soportada para baselines: {condition}")


def encode_example(
    tokenizer,
    record: dict,
    condition: str,
    max_length: int,
    truncation: str = "only_second",
) -> dict:
    """Tokeniza un ejemplo para un modelo de clasificación de secuencias."""
    claim, evidence = format_condition_text(record, condition)
    label = record["label"]
    code = LABEL_TO_CODE[label]

    if evidence is None:
        raw = tokenizer(
            claim,
            add_special_tokens=True,
            truncation=False,
        )
        encoded = tokenizer(
            claim,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )
    else:
        raw = tokenizer(
            claim,
            evidence,
            add_special_tokens=True,
            truncation=False,
        )
        encoded = tokenizer(
            claim,
            evidence,
            add_special_tokens=True,
            truncation=truncation,
            max_length=max_length,
        )

    example = {
        "claim_id": record["claim_id"],
        "label": label,
        "y_true_code": code,
        "label_idx": CLASS_CODES.index(code),
        "input_ids": list(encoded["input_ids"]),
        "attention_mask": list(encoded["attention_mask"]),
        "input_tokens": len(encoded["input_ids"]),
        "raw_sequence_tokens": len(raw["input_ids"]),
        "truncated": len(raw["input_ids"]) > max_length,
    }
    if "token_type_ids" in encoded:
        example["token_type_ids"] = list(encoded["token_type_ids"])
    return example


def encode_rows(
    tokenizer,
    rows: list[dict],
    condition: str,
    max_length: int,
    truncation: str = "only_second",
) -> list[dict]:
    """Codifica una lista de registros para entrenamiento o evaluación."""
    return [
        encode_example(
            tokenizer,
            row,
            condition=condition,
            max_length=max_length,
            truncation=truncation,
        )
        for row in rows
    ]


def token_length_stats(
    lengths: list[int],
    max_length: int,
) -> dict:
    """Resume la distribución de longitudes de una colección de textos."""
    array = np.asarray(lengths, dtype=float)
    if array.size == 0:
        raise ValueError("No hay longitudes para resumir.")
    n_truncated = int((array > max_length).sum())
    return {
        "n": int(array.size),
        "mean": round(float(array.mean()), 1),
        "median": round(float(np.percentile(array, 50)), 1),
        "p75": round(float(np.percentile(array, 75)), 1),
        "p90": round(float(np.percentile(array, 90)), 1),
        "p95": round(float(np.percentile(array, 95)), 1),
        "p99": round(float(np.percentile(array, 99)), 1),
        "max": int(array.max()),
        "max_length": int(max_length),
        "n_truncated": n_truncated,
        "pct_truncated": round(100.0 * n_truncated / array.size, 1),
    }


def build_token_audit(
    tokenizer,
    splits: dict[str, list[dict]],
    model_config: dict,
    conditions: tuple[str, ...] | list[str] = ("E0", "E1"),
) -> pd.DataFrame:
    """Calcula la auditoría de longitudes para un modelo y todos los splits."""
    records = []
    max_length = int(model_config["max_length"])
    truncation = model_config.get("truncation", "only_second")

    for split_name, rows in splits.items():
        for condition in conditions:
            lengths = []
            for row in rows:
                encoded = encode_example(
                    tokenizer,
                    row,
                    condition=condition,
                    max_length=max_length,
                    truncation=truncation,
                )
                lengths.append(encoded["raw_sequence_tokens"])
            stats = token_length_stats(lengths, max_length)
            stats.update({
                "model_id": model_config["model_id"],
                "split": split_name,
                "evidence_condition": condition,
            })
            records.append(stats)

    return pd.DataFrame(records, columns=AUDIT_COLUMNS)


def save_token_audit(audit: pd.DataFrame, path: str | Path) -> Path:
    """Escribe la auditoría de tokens en CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(path, index=False)
    return path
