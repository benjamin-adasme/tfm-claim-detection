"""Evaluación de resultados de los runners de experimentos."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from tfm_claim_detection.models.labels import CLASS_CODES


def load_results(path):
    """Carga un JSONL de resultados, ignorando líneas corruptas."""
    records = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue

    return pd.DataFrame(records)


def filter_evaluable(df):
    """Conserva filas completas, válidas y con etiquetas A-D conocidas."""
    required = {
        "error_type",
        "valid_output",
        "y_true_code",
        "label_parsed",
    }
    if not required.issubset(df.columns):
        return df.iloc[0:0].copy()

    mask = (
        df["error_type"].isna()
        & df["valid_output"].astype(bool)
        & df["y_true_code"].isin(CLASS_CODES)
        & df["label_parsed"].isin(CLASS_CODES)
    )
    return df[mask].copy()


def summarize(df, group_columns):
    """Calcula accuracy, F1 macro y F1 por clase para cada grupo."""
    records = []

    for raw_keys, group in df.groupby(group_columns, dropna=False):
        group_keys = raw_keys if isinstance(raw_keys, tuple) else (raw_keys,)

        y_true = group["y_true_code"]
        y_pred = group["label_parsed"]

        row = dict(zip(group_columns, group_keys, strict=True))
        row["n"] = len(group)
        row["accuracy"] = accuracy_score(y_true, y_pred)
        row["balanced_accuracy"] = balanced_accuracy_score(
            y_true, y_pred
        )
        row["macro_f1"] = f1_score(
            y_true,
            y_pred,
            labels=CLASS_CODES,
            average="macro",
            zero_division=0,
        )

        for code in CLASS_CODES:
            row[f"f1_{code}"] = f1_score(
                y_true,
                y_pred,
                labels=[code],
                average="macro",
                zero_division=0,
            )

        records.append(row)

    columns = (
        list(group_columns)
        + ["n", "accuracy", "balanced_accuracy", "macro_f1"]
        + [f"f1_{code}" for code in CLASS_CODES]
    )

    return (
        pd.DataFrame(records, columns=columns)
        .sort_values(list(group_columns))
        .reset_index(drop=True)
    )


def confusion(df, group_columns):
    """Devuelve una matriz de confusión por grupo (filas reales, cols pred)."""
    tables = {}

    for raw_keys, group in df.groupby(group_columns, dropna=False):
        group_keys = raw_keys if isinstance(raw_keys, tuple) else (raw_keys,)
        label = " | ".join(str(k) for k in group_keys)
        tables[label] = pd.DataFrame(
            confusion_matrix(
                group["y_true_code"],
                group["label_parsed"],
                labels=CLASS_CODES,
            ),
            index=[f"true_{code}" for code in CLASS_CODES],
            columns=[f"pred_{code}" for code in CLASS_CODES],
        )

    return tables


def prediction_distribution(df, group_columns):
    """Distribución de predicciones por grupo (para detectar colapso)."""
    return pd.crosstab(
        [df[column] for column in group_columns]
        if len(group_columns) > 1
        else df[group_columns[0]],
        df["label_parsed"],
    )


def _probabilities(df):
    """Matriz de probabilidades reordenada al orden canónico A-D."""
    matrix = []

    for _, row in df.iterrows():
        probabilities = row.get("class_probabilities_raw")
        labels = row.get("class_labels")
        if labels is None:
            labels = list(CLASS_CODES)
        lookup = dict(zip(labels, probabilities, strict=True))
        matrix.append([lookup[code] for code in CLASS_CODES])

    return np.asarray(matrix, dtype=float)


def _true_indices(y_true_codes):
    return np.asarray(
        [CLASS_CODES.index(code) for code in y_true_codes],
        dtype=int,
    )


def multiclass_brier(y_true_codes, probabilities):
    """Brier score multiclase (suma de cuadrados por fila, promediada)."""
    probabilities = np.asarray(probabilities, dtype=float)
    indices = _true_indices(y_true_codes)
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(indices)), indices] = 1.0
    return float(
        np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))
    )


def expected_calibration_error(
    y_true_codes,
    probabilities,
    n_bins=15,
):
    """ECE con bins de confianza uniformes."""
    probabilities = np.asarray(probabilities, dtype=float)
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    true_indices = _true_indices(y_true_codes)
    correct = (predicted == true_indices).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for index in range(n_bins):
        if index < n_bins - 1:
            mask = (
                (confidence >= edges[index])
                & (confidence < edges[index + 1])
            )
        else:
            mask = (
                (confidence >= edges[index])
                & (confidence <= edges[index + 1])
            )

        if not mask.any():
            continue

        ece += mask.mean() * abs(
            correct[mask].mean() - confidence[mask].mean()
        )

    return float(ece)


def predictive_entropy(probabilities):
    """Entropía predictiva media (en nats)."""
    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        1e-12,
        1.0,
    )
    return float(
        np.mean(-np.sum(probabilities * np.log(probabilities), axis=1))
    )


def calibration_summary(df, group_columns):
    """Brier, ECE y entropía predictiva por grupo."""
    df = df[df["class_probabilities_raw"].notna()].copy()
    records = []

    for raw_keys, group in df.groupby(group_columns, dropna=False):
        group_keys = raw_keys if isinstance(raw_keys, tuple) else (raw_keys,)

        probabilities = _probabilities(group)
        y_true = group["y_true_code"]

        row = dict(zip(group_columns, group_keys, strict=True))
        row["n"] = len(group)
        row["brier"] = multiclass_brier(y_true, probabilities)
        row["ece"] = expected_calibration_error(y_true, probabilities)
        row["entropy"] = predictive_entropy(probabilities)
        records.append(row)

    columns = list(group_columns) + ["n", "brier", "ece", "entropy"]

    return (
        pd.DataFrame(records, columns=columns)
        .sort_values(list(group_columns))
        .reset_index(drop=True)
    )
