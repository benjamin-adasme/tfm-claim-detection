"""Evaluación de baselines BERT y comparación con los SLM existentes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, log_loss

from tfm_claim_detection.experiments.evaluation import (
    expected_calibration_error,
    filter_evaluable,
    load_results,
    multiclass_brier,
    predictive_entropy,
    summarize,
)
from tfm_claim_detection.models.labels import CLASS_CODES

GROUP_COLUMNS = ["model_id", "evidence_condition", "adaptation"]


def canonical_probabilities(df: pd.DataFrame) -> np.ndarray:
    """Reordena probabilidades al orden canónico A-D."""
    matrix = []
    for _, row in df.iterrows():
        labels = row.get("class_labels")
        probabilities = row.get("class_probabilities_raw")
        if labels is None:
            labels = list(CLASS_CODES)
        lookup = dict(zip(labels, probabilities, strict=True))
        matrix.append([float(lookup[code]) for code in CLASS_CODES])
    array = np.asarray(matrix, dtype=float)
    row_sums = array.sum(axis=1, keepdims=True)
    return np.divide(
        array,
        row_sums,
        out=np.zeros_like(array),
        where=row_sums > 0,
    )


def calibration_table(evaluable: pd.DataFrame) -> pd.DataFrame:
    """Brier, ECE, entropía y log-loss por grupo."""
    df = evaluable[evaluable["class_probabilities_raw"].notna()].copy()
    records = []
    for raw_keys, group in df.groupby(GROUP_COLUMNS, dropna=False):
        keys = raw_keys if isinstance(raw_keys, tuple) else (raw_keys,)
        row = dict(zip(GROUP_COLUMNS, keys, strict=True))
        probabilities = canonical_probabilities(group)
        y_true = group["y_true_code"].tolist()
        row["n"] = len(group)
        row["brier"] = multiclass_brier(y_true, probabilities)
        row["ece"] = expected_calibration_error(y_true, probabilities)
        row["entropy"] = predictive_entropy(probabilities)
        row["log_loss"] = float(
            log_loss(
                y_true,
                probabilities,
                labels=list(CLASS_CODES),
            )
        )
        records.append(row)
    columns = GROUP_COLUMNS + [
        "n",
        "brier",
        "ece",
        "entropy",
        "log_loss",
    ]
    return (
        pd.DataFrame(records, columns=columns)
        .sort_values(GROUP_COLUMNS)
        .reset_index(drop=True)
    )


def confusion_long_table(evaluable: pd.DataFrame) -> pd.DataFrame:
    """Matriz de confusión en formato largo por modelo y condición."""
    records = []
    for raw_keys, group in evaluable.groupby(GROUP_COLUMNS, dropna=False):
        keys = raw_keys if isinstance(raw_keys, tuple) else (raw_keys,)
        base = dict(zip(GROUP_COLUMNS, keys, strict=True))
        matrix = confusion_matrix(
            group["y_true_code"],
            group["label_parsed"],
            labels=list(CLASS_CODES),
        )
        for i, true_code in enumerate(CLASS_CODES):
            for j, pred_code in enumerate(CLASS_CODES):
                records.append({
                    **base,
                    "y_true_code": true_code,
                    "y_pred_code": pred_code,
                    "count": int(matrix[i, j]),
                })
    return pd.DataFrame(records)


def truncated_diagnostic(evaluable: pd.DataFrame) -> pd.DataFrame:
    """Métricas descriptivas en E1 según truncado/no truncado."""
    if "truncated" not in evaluable.columns:
        return pd.DataFrame()
    subset = evaluable[
        (evaluable["adaptation"] == "fine_tuned")
        & (evaluable["evidence_condition"] == "E1")
    ].copy()
    subset["truncated"] = subset["truncated"].fillna(False).astype(bool)
    if subset.empty:
        return pd.DataFrame()
    return summarize(subset, ["model_id", "evidence_condition", "truncated"])


def build_slm_comparison(
    baseline_summary: pd.DataFrame,
    slm_results_path: str | Path | None,
) -> pd.DataFrame:
    """Compara baselines con los resultados SLM existentes en E0 y E1."""
    baseline = baseline_summary.copy()
    baseline["source"] = "baseline"
    frames = [baseline]

    if slm_results_path is not None and Path(slm_results_path).exists():
        raw = load_results(slm_results_path)
        slm = filter_evaluable(raw)
        slm = slm[slm["evidence_condition"].isin(["E0", "E1"])]
        if not slm.empty:
            slm_summary = summarize(slm, GROUP_COLUMNS)
            slm_summary["source"] = "slm"
            frames.append(slm_summary)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    return combined.sort_values(
        ["evidence_condition", "source", "model_id", "adaptation"]
    ).reset_index(drop=True)


def load_training_history(results_dir: Path) -> pd.DataFrame:
    """Agrega los historiales por run en una tabla única."""
    rows = []
    runs_dir = Path(results_dir) / "runs"
    if runs_dir.exists():
        for history_path in sorted(runs_dir.glob("*/history.json")):
            with open(history_path, encoding="utf-8") as file:
                rows.extend(json.load(file))
    return pd.DataFrame(rows)


def load_run_summaries(results_dir: Path) -> pd.DataFrame:
    """Carga los resúmenes finales de cada run."""
    rows = []
    runs_dir = Path(results_dir) / "runs"
    if runs_dir.exists():
        for marker in sorted(runs_dir.glob("*/complete.json")):
            with open(marker, encoding="utf-8") as file:
                rows.append(json.load(file))
    return pd.DataFrame(rows)


def _markdown_table(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    float_digits: int = 3,
) -> str:
    if df.empty:
        return "_Sin datos._"
    frame = df if columns is None else df[[c for c in columns if c in df]]
    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    separator = "| " + " | ".join("---" for _ in frame.columns) + " |"
    lines = [header, separator]
    for _, row in frame.iterrows():
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.{float_digits}f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_baseline_report(
    *,
    results_dir: str | Path,
    out_dir: str | Path,
    slm_results_path: str | Path | None,
) -> dict[str, Path]:
    """Genera tablas curadas e informe markdown de baselines."""
    results_dir = Path(results_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = results_dir / "predictions.jsonl"
    raw = load_results(predictions_path)
    evaluable = filter_evaluable(raw)

    summary = summarize(evaluable, GROUP_COLUMNS)
    calibration = calibration_table(evaluable)
    confusion_long = confusion_long_table(evaluable)
    truncated = truncated_diagnostic(evaluable)
    comparison = build_slm_comparison(
        summary, slm_results_path=slm_results_path
    )
    history = load_training_history(results_dir)
    run_summaries = load_run_summaries(results_dir)

    token_audit_path = results_dir / "token_audit.csv"
    token_audit = (
        pd.read_csv(token_audit_path)
        if token_audit_path.exists()
        else pd.DataFrame()
    )

    outputs = {
        "summary_dev": out_dir / "summary_dev.csv",
        "calibration_dev": out_dir / "calibration_dev.csv",
        "confusion_dev": out_dir / "confusion_dev.csv",
        "truncated_diagnostic": out_dir / "truncated_diagnostic.csv",
        "slm_comparison_e0_e1": out_dir / "slm_comparison_e0_e1.csv",
        "train_history": out_dir / "train_history.csv",
        "token_audit_summary": out_dir / "token_audit_summary.csv",
        "run_summaries": out_dir / "run_summaries.csv",
        "report": out_dir / "BASELINES_REPORT.md",
    }
    summary.to_csv(outputs["summary_dev"], index=False)
    calibration.to_csv(outputs["calibration_dev"], index=False)
    confusion_long.to_csv(outputs["confusion_dev"], index=False)
    truncated.to_csv(outputs["truncated_diagnostic"], index=False)
    comparison.to_csv(outputs["slm_comparison_e0_e1"], index=False)
    history.to_csv(outputs["train_history"], index=False)
    token_audit.to_csv(outputs["token_audit_summary"], index=False)
    run_summaries.to_csv(outputs["run_summaries"], index=False)

    token_columns = [
        "model_id",
        "split",
        "evidence_condition",
        "n",
        "median",
        "p95",
        "p99",
        "max",
        "max_length",
        "n_truncated",
        "pct_truncated",
    ]
    history_columns = [
        "run_id",
        "epoch",
        "train_loss",
        "calibration_loss",
        "calibration_macro_f1",
        "seconds",
        "is_best",
    ]
    summary_columns = [
        "model_id",
        "evidence_condition",
        "adaptation",
        "n",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "f1_A",
        "f1_B",
        "f1_C",
        "f1_D",
    ]
    comparison_columns = [
        "source",
        "model_id",
        "adaptation",
        "evidence_condition",
        "n",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
    ]
    calibration_columns = [
        "model_id",
        "evidence_condition",
        "adaptation",
        "n",
        "brier",
        "ece",
        "entropy",
        "log_loss",
    ]

    report = f"""# Informe de baselines BERT

Generado automáticamente a partir de `{predictions_path}`.

## Protocolo

- Rama paralela al experimento principal: no modifica splits, prompts ni el
  runner de los SLM.
- Condiciones evaluadas: E0 (claim) y E1 (claim + evidencia gold).
- Entrenamiento con `data/processed/train.json`; selección de checkpoint por
  macro-F1 en `data/processed/calib.json`; evaluación final única sobre los
  491 claims de `data/processed/dev.json`.
- Una sola semilla: `42` (la semilla global del proyecto), propagada a
  Python, NumPy, PyTorch, CUDA, inicialización de la cabeza y orden de lotes.
- Pérdida: cross-entropy ponderada por frecuencia inversa de clase calculada
  solo con `train`.
- Entrada BERT: par `(claim, evidencia)`; en E1 se trunca primero la evidencia
  con `only_second`. ModernBERT usa `max_length=4096`.
- El baseline mayoritario predice la etiqueta más frecuente de `train`
  (`Refuted`) y se incluye como referencia trivial.

## Auditoría de tokens

{_markdown_table(token_audit, token_columns, float_digits=1)}

## Resumen de entrenamientos

{_markdown_table(run_summaries)}

### Historial por época

{_markdown_table(history, history_columns)}

## Rendimiento en dev

{_markdown_table(summary, summary_columns)}

## Calibración en dev

{_markdown_table(calibration, calibration_columns)}

## Diagnóstico de truncado en E1

{_markdown_table(truncated, [
    "model_id", "evidence_condition", "truncated", "n",
    "accuracy", "balanced_accuracy", "macro_f1",
])}

## Comparación con SLM en E0/E1

{_markdown_table(comparison, comparison_columns)}

Las matrices de confusión completas están en `confusion_dev.csv`.

## Limitaciones

- Una sola semilla: no se estima variabilidad de entrenamiento entre semillas.
- `bert-base-uncased` trunca una fracción pequeña de E1; el diagnóstico por
  truncado es descriptivo y no modifica la partición oficial.
- Los baselines son externos: no responden a las hipótesis H1-H10 ni entran en
  las 60 celdas del diseño factorial de los SLM.
- La comparación con SLM reutiliza los resultados ya existentes de E0/E1 y no
  los reentrena.
"""
    outputs["report"].write_text(report, encoding="utf-8")
    return outputs
