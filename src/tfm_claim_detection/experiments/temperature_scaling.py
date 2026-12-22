"""Temperature scaling post-hoc para las probabilidades de clase.

El ajuste estima un único escalar ``T`` por modelo minimizando la log-loss
multiclase sobre un split de calibración y lo aplica sin reajustar al split de
evaluación. Como ``T > 0``, el escalado es monótono sobre los logits y no
cambia ``argmax`` ni las predicciones.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

from tfm_claim_detection.experiments.evaluation import (
    expected_calibration_error,
    multiclass_brier,
    predictive_entropy,
)
from tfm_claim_detection.models.labels import CLASS_CODES

N_CLASSES = len(CLASS_CODES)
DEFAULT_LOG_T_BOUNDS = (-4.605170, 6.907755)
EPS = 1e-15

MODEL_METRIC_COLUMNS = [
    "model_id",
    "family",
    "size",
    "T",
    "n_dev",
    "n_dev_claims",
    "nll_raw",
    "nll_cal",
    "delta_nll",
    "brier_raw",
    "brier_cal",
    "delta_brier",
    "ece_raw",
    "ece_cal",
    "delta_ece",
    "entropy_raw",
    "entropy_cal",
    "mean_confidence_raw",
    "mean_confidence_cal",
    "accuracy_raw",
    "accuracy_cal",
    "macro_f1_raw",
    "macro_f1_cal",
    "argmax_changes",
    "ece_bins",
]

CONDITION_METRIC_COLUMNS = [
    "model_id",
    "family",
    "size",
    "evidence_condition",
    "adaptation",
    "T",
    "n",
    "nll_raw",
    "nll_cal",
    "delta_nll",
    "brier_raw",
    "brier_cal",
    "delta_brier",
    "ece_raw",
    "ece_cal",
    "delta_ece",
    "entropy_raw",
    "entropy_cal",
    "mean_confidence_raw",
    "mean_confidence_cal",
    "accuracy_raw",
    "accuracy_cal",
    "argmax_changes",
    "ece_bins",
]

CLASS_METRIC_COLUMNS = [
    "model_id",
    "family",
    "size",
    "y_true_code",
    "n",
    "support_rate",
    "mean_p_raw",
    "mean_p_cal",
    "gap_raw",
    "gap_cal",
    "brier_class_raw",
    "brier_class_cal",
    "ece_class_raw",
    "ece_class_cal",
    "ece_bins",
]

RELIABILITY_BIN_COLUMNS = [
    "model_id",
    "variant",
    "temperature",
    "bin_index",
    "bin_lower",
    "bin_upper",
    "n",
    "mean_confidence",
    "accuracy",
    "gap",
]


def _validate_logits(logits) -> np.ndarray:
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != N_CLASSES:
        raise ValueError(
            f"Se esperaba una matriz (n, {N_CLASSES}) de logits; "
            f"forma recibida: {array.shape}"
        )
    if len(array) == 0:
        raise ValueError("No hay logits para procesar.")
    if not np.isfinite(array).all():
        raise ValueError("Los logits contienen valores no finitos.")
    return array


def _validate_bounds(bounds: Sequence[float]) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError("`bounds` debe contener dos valores para log(T).")
    lower, upper = float(bounds[0]), float(bounds[1])
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise ValueError(
            f"Bounds de log(T) inválidos: ({lower}, {upper})."
        )
    if not np.isfinite(np.exp(upper)) or np.exp(lower) <= 0:
        raise ValueError(
            "Los bounds de log(T) deben producir temperaturas finitas > 0."
        )
    return lower, upper


def canonical_matrix(
    df: pd.DataFrame,
    values_column: str,
    labels_column: str = "class_labels",
) -> np.ndarray:
    """Extrae una matriz reordenada al orden canónico A-D."""
    missing = [
        column
        for column in (values_column, labels_column)
        if column not in df.columns
    ]
    if missing:
        raise ValueError(
            f"Faltan columnas para extraer {values_column}: {missing}"
        )

    rows = []
    values_series = df[values_column].to_numpy()
    labels_series = df[labels_column].to_numpy()

    for position, (values, labels) in enumerate(
        zip(values_series, labels_series, strict=True)
    ):
        if not isinstance(values, (list, tuple, np.ndarray)):
            raise ValueError(
                f"Falta {values_column} en la fila {position}."
            )
        if not isinstance(labels, (list, tuple, np.ndarray)):
            raise ValueError(
                f"Falta {labels_column} en la fila {position}."
            )
        if len(values) != len(labels):
            raise ValueError(
                f"{values_column} y {labels_column} desalineados en la "
                f"fila {position}."
            )
        if len(set(labels)) != len(labels):
            raise ValueError(
                f"Etiquetas duplicadas en {labels_column} fila {position}."
            )

        by_label = dict(zip(labels, values, strict=True))
        absent = [code for code in CLASS_CODES if code not in by_label]
        if absent:
            raise ValueError(
                f"Faltan clases {absent} en {values_column} fila {position}."
            )
        rows.append([float(by_label[code]) for code in CLASS_CODES])

    array = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(
            f"{values_column} contiene valores no finitos."
        )
    return array


def logits_matrix(df: pd.DataFrame) -> np.ndarray:
    """Matriz de logits ordenada como A-D."""
    return canonical_matrix(df, "class_logits")


def raw_probabilities_matrix(df: pd.DataFrame) -> np.ndarray:
    """Probabilidades raw guardadas, ordenadas como A-D."""
    probabilities = canonical_matrix(df, "class_probabilities_raw")
    if np.any(probabilities < -1e-9) or np.any(probabilities > 1 + 1e-9):
        raise ValueError(
            "class_probabilities_raw contiene probabilidades fuera de [0, 1]."
        )
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError(
            "class_probabilities_raw no suma 1 en alguna fila."
        )
    return probabilities


def true_indices(y_true_codes: Iterable[str]) -> np.ndarray:
    """Convierte códigos A-D en índices enteros."""
    lookup = {code: index for index, code in enumerate(CLASS_CODES)}
    codes = [str(code) for code in y_true_codes]
    unknown = sorted({code for code in codes if code not in lookup})
    if unknown:
        raise ValueError(f"Etiquetas verdaderas desconocidas: {unknown}")
    return np.asarray([lookup[code] for code in codes], dtype=int)


def predicted_codes(probabilities) -> np.ndarray:
    """Devuelve los códigos A-D predichos por ``argmax``."""
    array = np.asarray(probabilities, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != N_CLASSES:
        raise ValueError(
            f"Se esperaba una matriz de probabilidades (n, {N_CLASSES})."
        )
    return np.asarray(CLASS_CODES, dtype=object)[array.argmax(axis=1)]


def log_softmax(logits, temperature: float = 1.0) -> np.ndarray:
    """Log-softmax estable en ``float64``."""
    array = _validate_logits(logits)
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            f"La temperatura debe ser finita y > 0; recibida: {temperature}"
        )

    scaled = array / temperature
    if not np.isfinite(scaled).all():
        raise ValueError(
            "El escalado de logits produjo valores no finitos."
        )
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def apply_temperature(logits, temperature: float) -> np.ndarray:
    """Probabilidades ``softmax(logits / T)``."""
    return np.exp(log_softmax(logits, temperature))


def multiclass_log_loss(y_true_codes, probabilities) -> float:
    """Log-loss multiclase con el mismo recorte numérico que el análisis R."""
    array = np.asarray(probabilities, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != N_CLASSES:
        raise ValueError(
            f"Se esperaba una matriz de probabilidades (n, {N_CLASSES})."
        )
    if not np.isfinite(array).all():
        raise ValueError("Las probabilidades contienen valores no finitos.")

    indices = true_indices(y_true_codes)
    if len(indices) != len(array):
        raise ValueError(
            "y_true_codes y probabilities tienen longitudes distintas."
        )
    if len(indices) == 0:
        raise ValueError("No hay observaciones para calcular log-loss.")

    clipped = np.clip(array, EPS, 1.0 - EPS)
    p_true = clipped[np.arange(len(indices)), indices]
    return float(-np.mean(np.log(p_true)))


def _log_loss_from_logits(
    logits: np.ndarray,
    y_indices: np.ndarray,
    temperature: float,
) -> float:
    log_probabilities = log_softmax(logits, temperature)
    return float(
        -np.mean(
            log_probabilities[np.arange(len(y_indices)), y_indices]
        )
    )


def fit_temperature(
    logits,
    y_true_codes,
    bounds: Sequence[float] = DEFAULT_LOG_T_BOUNDS,
) -> dict:
    """Ajusta un único ``T`` minimizando la NLL multiclase."""
    array = _validate_logits(logits)
    indices = true_indices(y_true_codes)
    if len(indices) != len(array):
        raise ValueError(
            "y_true_codes y logits tienen longitudes distintas."
        )
    lower, upper = _validate_bounds(bounds)

    def objective(log_temperature: float) -> float:
        return _log_loss_from_logits(
            array,
            indices,
            float(np.exp(log_temperature)),
        )

    result = minimize_scalar(
        objective,
        bounds=(lower, upper),
        method="bounded",
        options={"xatol": 1e-8},
    )

    log_t = float(result.x)
    temperature = float(np.exp(log_t))
    nll_raw = _log_loss_from_logits(array, indices, 1.0)
    nll_scaled = _log_loss_from_logits(array, indices, temperature)
    tolerance = 1e-5
    at_bound = bool(
        np.isclose(log_t, lower, rtol=0.0, atol=tolerance)
        or np.isclose(log_t, upper, rtol=0.0, atol=tolerance)
    )

    return {
        "T": temperature,
        "log_T": log_t,
        "n": int(len(array)),
        "nll_raw": nll_raw,
        "nll_scaled": nll_scaled,
        "delta_nll": nll_scaled - nll_raw,
        "converged": bool(result.success),
        "at_bound": at_bound,
        "optimizer_message": str(result.message),
    }


def validate_condition_coverage(
    df: pd.DataFrame,
    expected_conditions: Iterable[tuple[str, str]],
    expected_models: Iterable[str] | None = None,
    require_balanced: bool = True,
) -> dict:
    """Valida que estén todas las celdas modelo × condición esperadas."""
    required = {"model_id", "evidence_condition", "adaptation"}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(
            f"Faltan columnas para validar cobertura: {missing_columns}"
        )
    if len(df) == 0:
        raise ValueError("No hay filas para validar cobertura.")

    expected_cells = {tuple(cell) for cell in expected_conditions}
    if not expected_cells:
        raise ValueError("No hay condiciones esperadas.")

    if df[list(required)].isna().any().any():
        raise ValueError(
            "Hay valores nulos en las columnas de modelo/condición."
        )
    if "experiment_id" in df.columns and df["experiment_id"].duplicated().any():
        duplicated = df.loc[
            df["experiment_id"].duplicated(), "experiment_id"
        ].tolist()
        raise ValueError(
            "experiment_id duplicado: "
            + ", ".join(map(str, duplicated[:5]))
        )

    found_models = set(df["model_id"].astype(str))
    if expected_models is not None:
        expected_model_set = {str(model) for model in expected_models}
        missing_models = sorted(expected_model_set - found_models)
        unexpected_models = sorted(found_models - expected_model_set)
        if missing_models or unexpected_models:
            raise ValueError(
                "Modelos inesperados en la cobertura: "
                f"faltan={missing_models}, sobran={unexpected_models}"
            )

    counts_per_model = {}
    rows_per_condition = None

    for model_id, group in df.groupby("model_id", sort=True):
        counts = group.groupby(
            ["evidence_condition", "adaptation"]
        ).size()
        found_cells = set(counts.index)
        missing_cells = sorted(expected_cells - found_cells)
        unexpected_cells = sorted(found_cells - expected_cells)
        if missing_cells or unexpected_cells:
            raise ValueError(
                f"Cobertura incompleta para {model_id}: "
                f"faltan={missing_cells}, sobran={unexpected_cells}"
            )
        if require_balanced and counts.nunique() > 1:
            detail = counts.to_dict()
            raise ValueError(
                f"Recuentos desiguales entre condiciones para {model_id}: "
                f"{detail}"
            )
        counts_per_model[str(model_id)] = int(len(group))
        if rows_per_condition is None:
            rows_per_condition = int(counts.iloc[0])

    return {
        "n_models": len(found_models),
        "n_conditions": len(expected_cells),
        "n_rows": int(len(df)),
        "rows_per_condition": rows_per_condition,
        "rows_per_model": counts_per_model,
    }


def fit_temperatures_per_model(
    calib_df: pd.DataFrame,
    bounds: Sequence[float] = DEFAULT_LOG_T_BOUNDS,
    fit_split: str = "calib",
) -> pd.DataFrame:
    """Ajusta una temperatura por modelo sobre todas sus condiciones."""
    if len(calib_df) == 0:
        raise ValueError("No hay filas de calibración para ajustar.")
    if "model_id" not in calib_df.columns:
        raise ValueError("Falta la columna model_id.")

    records = []
    for model_id, group in calib_df.groupby("model_id", sort=True):
        logits = logits_matrix(group)
        result = fit_temperature(
            logits,
            group["y_true_code"].to_numpy(),
            bounds=bounds,
        )

        family = (
            str(group["family"].iloc[0])
            if "family" in group.columns
            else None
        )
        size = (
            str(group["size"].iloc[0]) if "size" in group.columns else None
        )
        if "family" in group.columns and group["family"].nunique() != 1:
            raise ValueError(
                f"family no constante para el modelo {model_id}."
            )
        if "size" in group.columns and group["size"].nunique() != 1:
            raise ValueError(
                f"size no constante para el modelo {model_id}."
            )

        n_conditions = None
        if {"evidence_condition", "adaptation"}.issubset(group.columns):
            n_conditions = int(
                group[["evidence_condition", "adaptation"]]
                .drop_duplicates()
                .shape[0]
            )
        n_claims = (
            int(group["claim_id"].nunique())
            if "claim_id" in group.columns
            else None
        )

        records.append({
            "model_id": str(model_id),
            "family": family,
            "size": size,
            "fit_split": fit_split,
            "n_calib_predictions": int(len(group)),
            "n_calib_claims": n_claims,
            "n_conditions": n_conditions,
            "T": result["T"],
            "log_T": result["log_T"],
            "nll_calib_raw": result["nll_raw"],
            "nll_calib_scaled": result["nll_scaled"],
            "delta_nll_calib": result["delta_nll"],
            "converged": result["converged"],
            "at_bound": result["at_bound"],
            "optimizer_message": result["optimizer_message"],
        })

    return pd.DataFrame(records)


def _metrics_summary(
    y_true_codes,
    probabilities: np.ndarray,
    n_bins: int,
) -> dict:
    codes = np.asarray([str(code) for code in y_true_codes], dtype=object)
    predicted = predicted_codes(probabilities)
    return {
        "n": int(len(codes)),
        "nll": multiclass_log_loss(codes, probabilities),
        "brier": multiclass_brier(codes, probabilities),
        "ece": expected_calibration_error(codes, probabilities, n_bins),
        "entropy": predictive_entropy(probabilities),
        "mean_confidence": float(probabilities.max(axis=1).mean()),
        "accuracy": float(np.mean(predicted == codes)),
    }


def _macro_f1(y_true_codes, predicted) -> float:
    return float(
        f1_score(
            y_true_codes,
            predicted,
            labels=list(CLASS_CODES),
            average="macro",
            zero_division=0,
        )
    )


def _binary_ece(probabilities, outcomes, n_bins: int) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probabilities)
    for index in range(n_bins):
        if index < n_bins - 1:
            mask = (
                (probabilities >= edges[index])
                & (probabilities < edges[index + 1])
            )
        else:
            mask = (
                (probabilities >= edges[index])
                & (probabilities <= edges[index + 1])
            )
        if not mask.any():
            continue
        ece += mask.mean() * abs(
            outcomes[mask].mean() - probabilities[mask].mean()
        )
    return float(ece) if n else float("nan")


def _classwise_rows(
    group: pd.DataFrame,
    model_id: str,
    family,
    size,
    temperature: float,
    raw_probabilities: np.ndarray,
    calibrated_probabilities: np.ndarray,
    n_bins: int,
) -> list[dict]:
    codes = group["y_true_code"].astype(str).to_numpy()
    rows = []
    for class_index, code in enumerate(CLASS_CODES):
        outcomes = (codes == code).astype(np.float64)
        p_raw = raw_probabilities[:, class_index]
        p_cal = calibrated_probabilities[:, class_index]
        support_rate = float(outcomes.mean())
        mean_p_raw = float(p_raw.mean())
        mean_p_cal = float(p_cal.mean())
        rows.append({
            "model_id": model_id,
            "family": family,
            "size": size,
            "y_true_code": code,
            "n": int(len(group)),
            "support_rate": support_rate,
            "mean_p_raw": mean_p_raw,
            "mean_p_cal": mean_p_cal,
            "gap_raw": support_rate - mean_p_raw,
            "gap_cal": support_rate - mean_p_cal,
            "brier_class_raw": float(
                np.mean((p_raw - outcomes) ** 2)
            ),
            "brier_class_cal": float(
                np.mean((p_cal - outcomes) ** 2)
            ),
            "ece_class_raw": _binary_ece(p_raw, outcomes, n_bins),
            "ece_class_cal": _binary_ece(p_cal, outcomes, n_bins),
            "ece_bins": n_bins,
        })
    return rows


def _reliability_bins(
    model_id: str,
    variant: str,
    temperature: float,
    y_true_codes,
    probabilities: np.ndarray,
    n_bins: int,
) -> list[dict]:
    confidence = probabilities.max(axis=1)
    predicted = predicted_codes(probabilities)
    correct = predicted == np.asarray(y_true_codes, dtype=object)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []

    for index in range(n_bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index < n_bins - 1:
            mask = (confidence >= lower) & (confidence < upper)
        else:
            mask = (confidence >= lower) & (confidence <= upper)
        count = int(mask.sum())
        if count > 0:
            mean_confidence = float(confidence[mask].mean())
            accuracy = float(correct[mask].mean())
            gap = accuracy - mean_confidence
        else:
            mean_confidence = float("nan")
            accuracy = float("nan")
            gap = float("nan")
        rows.append({
            "model_id": model_id,
            "variant": variant,
            "temperature": float(temperature),
            "bin_index": index,
            "bin_lower": lower,
            "bin_upper": upper,
            "n": count,
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
            "gap": gap,
        })
    return rows


def _temperature_map(temperatures_df: pd.DataFrame) -> dict[str, float]:
    required = {"model_id", "T"}
    missing = sorted(required - set(temperatures_df.columns))
    if missing:
        raise ValueError(
            f"Faltan columnas en temperaturas: {missing}"
        )
    if temperatures_df["model_id"].duplicated().any():
        raise ValueError("Hay model_id duplicados en temperaturas.")
    result = {}
    for row in temperatures_df.itertuples(index=False):
        temperature = float(row.T)
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                f"Temperatura inválida para {row.model_id}: {temperature}"
            )
        result[str(row.model_id)] = temperature
    return result


def evaluate_temperature_scaling(
    dev_df: pd.DataFrame,
    temperatures_df: pd.DataFrame,
    n_bins: int = 10,
) -> dict[str, pd.DataFrame]:
    """Aplica las temperaturas por modelo y evalúa antes/después en ``dev``."""
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
        raise ValueError("`n_bins` debe ser un entero >= 2.")
    n_bins = int(n_bins)
    if len(dev_df) == 0:
        raise ValueError("No hay filas de evaluación.")

    required = {
        "experiment_id",
        "claim_id",
        "model_id",
        "family",
        "size",
        "evidence_condition",
        "adaptation",
        "y_true_code",
    }
    missing = sorted(required - set(dev_df.columns))
    if missing:
        raise ValueError(
            f"Faltan columnas para evaluar en dev: {missing}"
        )

    temperatures = _temperature_map(temperatures_df)
    dev_models = set(dev_df["model_id"].astype(str))
    missing_temperatures = sorted(dev_models - set(temperatures))
    extra_temperatures = sorted(set(temperatures) - dev_models)
    if missing_temperatures or extra_temperatures:
        raise ValueError(
            "Temperaturas y modelos de dev no coinciden: "
            f"sin T={missing_temperatures}, "
            f"con T sobrante={extra_temperatures}"
        )

    model_rows = []
    condition_rows = []
    class_rows = []
    reliability_rows = []
    prediction_frames = []

    for raw_key, group in dev_df.groupby(
        [
            "model_id",
            "family",
            "size",
            "evidence_condition",
            "adaptation",
        ],
        sort=True,
        dropna=False,
    ):
        (
            model_id,
            family,
            size,
            evidence_condition,
            adaptation,
        ) = raw_key
        model_id = str(model_id)
        temperature = temperatures[model_id]
        raw_probabilities = raw_probabilities_matrix(group)
        logits = logits_matrix(group)
        calibrated_probabilities = apply_temperature(logits, temperature)
        y_codes = group["y_true_code"].astype(str).to_numpy()

        raw_metrics = _metrics_summary(
            y_codes, raw_probabilities, n_bins
        )
        cal_metrics = _metrics_summary(
            y_codes, calibrated_probabilities, n_bins
        )
        raw_predicted = predicted_codes(raw_probabilities)
        cal_predicted = predicted_codes(calibrated_probabilities)
        argmax_changes = int((raw_predicted != cal_predicted).sum())

        condition_rows.append({
            "model_id": model_id,
            "family": family,
            "size": size,
            "evidence_condition": evidence_condition,
            "adaptation": adaptation,
            "T": temperature,
            "n": raw_metrics["n"],
            "nll_raw": raw_metrics["nll"],
            "nll_cal": cal_metrics["nll"],
            "delta_nll": cal_metrics["nll"] - raw_metrics["nll"],
            "brier_raw": raw_metrics["brier"],
            "brier_cal": cal_metrics["brier"],
            "delta_brier": cal_metrics["brier"] - raw_metrics["brier"],
            "ece_raw": raw_metrics["ece"],
            "ece_cal": cal_metrics["ece"],
            "delta_ece": cal_metrics["ece"] - raw_metrics["ece"],
            "entropy_raw": raw_metrics["entropy"],
            "entropy_cal": cal_metrics["entropy"],
            "mean_confidence_raw": raw_metrics["mean_confidence"],
            "mean_confidence_cal": cal_metrics["mean_confidence"],
            "accuracy_raw": raw_metrics["accuracy"],
            "accuracy_cal": cal_metrics["accuracy"],
            "argmax_changes": argmax_changes,
            "ece_bins": n_bins,
        })

        prediction_frames.append(
            pd.DataFrame({
                "experiment_id": group["experiment_id"].to_numpy(),
                "claim_id": group["claim_id"].to_numpy(),
                "model_id": group["model_id"].astype(str).to_numpy(),
                "family": group["family"].to_numpy(),
                "size": group["size"].to_numpy(),
                "evidence_condition": group[
                    "evidence_condition"
                ].to_numpy(),
                "adaptation": group["adaptation"].to_numpy(),
                "y_true_code": y_codes,
                "y_pred_code": group["label_parsed"].to_numpy()
                if "label_parsed" in group.columns
                else raw_predicted,
                "y_pred_raw_logits_code": raw_predicted,
                "y_pred_cal_code": cal_predicted,
                "T": temperature,
                "logit_a": logits[:, 0],
                "logit_b": logits[:, 1],
                "logit_c": logits[:, 2],
                "logit_d": logits[:, 3],
                "p_a": raw_probabilities[:, 0],
                "p_b": raw_probabilities[:, 1],
                "p_c": raw_probabilities[:, 2],
                "p_d": raw_probabilities[:, 3],
                "p_cal_a": calibrated_probabilities[:, 0],
                "p_cal_b": calibrated_probabilities[:, 1],
                "p_cal_c": calibrated_probabilities[:, 2],
                "p_cal_d": calibrated_probabilities[:, 3],
                "predicted_confidence_raw": (
                    raw_probabilities.max(axis=1)
                ),
                "predicted_confidence_cal": (
                    calibrated_probabilities.max(axis=1)
                ),
                "argmax_changed": raw_predicted != cal_predicted,
            })
        )

    # Agregado por modelo a partir de todas sus condiciones.
    for raw_model_id, group in dev_df.groupby("model_id", sort=True):
        model_id = str(raw_model_id)
        family = str(group["family"].iloc[0])
        size = str(group["size"].iloc[0])
        temperature = temperatures[model_id]
        raw_probabilities = raw_probabilities_matrix(group)
        logits = logits_matrix(group)
        calibrated_probabilities = apply_temperature(logits, temperature)
        y_codes = group["y_true_code"].astype(str).to_numpy()

        raw_metrics = _metrics_summary(
            y_codes, raw_probabilities, n_bins
        )
        cal_metrics = _metrics_summary(
            y_codes, calibrated_probabilities, n_bins
        )
        raw_predicted = predicted_codes(raw_probabilities)
        cal_predicted = predicted_codes(calibrated_probabilities)
        argmax_changes = int((raw_predicted != cal_predicted).sum())

        class_rows.extend(
            _classwise_rows(
                group,
                model_id,
                family,
                size,
                temperature,
                raw_probabilities,
                calibrated_probabilities,
                n_bins,
            )
        )
        reliability_rows.extend(
            _reliability_bins(
                model_id,
                "raw",
                1.0,
                y_codes,
                raw_probabilities,
                n_bins,
            )
        )
        reliability_rows.extend(
            _reliability_bins(
                model_id,
                "calibrated",
                temperature,
                y_codes,
                calibrated_probabilities,
                n_bins,
            )
        )

        model_rows.append({
            "model_id": model_id,
            "family": family,
            "size": size,
            "T": temperature,
            "n_dev": raw_metrics["n"],
            "n_dev_claims": int(group["claim_id"].nunique()),
            "nll_raw": raw_metrics["nll"],
            "nll_cal": cal_metrics["nll"],
            "delta_nll": cal_metrics["nll"] - raw_metrics["nll"],
            "brier_raw": raw_metrics["brier"],
            "brier_cal": cal_metrics["brier"],
            "delta_brier": cal_metrics["brier"] - raw_metrics["brier"],
            "ece_raw": raw_metrics["ece"],
            "ece_cal": cal_metrics["ece"],
            "delta_ece": cal_metrics["ece"] - raw_metrics["ece"],
            "entropy_raw": raw_metrics["entropy"],
            "entropy_cal": cal_metrics["entropy"],
            "mean_confidence_raw": raw_metrics["mean_confidence"],
            "mean_confidence_cal": cal_metrics["mean_confidence"],
            "accuracy_raw": raw_metrics["accuracy"],
            "accuracy_cal": cal_metrics["accuracy"],
            "macro_f1_raw": _macro_f1(y_codes, raw_predicted),
            "macro_f1_cal": _macro_f1(y_codes, cal_predicted),
            "argmax_changes": argmax_changes,
            "ece_bins": n_bins,
        })

    predictions = pd.concat(prediction_frames, ignore_index=True)
    if "experiment_id" in dev_df.columns:
        predictions = predictions.set_index("experiment_id").loc[
            dev_df["experiment_id"].to_numpy()
        ].reset_index()

    return {
        "by_model": pd.DataFrame(
            model_rows, columns=MODEL_METRIC_COLUMNS
        ),
        "by_condition": pd.DataFrame(
            condition_rows, columns=CONDITION_METRIC_COLUMNS
        ),
        "by_class": pd.DataFrame(
            class_rows, columns=CLASS_METRIC_COLUMNS
        ),
        "reliability_bins": pd.DataFrame(
            reliability_rows, columns=RELIABILITY_BIN_COLUMNS
        ),
        "predictions": predictions,
    }
