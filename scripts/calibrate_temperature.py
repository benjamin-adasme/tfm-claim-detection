"""Ajusta temperature scaling por modelo en calib y evalúa en dev.

Ejemplo:
    uv run tfm-claim-detection calibrate \
        --calib-results results/calib/experiments_results.jsonl \
        --dev-results results/full/experiments_results.jsonl \
        --out-dir results/calibration
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.experiments.evaluation import (
    filter_evaluable,
    load_results,
)
from tfm_claim_detection.experiments.run_manifest import (
    environment_metadata,
    git_metadata,
    sha256_file,
)
from tfm_claim_detection.experiments.temperature_scaling import (
    evaluate_temperature_scaling,
    fit_temperatures_per_model,
    validate_condition_coverage,
)


def _load_evaluable(path: Path, label: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"No existe el JSONL de {label}: {path}")
    raw = load_results(path)
    if raw.empty:
        raise ValueError(f"El JSONL de {label} no contiene resultados: {path}")
    evaluable = filter_evaluable(raw)
    if evaluable.empty:
        raise ValueError(
            f"El JSONL de {label} no tiene predicciones evaluables: {path}"
        )
    return evaluable


def _expected_design() -> tuple[list[str], list[tuple[str, str]]]:
    models_config = load_config("models.yaml")
    experiments_config = load_config("experiments.yaml")
    expected_models = [
        str(model["model_id"]) for model in models_config["models"]
    ]
    main = experiments_config["main"]
    expected_conditions = [
        (str(evidence), str(adaptation))
        for evidence in main["evidence_conditions"]
        for adaptation in main["adaptations"]
    ]
    return expected_models, expected_conditions


def _load_protocol() -> dict:
    full_config = load_config("calibration.yaml")
    if "temperature_scaling" not in full_config:
        raise ValueError(
            "configs/calibration.yaml debe contener temperature_scaling."
        )
    protocol = dict(full_config["temperature_scaling"])

    exact_values = {
        "fit_split": "calib",
        "eval_split": "dev",
        "granularity": "model",
        "fit_conditions": "all",
        "objective": "nll",
        "parameterization": "log_temperature",
        "optimizer": "bounded_brent",
    }
    for key, expected in exact_values.items():
        if protocol.get(key) != expected:
            raise ValueError(
                f"Protocolo no soportado en calibration.yaml: "
                f"{key}={protocol.get(key)!r} (esperado {expected!r})."
            )

    bounds = protocol.get("log_temperature_bounds")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError(
            "log_temperature_bounds debe ser una lista de dos valores."
        )
    n_bins = protocol.get("ece_bins")
    if not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("ece_bins debe ser un entero >= 2.")
    return protocol


def _input_metadata(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe la entrada: {path}")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _json_records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Ajusta un T por modelo sobre todas las condiciones de calib "
            "y evalúa antes/después en dev."
        )
    )
    ap.add_argument(
        "--calib-results",
        default=str(project_path("results/calib/experiments_results.jsonl")),
    )
    ap.add_argument(
        "--dev-results",
        default=str(project_path("results/full/experiments_results.jsonl")),
    )
    ap.add_argument(
        "--out-dir",
        default=str(project_path("results/calibration")),
    )
    args = ap.parse_args()

    protocol = _load_protocol()
    expected_models, expected_conditions = _expected_design()

    calib_results = Path(args.calib_results)
    dev_results = Path(args.dev_results)

    calib = _load_evaluable(calib_results, "calib")
    dev = _load_evaluable(dev_results, "dev")

    overlap = sorted(
        set(calib["claim_id"].astype(str)) & set(dev["claim_id"].astype(str))
    )
    if overlap:
        raise ValueError(
            "Hay claim_id compartidos entre calib y dev: "
            + ", ".join(overlap[:5])
        )

    calib_coverage = validate_condition_coverage(
        calib,
        expected_conditions=expected_conditions,
        expected_models=expected_models,
    )
    dev_coverage = validate_condition_coverage(
        dev,
        expected_conditions=expected_conditions,
        expected_models=expected_models,
    )

    bounds = tuple(float(value) for value in protocol["log_temperature_bounds"])
    n_bins = int(protocol["ece_bins"])

    temperatures = fit_temperatures_per_model(
        calib,
        bounds=bounds,
        fit_split=protocol["fit_split"],
    )
    temperatures.insert(
        3, "fit_conditions", str(protocol["fit_conditions"])
    )

    evaluation = evaluate_temperature_scaling(
        dev,
        temperatures,
        n_bins=n_bins,
    )
    by_model = evaluation["by_model"]
    by_condition = evaluation["by_condition"]
    by_class = evaluation["by_class"]
    reliability_bins = evaluation["reliability_bins"]
    predictions = evaluation["predictions"]

    total_argmax_changes = int(by_model["argmax_changes"].sum())
    if total_argmax_changes != 0:
        raise ValueError(
            "La temperatura cambió el argmax en "
            f"{total_argmax_changes} predicciones de dev; "
            "temperature scaling debe preservar las predicciones."
        )

    warnings = []
    if not bool(temperatures["converged"].all()):
        bad = temperatures.loc[
            ~temperatures["converged"], "model_id"
        ].tolist()
        warnings.append(f"Optimizador no convergió para: {bad}")
    if bool(temperatures["at_bound"].any()):
        bad = temperatures.loc[
            temperatures["at_bound"], "model_id"
        ].tolist()
        warnings.append(
            "Temperatura en el límite del optimizador para "
            f"{bad}; ampliar log_temperature_bounds en calib."
        )

    out_dir = Path(args.out_dir)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    temperatures_path = tables_dir / "temperatures.csv"
    by_model_path = tables_dir / "dev_calibration_by_model.csv"
    by_condition_path = tables_dir / "dev_calibration_by_condition.csv"
    by_class_path = tables_dir / "dev_calibration_by_class.csv"
    reliability_path = tables_dir / "dev_reliability_bins.csv"
    predictions_path = out_dir / "dev_predictions_calibrated.parquet"

    temperatures.to_csv(temperatures_path, index=False)
    by_model.to_csv(by_model_path, index=False)
    by_condition.to_csv(by_condition_path, index=False)
    by_class.to_csv(by_class_path, index=False)
    reliability_bins.to_csv(reliability_path, index=False)
    predictions.to_parquet(predictions_path, index=False)

    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "command": "calibrate_temperature",
        "args": _json_safe(vars(args)),
        "git": git_metadata(),
        "environment": environment_metadata(),
        "configs": {
            name: load_config(name)
            for name in (
                "calibration.yaml",
                "models.yaml",
                "experiments.yaml",
                "inference.yaml",
                "project.yaml",
            )
        },
        "inputs": {
            "calib_results": _input_metadata(calib_results),
            "dev_results": _input_metadata(dev_results),
        },
        "protocol": protocol,
        "validation": {
            "calib_coverage": calib_coverage,
            "dev_coverage": dev_coverage,
            "n_calib_evaluable": int(len(calib)),
            "n_dev_evaluable": int(len(dev)),
            "argmax_changes_total": total_argmax_changes,
            "warnings": warnings,
        },
        "calibration": {
            "temperatures": _json_records(temperatures),
            "dev_by_model": _json_records(by_model),
        },
        "outputs": {
            "temperatures": str(temperatures_path),
            "dev_calibration_by_model": str(by_model_path),
            "dev_calibration_by_condition": str(by_condition_path),
            "dev_calibration_by_class": str(by_class_path),
            "dev_reliability_bins": str(reliability_path),
            "dev_predictions_calibrated": str(predictions_path),
        },
    }
    manifest_path = out_dir / "calibration_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Calib evaluable: {len(calib)} | Dev evaluable: {len(dev)}")
    print(f"Cobertura calib: {calib_coverage}")
    print(f"Cobertura dev:   {dev_coverage}")
    print("\nTemperaturas ajustadas en calib:")
    print(
        temperatures[[
            "model_id",
            "n_calib_predictions",
            "n_conditions",
            "T",
            "nll_calib_raw",
            "nll_calib_scaled",
            "converged",
            "at_bound",
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    print("\nEvaluación en dev (antes -> después):")
    print(
        by_model[[
            "model_id",
            "T",
            "nll_raw",
            "nll_cal",
            "brier_raw",
            "brier_cal",
            "ece_raw",
            "ece_cal",
            "accuracy_raw",
            "accuracy_cal",
            "argmax_changes",
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )
    for warning in warnings:
        print(f"AVISO: {warning}")
    print(f"\nArtefactos escritos en: {out_dir}")
    print(f"Manifiesto: {manifest_path}")


if __name__ == "__main__":
    main()
