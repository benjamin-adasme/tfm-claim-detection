import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfm_claim_detection.config import load_config
from tfm_claim_detection.experiments.temperature_scaling import (
    CLASS_METRIC_COLUMNS,
    CONDITION_METRIC_COLUMNS,
    MODEL_METRIC_COLUMNS,
    RELIABILITY_BIN_COLUMNS,
    apply_temperature,
    canonical_matrix,
    evaluate_temperature_scaling,
    fit_temperature,
    fit_temperatures_per_model,
    log_softmax,
    logits_matrix,
    multiclass_log_loss,
    raw_probabilities_matrix,
    validate_condition_coverage,
)
from tfm_claim_detection.models.labels import CLASS_CODES


def _softmax(logits):
    array = np.asarray(logits, dtype=float)
    shifted = array - array.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _record(
    logits,
    y_true_code,
    *,
    model_id="m1",
    family="fam",
    size="small",
    claim_id="c0",
    evidence="E1",
    adaptation="zero_shot",
    labels=None,
    index=0,
):
    canonical = np.asarray(logits, dtype=float)
    canonical_probabilities = _softmax(canonical[None, :])[0]
    labels = list(labels or CLASS_CODES)
    order = [CLASS_CODES.index(label) for label in labels]
    predicted = CLASS_CODES[int(canonical.argmax())]
    return {
        "experiment_id": (
            f"{claim_id}_{model_id}_{evidence}_{adaptation}_{index}"
        ),
        "claim_id": claim_id,
        "model_id": model_id,
        "family": family,
        "size": size,
        "evidence_condition": evidence,
        "adaptation": adaptation,
        "y_true_code": y_true_code,
        "label_parsed": predicted,
        "valid_output": True,
        "error_type": None,
        "class_labels": labels,
        "class_logits": [float(canonical[i]) for i in order],
        "class_probabilities_raw": [
            float(canonical_probabilities[i]) for i in order
        ],
    }


def _frame(records):
    return pd.DataFrame(records)


def test_canonical_matrices_reorder_by_class_labels():
    logits = [1.0, 2.0, 3.0, 4.0]
    record = _record(
        logits,
        "A",
        labels=["D", "C", "B", "A"],
    )
    df = _frame([record])

    assert logits_matrix(df)[0].tolist() == pytest.approx(logits)
    assert raw_probabilities_matrix(df)[0] == pytest.approx(
        _softmax(np.asarray([logits]))[0]
    )
    assert canonical_matrix(df, "class_logits")[0].tolist() == pytest.approx(
        logits
    )


def test_canonical_matrix_rejects_missing_class():
    record = _record([1.0, 2.0, 3.0, 4.0], "A")
    record["class_labels"] = ["A", "B", "C"]
    record["class_logits"] = [1.0, 2.0, 3.0]

    with pytest.raises(ValueError, match="Faltan clases"):
        canonical_matrix(_frame([record]), "class_logits")


def test_apply_temperature_identity_and_argmax_invariance():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=(50, 4))
    base_probabilities = apply_temperature(logits, 1.0)

    assert base_probabilities == pytest.approx(_softmax(logits))
    assert log_softmax(logits, 1.0) == pytest.approx(np.log(_softmax(logits)))
    base_argmax = base_probabilities.argmax(axis=1)

    for temperature in (0.01, 0.5, 2.0, 20.0, 1000.0):
        probabilities = apply_temperature(logits, temperature)
        assert np.isfinite(probabilities).all()
        assert probabilities.sum(axis=1) == pytest.approx(1.0)
        assert (probabilities >= 0).all()
        assert np.array_equal(probabilities.argmax(axis=1), base_argmax)


def test_apply_temperature_rejects_non_positive_temperature():
    logits = np.ones((2, 4))

    for temperature in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperatura"):
            apply_temperature(logits, temperature)


def test_multiclass_log_loss_reference_values():
    codes = ["A", "B", "C", "D"]
    perfect = np.eye(4)
    uniform = np.full((4, 4), 0.25)
    wrong = np.zeros((4, 4))
    wrong[:, 0] = 1.0

    assert multiclass_log_loss(codes, perfect) == pytest.approx(0.0, abs=1e-12)
    assert multiclass_log_loss(codes, uniform) == pytest.approx(math.log(4))
    assert multiclass_log_loss(codes, wrong) == pytest.approx(
        -0.75 * math.log(1e-15), rel=1e-12
    )


def test_fit_temperature_scales_with_logit_scale():
    rng = np.random.default_rng(7)
    base_logits = rng.normal(0, 0.25, size=(300, 4))
    y_codes = rng.choice(list(CLASS_CODES), size=300)
    bounds = (-6.0, 8.0)

    base = fit_temperature(base_logits, y_codes, bounds=bounds)
    scaled = fit_temperature(base_logits * 3.0, y_codes, bounds=bounds)

    assert base["converged"] is True
    assert scaled["converged"] is True
    assert base["at_bound"] is False
    assert scaled["at_bound"] is False
    assert scaled["nll_scaled"] == pytest.approx(
        base["nll_scaled"], rel=1e-4
    )
    assert scaled["T"] == pytest.approx(3.0 * base["T"], rel=1e-4)
    assert base["nll_scaled"] <= base["nll_raw"]
    assert base["delta_nll"] == pytest.approx(
        base["nll_scaled"] - base["nll_raw"]
    )


def test_fit_temperature_flags_upper_bound():
    logits = np.tile([10.0, 0.0, 0.0, 0.0], (20, 1))
    y_codes = ["B"] * 20
    bounds = (-4.6, math.log(10.0))

    result = fit_temperature(logits, y_codes, bounds=bounds)

    assert result["converged"] is True
    assert result["at_bound"] is True
    assert result["T"] == pytest.approx(10.0, rel=1e-6)
    assert result["nll_scaled"] < result["nll_raw"]


def test_fit_temperature_is_stable_with_large_logits():
    rng = np.random.default_rng(11)
    logits = rng.normal(25.0, 2.0, size=(100, 4))
    y_codes = rng.choice(list(CLASS_CODES), size=100)

    result = fit_temperature(logits, y_codes)

    assert np.isfinite(result["T"])
    assert result["T"] > 0
    assert np.isfinite(result["nll_raw"])
    assert np.isfinite(result["nll_scaled"])
    assert result["converged"] is True


def test_fit_temperatures_per_model_metadata():
    rng = np.random.default_rng(3)
    records = []
    for model_id, family, size in (
        ("m1", "fam1", "small"),
        ("m2", "fam2", "large"),
    ):
        for condition_index, (evidence, adaptation) in enumerate(
            (("E1", "zero_shot"), ("E2", "few_shot"))
        ):
            for claim_index in range(3):
                logits = rng.normal(0, 1, size=4).tolist()
                records.append(
                    _record(
                        logits,
                        CLASS_CODES[claim_index % 4],
                        model_id=model_id,
                        family=family,
                        size=size,
                        claim_id=f"c{claim_index}",
                        evidence=evidence,
                        adaptation=adaptation,
                        index=condition_index,
                    )
                )
    frame = _frame(records)

    temperatures = fit_temperatures_per_model(frame)

    assert temperatures["model_id"].tolist() == ["m1", "m2"]
    assert temperatures["n_calib_predictions"].tolist() == [6, 6]
    assert temperatures["n_calib_claims"].tolist() == [3, 3]
    assert temperatures["n_conditions"].tolist() == [2, 2]
    assert temperatures["family"].tolist() == ["fam1", "fam2"]
    assert temperatures["size"].tolist() == ["small", "large"]
    assert (temperatures["fit_split"] == "calib").all()
    assert (temperatures["T"] > 0).all()


def _coverage_frame():
    rng = np.random.default_rng(5)
    records = []
    for model_id in ("m1", "m2"):
        for condition_index, (evidence, adaptation) in enumerate(
            (("E1", "zero_shot"), ("E2", "few_shot"))
        ):
            records.extend(
                _record(
                    rng.normal(0, 1, size=4).tolist(),
                    CLASS_CODES[row_index],
                    model_id=model_id,
                    claim_id=f"c{row_index}",
                    evidence=evidence,
                    adaptation=adaptation,
                    index=condition_index,
                )
                for row_index in range(2)
            )
    return _frame(records)


def test_validate_condition_coverage_accepts_complete_design():
    frame = _coverage_frame()
    summary = validate_condition_coverage(
        frame,
        expected_conditions=[("E1", "zero_shot"), ("E2", "few_shot")],
        expected_models=["m1", "m2"],
    )

    assert summary["n_models"] == 2
    assert summary["n_conditions"] == 2
    assert summary["n_rows"] == 8
    assert summary["rows_per_condition"] == 2
    assert summary["rows_per_model"] == {"m1": 4, "m2": 4}


def test_validate_condition_coverage_rejects_missing_condition():
    frame = _coverage_frame()
    frame = frame[
        ~(
            (frame["model_id"] == "m1")
            & (frame["evidence_condition"] == "E2")
        )
    ].reset_index(drop=True)

    with pytest.raises(ValueError, match="Cobertura incompleta"):
        validate_condition_coverage(
            frame,
            expected_conditions=[("E1", "zero_shot"), ("E2", "few_shot")],
            expected_models=["m1", "m2"],
        )


def test_validate_condition_coverage_rejects_unbalanced_counts():
    frame = _coverage_frame()
    extra = _record(
        [1.0, 0.0, 0.0, 0.0],
        "A",
        model_id="m1",
        claim_id="extra",
        evidence="E1",
        adaptation="zero_shot",
        index=99,
    )
    frame = pd.concat([frame, _frame([extra])], ignore_index=True)

    with pytest.raises(ValueError, match="Recuentos desiguales"):
        validate_condition_coverage(
            frame,
            expected_conditions=[("E1", "zero_shot"), ("E2", "few_shot")],
            expected_models=["m1", "m2"],
        )


def test_validate_condition_coverage_rejects_duplicates_and_models():
    frame = _coverage_frame()
    duplicate = frame.iloc[0].to_dict()
    with pytest.raises(ValueError, match="experiment_id duplicado"):
        validate_condition_coverage(
            pd.concat([frame, _frame([duplicate])], ignore_index=True),
            expected_conditions=[("E1", "zero_shot"), ("E2", "few_shot")],
            expected_models=["m1", "m2"],
        )

    with pytest.raises(ValueError, match="Modelos inesperados"):
        validate_condition_coverage(
            frame,
            expected_conditions=[("E1", "zero_shot"), ("E2", "few_shot")],
            expected_models=["m1", "m2", "m3"],
        )


def _dev_frame():
    rng = np.random.default_rng(13)
    records = []
    for model_id, family, size in (
        ("m1", "fam1", "small"),
        ("m2", "fam2", "large"),
    ):
        for condition_index, (evidence, adaptation) in enumerate(
            (("E1", "zero_shot"), ("E2", "few_shot"))
        ):
            for row_index in range(8):
                logits = rng.normal(15.0, 3.0, size=4).tolist()
                records.append(
                    _record(
                        logits,
                        CLASS_CODES[row_index % 4],
                        model_id=model_id,
                        family=family,
                        size=size,
                        claim_id=f"dev_{row_index}",
                        evidence=evidence,
                        adaptation=adaptation,
                        index=condition_index * 100 + row_index,
                    )
                )
    return _frame(records)


def test_evaluate_temperature_scaling_preserves_predictions():
    dev = _dev_frame()
    temperatures = pd.DataFrame([
        {"model_id": "m1", "T": 5.0},
        {"model_id": "m2", "T": 2.0},
    ])

    result = evaluate_temperature_scaling(dev, temperatures, n_bins=10)

    assert set(result) == {
        "by_model",
        "by_condition",
        "by_class",
        "reliability_bins",
        "predictions",
    }
    by_model = result["by_model"]
    by_condition = result["by_condition"]
    by_class = result["by_class"]
    bins = result["reliability_bins"]
    predictions = result["predictions"]

    assert list(by_model.columns) == MODEL_METRIC_COLUMNS
    assert list(by_condition.columns) == CONDITION_METRIC_COLUMNS
    assert list(by_class.columns) == CLASS_METRIC_COLUMNS
    assert list(bins.columns) == RELIABILITY_BIN_COLUMNS

    assert len(by_model) == 2
    assert len(by_condition) == 4
    assert len(by_class) == 8
    assert len(bins) == 2 * 2 * 10
    assert len(predictions) == len(dev)
    assert predictions["experiment_id"].tolist() == dev["experiment_id"].tolist()
    assert predictions["T"].tolist() == (
        dev["model_id"].map({"m1": 5.0, "m2": 2.0}).tolist()
    )

    assert by_model["argmax_changes"].sum() == 0
    assert by_condition["argmax_changes"].sum() == 0
    assert not predictions["argmax_changed"].any()
    assert by_model["accuracy_raw"].tolist() == by_model["accuracy_cal"].tolist()
    assert (
        by_model["macro_f1_raw"].tolist() == by_model["macro_f1_cal"].tolist()
    )
    assert by_model["n_dev"].tolist() == [16, 16]
    assert by_model["n_dev_claims"].tolist() == [8, 8]

    for _, row in by_model.iterrows():
        assert row["delta_nll"] == pytest.approx(row["nll_cal"] - row["nll_raw"])
        assert row["delta_brier"] == pytest.approx(
            row["brier_cal"] - row["brier_raw"]
        )
        assert row["delta_ece"] == pytest.approx(row["ece_cal"] - row["ece_raw"])
        assert row["nll_cal"] <= row["nll_raw"] + 1e-12

    m1 = predictions[predictions["model_id"] == "m1"]
    assert m1["p_a"].to_numpy() == pytest.approx(dev[dev["model_id"] == "m1"][
        "class_probabilities_raw"
    ].map(lambda values: values[0]))
    calibrated_sum = m1[
        ["p_cal_a", "p_cal_b", "p_cal_c", "p_cal_d"]
    ].sum(axis=1)
    assert calibrated_sum.to_numpy() == pytest.approx(1.0)


def test_evaluate_temperature_scaling_rejects_bad_temperatures():
    dev = _dev_frame()

    with pytest.raises(ValueError, match="no coinciden"):
        evaluate_temperature_scaling(
            dev,
            pd.DataFrame([{"model_id": "m1", "T": 2.0}]),
        )

    with pytest.raises(ValueError, match="duplicados"):
        evaluate_temperature_scaling(
            dev,
            pd.DataFrame([
                {"model_id": "m1", "T": 2.0},
                {"model_id": "m1", "T": 3.0},
                {"model_id": "m2", "T": 2.0},
            ]),
        )

    with pytest.raises(ValueError, match="inválida"):
        evaluate_temperature_scaling(
            dev,
            pd.DataFrame([
                {"model_id": "m1", "T": 0.0},
                {"model_id": "m2", "T": 2.0},
            ]),
        )


def _jsonl_records(records):
    return "\n".join(json.dumps(record) for record in records) + "\n"


def test_calibrate_script_end_to_end(tmp_path, monkeypatch, capsys):
    models = load_config("models.yaml")["models"]
    main = load_config("experiments.yaml")["main"]
    rng = np.random.default_rng(21)

    calib_records = []
    dev_records = []
    for split_name, output in (("calib", calib_records), ("dev", dev_records)):
        for model in models:
            for evidence in main["evidence_conditions"]:
                for adaptation in main["adaptations"]:
                    for claim_index in range(2):
                        logits = rng.normal(4.0, 2.0, size=4).tolist()
                        output.append(
                            _record(
                                logits,
                                CLASS_CODES[claim_index % 4],
                                model_id=model["model_id"],
                                family=model["family"],
                                size=model["size"],
                                claim_id=f"{split_name}_{claim_index}",
                                evidence=evidence,
                                adaptation=adaptation,
                                index=claim_index,
                            )
                        )

    calib_path = tmp_path / "calib.jsonl"
    dev_path = tmp_path / "dev.jsonl"
    calib_path.write_text(
        _jsonl_records(calib_records), encoding="utf-8"
    )
    dev_path.write_text(_jsonl_records(dev_records), encoding="utf-8")
    out_dir = tmp_path / "calibration"

    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "calibrate_temperature.py"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script_path),
            "--calib-results",
            str(calib_path),
            "--dev-results",
            str(dev_path),
            "--out-dir",
            str(out_dir),
        ],
    )

    runpy.run_path(str(script_path), run_name="__main__")
    capsys.readouterr()

    tables = out_dir / "tables"
    temperatures = pd.read_csv(tables / "temperatures.csv")
    by_model = pd.read_csv(tables / "dev_calibration_by_model.csv")
    by_condition = pd.read_csv(tables / "dev_calibration_by_condition.csv")
    manifest = json.loads(
        (out_dir / "calibration_manifest.json").read_text(encoding="utf-8")
    )

    assert len(temperatures) == 6
    assert len(by_model) == 6
    assert len(by_condition) == 60
    assert (by_model["argmax_changes"] == 0).all()
    assert manifest["command"] == "calibrate_temperature"
    assert manifest["validation"]["argmax_changes_total"] == 0
    assert (
        manifest["inputs"]["calib_results"]["sha256"]
        != manifest["inputs"]["dev_results"]["sha256"]
    )
    assert (out_dir / "dev_predictions_calibrated.parquet").exists()
    assert (tables / "dev_reliability_bins.csv").exists()
    assert (tables / "dev_calibration_by_class.csv").exists()
