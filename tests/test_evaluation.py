import pandas as pd
import pytest

from tfm_claim_detection.experiments.evaluation import (
    calibration_summary,
    confusion,
    expected_calibration_error,
    filter_evaluable,
    multiclass_brier,
    predictive_entropy,
    summarize,
)


def _df():
    return pd.DataFrame([
        {
            "model_id": "m1",
            "evidence_condition": "E1",
            "adaptation": "zero_shot",
            "y_true_code": "A",
            "label_parsed": "A",
            "valid_output": True,
            "error_type": None,
        },
        {
            "model_id": "m1",
            "evidence_condition": "E1",
            "adaptation": "zero_shot",
            "y_true_code": "B",
            "label_parsed": "C",
            "valid_output": True,
            "error_type": None,
        },
        {
            "model_id": "m1",
            "evidence_condition": "E1",
            "adaptation": "zero_shot",
            "y_true_code": "C",
            "label_parsed": "C",
            "valid_output": False,
            "error_type": None,
        },
        {
            "model_id": "m1",
            "evidence_condition": "E1",
            "adaptation": "zero_shot",
            "y_true_code": "A",
            "label_parsed": None,
            "valid_output": False,
            "error_type": "RuntimeError",
        },
    ])


def test_filter_evaluable_drops_invalid_and_failed_rows():
    filtered = filter_evaluable(_df())
    assert len(filtered) == 2
    assert set(filtered["label_parsed"]) == {"A", "C"}


def test_summarize_computes_accuracy_and_macro_f1():
    filtered = filter_evaluable(_df())
    summary = summarize(
        filtered,
        ["model_id", "evidence_condition", "adaptation"],
    )

    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n"] == 2
    assert row["accuracy"] == 0.5
    assert 0.0 <= row["macro_f1"] <= 1.0
    assert "f1_A" in summary.columns
    assert "f1_D" in summary.columns


def test_confusion_matrix_counts_pairs():
    filtered = filter_evaluable(_df())
    tables = confusion(
        filtered,
        ["model_id", "evidence_condition", "adaptation"],
    )

    assert len(tables) == 1
    table = next(iter(tables.values()))
    assert table.loc["true_A", "pred_A"] == 1
    assert table.loc["true_B", "pred_C"] == 1
    assert table.values.sum() == 2


def _calibration_df():
    return pd.DataFrame([
        {
            "model_id": "m1",
            "y_true_code": "A",
            "class_labels": ["A", "B", "C", "D"],
            "class_probabilities_raw": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "model_id": "m1",
            "y_true_code": "B",
            "class_labels": ["A", "B", "C", "D"],
            "class_probabilities_raw": [0.0, 1.0, 0.0, 0.0],
        },
    ])


def test_calibration_metrics_perfect_predictions():
    df = _calibration_df()
    probabilities = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]

    assert multiclass_brier(df["y_true_code"], probabilities) == 0.0
    assert (
        expected_calibration_error(df["y_true_code"], probabilities)
        == 0.0
    )
    assert predictive_entropy(probabilities) == pytest.approx(
        0.0, abs=1e-9
    )


def test_calibration_summary_reorders_by_class_labels():
    df = pd.DataFrame([
        {
            "model_id": "m1",
            "y_true_code": "A",
            "class_labels": ["B", "A", "C", "D"],
            "class_probabilities_raw": [1.0, 0.0, 0.0, 0.0],
        },
    ])

    summary = calibration_summary(df, ["model_id"])
    # El modelo predice B con confianza 1 para un claim A.
    assert summary.iloc[0]["brier"] == 2.0
    assert summary.iloc[0]["n"] == 1
