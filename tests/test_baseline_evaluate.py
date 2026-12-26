import json

import numpy as np
import pandas as pd

from tfm_claim_detection.baselines.evaluate import (
    build_slm_comparison,
    calibration_table,
    canonical_probabilities,
    confusion_long_table,
    truncated_diagnostic,
    write_baseline_report,
)
from tfm_claim_detection.experiments.evaluation import summarize


def _prediction(
    claim_id,
    y_true_code,
    pred_code,
    probs,
    model_id="fake",
    condition="E0",
):
    return {
        "experiment_id": f"{model_id}__{condition}__{claim_id}",
        "run_id": f"{model_id}__{condition}",
        "claim_id": claim_id,
        "model_id": model_id,
        "family": "bert",
        "size": "base",
        "adaptation": "fine_tuned",
        "evidence_condition": condition,
        "y_true": "Supported",
        "y_true_code": y_true_code,
        "class_labels": ["A", "B", "C", "D"],
        "class_logits": [0.0, 0.0, 0.0, 0.0],
        "class_probabilities_raw": probs,
        "predicted_class_from_logits": pred_code,
        "predicted_label_from_logits": "Supported",
        "label_parsed": pred_code,
        "label_parsed_name": "Supported",
        "valid_output": True,
        "error_type": None,
        "error_message": None,
        "input_tokens": 10,
        "truncated": False,
    }


def _df():
    return pd.DataFrame([
        _prediction("d1", "A", "A", [0.7, 0.1, 0.1, 0.1]),
        _prediction("d2", "B", "A", [0.6, 0.2, 0.1, 0.1]),
        _prediction("d3", "C", "C", [0.1, 0.1, 0.7, 0.1]),
        _prediction("d4", "D", "D", [0.1, 0.1, 0.1, 0.7]),
    ])


def test_canonical_probabilities_reorders_class_labels():
    df = pd.DataFrame([
        {
            "class_labels": ["B", "A", "C", "D"],
            "class_probabilities_raw": [0.2, 0.5, 0.2, 0.1],
        }
    ])
    matrix = canonical_probabilities(df)
    assert np.allclose(matrix, [[0.5, 0.2, 0.2, 0.1]])


def test_calibration_table_and_confusion_long():
    df = _df()
    calibration = calibration_table(df)
    assert list(calibration.columns) == [
        "model_id",
        "evidence_condition",
        "adaptation",
        "n",
        "brier",
        "ece",
        "entropy",
        "log_loss",
    ]
    assert calibration.iloc[0]["n"] == 4

    confusion = confusion_long_table(df)
    assert len(confusion) == 16
    assert confusion["count"].sum() == 4


def test_truncated_diagnostic_filters_e1_fine_tuned():
    df = _df()
    df.loc[0, "evidence_condition"] = "E1"
    df.loc[0, "truncated"] = True
    df.loc[1, "evidence_condition"] = "E1"
    df.loc[3, "evidence_condition"] = "E1"
    diagnostic = truncated_diagnostic(df)
    assert "truncated" in diagnostic.columns
    assert set(diagnostic["model_id"]) == {"fake"}
    assert set(diagnostic["truncated"]) == {True, False}


def test_build_slm_comparison_adds_slm_rows(tmp_path):
    baseline_summary = summarize(
        _df(), ["model_id", "evidence_condition", "adaptation"]
    )
    slm_path = tmp_path / "slm.jsonl"
    slm_row = _prediction("d1", "A", "A", [0.6, 0.2, 0.1, 0.1], model_id="slm")
    slm_row["adaptation"] = "zero_shot"
    slm_path.write_text(json.dumps(slm_row) + "\n", encoding="utf-8")

    comparison = build_slm_comparison(baseline_summary, slm_path)
    assert set(comparison["source"]) == {"baseline", "slm"}
    assert set(comparison["model_id"]) == {"fake", "slm"}


def test_write_baseline_report_creates_outputs(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    rows = _df().to_dict(orient="records")
    with open(results_dir / "predictions.jsonl", "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    out_dir = tmp_path / "reports"
    outputs = write_baseline_report(
        results_dir=results_dir,
        out_dir=out_dir,
        slm_results_path=None,
    )
    for path in outputs.values():
        assert path.exists()
    text = outputs["report"].read_text(encoding="utf-8")
    assert "Informe de baselines BERT" in text
    assert "Rendimiento en dev" in text
