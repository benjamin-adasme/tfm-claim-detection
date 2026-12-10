from tfm_claim_detection.experiments.records import (
    build_error_record,
    build_prediction_record,
)


def _row():
    return {
        "experiment_id": "dev_0_C41",
        "claim_id": "dev_0",
        "model_id": "granite_2b",
        "family": "granite",
        "size": "2B",
        "adaptation": "zero_shot",
        "evidence_condition": "E0",
        "label": "Refuted",
    }


def _gen_result():
    return {
        "raw_response": "A",
        "generated_token_ids": [32],
        "first_generated_token_id": 32,
        "first_generated_token_label": "A",
        "input_tokens": 100,
        "output_tokens": 1,
        "latency": 0.5,
        "constrain_first_token": True,
        "allowed_first_token_ids": [32, 33, 34, 35],
        "first_token_matches_class": True,
        "first_token_matches_logits_argmax": True,
        "class_labels": ["A", "B", "C", "D"],
        "class_token_ids": [32, 33, 34, 35],
        "class_logits": [2.0, 1.0, 0.0, -1.0],
        "class_probabilities_raw": [0.6, 0.2, 0.1, 0.1],
        "predicted_class_from_logits": "A",
        "scoring_method": "first_token_class_logits",
        "scoring_latency": 0.1,
    }


def _parsed():
    return {
        "label": "A",
        "parse_valid": True,
        "parse_error": None,
        "raw_json": None,
    }


def test_prediction_record_includes_true_label_and_scores():
    record = build_prediction_record(
        _row(),
        "granite_2b",
        _gen_result(),
        _parsed(),
        {"valid_output": True},
    )

    assert record["experiment_id"] == "dev_0_C41"
    assert record["y_true"] == "Refuted"
    assert record["y_true_code"] == "B"
    assert record["class_logits"] == [2.0, 1.0, 0.0, -1.0]
    assert record["class_probabilities_raw"] == [0.6, 0.2, 0.1, 0.1]
    assert record["label_parsed"] == "A"
    assert record["label_parsed_name"] == "Supported"
    assert record["predicted_label_from_logits"] == "Supported"
    assert record["valid_output"] is True
    assert record["error_type"] is None


def test_error_record_is_persistable_and_invalid():
    error = RuntimeError("CUDA out of memory")
    record = build_error_record(_row(), "granite_2b", error)

    assert record["error_type"] == "RuntimeError"
    assert record["error_message"] == "CUDA out of memory"
    assert record["valid_output"] is False
    assert record["parse_valid"] is False
    assert record["class_probabilities_raw"] is None
    assert record["y_true_code"] == "B"


def test_prediction_record_omits_optional_columns_when_absent():
    record = build_prediction_record(
        _row(),
        "granite_2b",
        _gen_result(),
        _parsed(),
        {"valid_output": True},
    )

    for column in (
        "condition_id",
        "experiment_type",
        "evidence_order",
        "evidence_quantity",
        "n_qa",
    ):
        assert column not in record


def test_prediction_record_copies_robustness_metadata_when_present():
    row = _row()
    row.update(
        {
            "condition_id": "Q03",
            "experiment_type": "quantity_robustness",
            "evidence_order": "original",
            "evidence_quantity": 0.5,
            "n_qa": 3,
        }
    )

    record = build_prediction_record(
        row,
        "granite_2b",
        _gen_result(),
        _parsed(),
        {"valid_output": True},
    )

    assert record["condition_id"] == "Q03"
    assert record["experiment_type"] == "quantity_robustness"
    assert record["evidence_order"] == "original"
    assert record["evidence_quantity"] == 0.5
    assert record["n_qa"] == 3
