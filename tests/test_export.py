import json

import pytest

from tfm_claim_detection.experiments.export import (
    build_claims_table,
    build_row,
    condition_key,
    export_run,
    flatten_probabilities,
    perturbation,
    read_results,
    sample_key,
    validate_export,
)

MODELS = (
    ("qwen_2b", "qwen", "small"),
    ("qwen_9b", "qwen", "large"),
    ("mistral_3b", "mistral", "small"),
    ("mistral_8b", "mistral", "large"),
    ("granite_2b", "ibm", "small"),
    ("granite_8b", "ibm", "large"),
)


def _base_record(**overrides):
    record = {
        "experiment_id": "dev_0_C01",
        "claim_id": "dev_0",
        "model_id": "qwen_2b",
        "family": "qwen",
        "size": "small",
        "adaptation": "zero_shot",
        "evidence_condition": "E0",
        "y_true": "Refuted",
        "y_true_code": "B",
        "label_parsed": "C",
        "label_parsed_name": "Not Enough Evidence",
        "predicted_class_from_logits": "C",
        "class_labels": ["A", "B", "C", "D"],
        "class_probabilities_raw": [0.1, 0.2, 0.6, 0.1],
        "class_logits": [1.0, 1.5, 2.0, 1.2],
        "valid_output": True,
        "parse_valid": True,
        "error_type": None,
        "input_tokens": 100,
        "output_tokens": 1,
        "latency": 0.5,
    }
    record.update(overrides)
    return record


def _full_main_rows():
    rows = []
    index = 0
    for model_id, family, size in MODELS:
        for evidence in ("E0", "E1", "E2", "E3", "E4"):
            for adaptation in ("zero_shot", "few_shot"):
                index += 1
                record = _base_record(
                    experiment_id=f"dev_0_C{index:02d}",
                    model_id=model_id,
                    family=family,
                    size=size,
                    adaptation=adaptation,
                    evidence_condition=evidence,
                )
                rows.append(
                    build_row(record, {"dev_0": 0}, "test", seed=42)
                )
    return rows


def test_condition_key_main():
    assert condition_key(_base_record()) == "qwen_2b|E0|zero_shot|none"


def test_condition_key_order():
    record = _base_record(
        evidence_condition="E1",
        experiment_type="order_robustness",
        evidence_order="inverse",
        evidence_quantity=1.0,
    )

    assert condition_key(record) == (
        "qwen_2b|E1|zero_shot|order:inverse"
    )


def test_condition_key_quantity():
    record = _base_record(
        evidence_condition="E1",
        experiment_type="quantity_robustness",
        evidence_order="original",
        evidence_quantity=0.5,
    )

    assert condition_key(record) == (
        "qwen_2b|E1|zero_shot|quantity:0.50"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, "quantity:1.00"),
        (1.0, "quantity:1.00"),
        (1.00, "quantity:1.00"),
        (0.5, "quantity:0.50"),
        (0.25, "quantity:0.25"),
    ],
)
def test_quantity_token_format(value, expected):
    record = _base_record(
        evidence_condition="E1",
        experiment_type="quantity_robustness",
        evidence_order="original",
        evidence_quantity=value,
    )

    assert perturbation(record) == expected


def test_robustness_variants_share_sample_key():
    variants = [
        _base_record(
            experiment_type="order_robustness",
            evidence_order="inverse",
            evidence_quantity=1.0,
            evidence_condition="E1",
        ),
        _base_record(
            experiment_type="order_robustness",
            evidence_order="random",
            evidence_quantity=1.0,
            evidence_condition="E1",
        ),
        _base_record(
            experiment_type="quantity_robustness",
            evidence_order="original",
            evidence_quantity=0.5,
            evidence_condition="E1",
        ),
        _base_record(
            experiment_type="quantity_robustness",
            evidence_order="original",
            evidence_quantity=0.25,
            evidence_condition="E1",
        ),
    ]
    baseline = _base_record(evidence_condition="E1")

    keys = {condition_key(record) for record in variants}
    samples = {sample_key(record) for record in variants}

    assert len(keys) == 4
    assert samples == {sample_key(baseline)}


def test_unknown_experiment_type_rejected():
    record = _base_record(experiment_type="nuevo")

    with pytest.raises(ValueError, match="experiment_type"):
        perturbation(record)


def test_delimiter_in_component_rejected():
    with pytest.raises(ValueError, match="delimitador"):
        condition_key(_base_record(model_id="qwen|2b"))


def test_probabilities_reordered_by_labels():
    record = _base_record(
        class_labels=["D", "C", "B", "A"],
        class_probabilities_raw=[0.1, 0.2, 0.3, 0.4],
        class_logits=[1.0, 2.0, 3.0, 4.0],
    )

    flattened = flatten_probabilities(record)

    assert flattened["p_a"] == pytest.approx(0.4)
    assert flattened["p_b"] == pytest.approx(0.3)
    assert flattened["p_c"] == pytest.approx(0.2)
    assert flattened["p_d"] == pytest.approx(0.1)
    assert flattened["logit_a"] == pytest.approx(4.0)


def test_error_record_has_no_scores():
    record = _base_record(
        class_probabilities_raw=None,
        class_logits=None,
        label_parsed=None,
        label_parsed_name=None,
        predicted_class_from_logits=None,
        valid_output=False,
        parse_valid=False,
        error_type="RuntimeError",
    )

    row = build_row(record, {"dev_0": 0}, "test", seed=42)

    assert row["evaluable"] is False
    assert row["is_correct"] is None
    assert row["p_a"] is None
    assert row["predicted_confidence"] is None


def test_duplicate_cell_rejected():
    row = build_row(_base_record(), {"dev_0": 0}, "test", seed=42)
    duplicate = dict(row)
    duplicate["experiment_id"] = "dev_0_other"

    with pytest.raises(ValueError, match="Celda duplicada"):
        validate_export([row, duplicate], expected_scope_keys={})


def test_invalid_size_rejected():
    row = build_row(
        _base_record(size="2B"), {"dev_0": 0}, "test", seed=42
    )

    with pytest.raises(ValueError, match="size"):
        validate_export([row], expected_scope_keys={})


def test_invalid_family_rejected():
    row = build_row(
        _base_record(family="granite"), {"dev_0": 0}, "test", seed=42
    )

    with pytest.raises(ValueError, match="family"):
        validate_export([row], expected_scope_keys={})


def test_missing_cluster_rejected():
    with pytest.raises(ValueError, match="cluster"):
        build_row(_base_record(), {}, "test", seed=42)


def test_read_results_skips_corrupt_lines(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"a": 1}\nnot json\n\n{"b": 2}\n',
        encoding="utf-8",
    )

    rows, stats = read_results(path)

    assert len(rows) == 2
    assert stats == {"rows_read": 2, "corrupt_lines": 1}


def test_validate_cardinality_full_main():
    report = validate_export(_full_main_rows())

    assert report["rows"] == 60
    assert report["condition_keys"] == 60
    assert report["by_scope"] == {"main": 60}


def test_validate_cardinality_mismatch_rejected():
    rows = _full_main_rows()[:-1]

    with pytest.raises(ValueError, match="main: 59 condition_key"):
        validate_export(rows)


def test_build_claims_table_includes_cluster_size():
    index = {
        "claim_to_cluster": {"dev_0": 0, "dev_1": 0},
        "clusters": {"0": ["dev_0", "dev_1"]},
    }
    split = [
        {
            "claim_id": "dev_0",
            "split": "dev",
            "claim": "x",
            "label": "Refuted",
            "claim_date": "",
            "speaker": "",
            "location_ISO_code": "",
        }
    ]

    rows = build_claims_table(split, index)

    assert rows[0]["cluster_id"] == 0
    assert rows[0]["cluster_size"] == 2
    assert rows[0]["y_true_code"] == "B"


def test_export_run_writes_artifacts(tmp_path):
    results = tmp_path / "results.jsonl"
    records = [
        _base_record(
            experiment_id="dev_0_E0", evidence_condition="E0"
        ),
        _base_record(
            experiment_id="dev_0_E1", evidence_condition="E1"
        ),
    ]
    results.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    clusters = tmp_path / "clusters.json"
    clusters.write_text(
        json.dumps({
            "claim_to_cluster": {"dev_0": 0},
            "clusters": {"0": ["dev_0"]},
        }),
        encoding="utf-8",
    )

    claims = tmp_path / "claims.json"
    claims.write_text(
        json.dumps([
            {
                "claim_id": "dev_0",
                "split": "dev",
                "claim": "x",
                "label": "Refuted",
                "claim_date": "",
                "speaker": "",
                "location_ISO_code": "",
            }
        ]),
        encoding="utf-8",
    )

    out_dir = tmp_path / "analysis"
    manifest = export_run(
        results,
        clusters,
        claims,
        out_dir,
        fmt="csv",
        seed=42,
        strict_cardinality=False,
    )

    assert (out_dir / "predictions.csv").exists()
    assert (out_dir / "claims.csv").exists()
    assert (out_dir / "clusters.csv").exists()
    assert (out_dir / "analysis_manifest.json").exists()
    assert manifest["schema_version"] == "v1"
    assert manifest["validation"]["rows"] == 2
